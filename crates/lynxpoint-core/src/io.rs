//! I/O readers for `.mcool` / `.cool` (Cooler HDF5) and streaming `.pairs` / `.pairs.gz`.
//!
//! Uses pure-Rust `hdf5-pure` (`File::open_streaming` + hyperslab region reads) by default,
//! streaming per-chromosome pixels in bounded chunks so peak RSS stays well below 2 GB
//! even on multi-billion-read 1 kb `.mcool` files.

use std::collections::HashMap;
use std::fs::File as StdFile;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use flate2::read::MultiGzDecoder;
use thiserror::Error;
use tracing::{debug, info, warn};

use crate::blacklist::Blacklist;
use crate::expected::{BalanceMode, IceConfig, balance_ice_masked, balance_matrix};
use crate::matrix::{BinMetadata, ChromData, ChromMatrix, PooledChromMatrix};

/// Number of pixel rows read per streaming HDF5 hyperslab chunk (~12 MB transient buffer).
const PIXEL_READ_CHUNK: u64 = 500_000;

/// Incremental reservation step for sparse CSR pixel arrays to avoid 2× `Vec` doubling
/// and simultaneous `shrink_to_fit()` copies on 40M+ pixel 1 kb chromosomes.
const CSR_GROW_STEP: usize = 4_000_000;

/// Errors returned while reading Cooler or pairs inputs.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    StdIo(#[from] std::io::Error),

    #[cfg(feature = "hdf5-pure")]
    #[error("HDF5 error: {0}")]
    Hdf5Pure(#[from] hdf5_pure::Error),

    #[error("Invalid Cooler URI or missing resolution: {0}")]
    InvalidCoolerUri(String),

    #[error("Chromosome '{0}' not found in dataset")]
    ChromNotFound(String),

    #[error("Malformed input data: {0}")]
    Malformed(String),

    #[error("No HDF5 backend feature enabled (enable `hdf5-pure` or `hdf5-c`)")]
    NoHdf5Backend,
}

/// Chromosome metadata parsed from a Cooler or pairs header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChromInfo {
    pub name: String,
    pub length: u64,
    pub bin_start: usize,
    pub bin_end: usize,
}

impl ChromInfo {
    #[inline]
    pub fn n_bins(&self) -> usize {
        self.bin_end.saturating_sub(self.bin_start)
    }
}

/// Parsed Cooler URI (`path` + optional internal HDF5 group path).
#[derive(Debug, Clone)]
pub struct CoolerUri {
    pub path: PathBuf,
    pub group: String,
}

impl CoolerUri {
    /// Parse `"path/to/file.mcool::resolutions/10000"`, `"path/to/file.cool"`,
    /// or `"path/to/file.mcool"` with an optional `resolution` override.
    pub fn parse(uri: &str, resolution: Option<u64>) -> Result<Self, IoError> {
        if resolution == Some(0) {
            return Err(IoError::InvalidCoolerUri(
                "Requested resolution must be > 0".into(),
            ));
        }
        if let Some((path_part, group_part)) = uri.split_once("::") {
            let group = group_part.trim_matches('/').to_string();
            Ok(Self {
                path: PathBuf::from(path_part),
                group,
            })
        } else if let Some(res) = resolution {
            Ok(Self {
                path: PathBuf::from(uri),
                group: format!("resolutions/{res}"),
            })
        } else {
            Ok(Self {
                path: PathBuf::from(uri),
                group: String::new(),
            })
        }
    }
}

/// Options controlling how a chromosome is loaded from Cooler.
#[derive(Debug, Clone)]
pub struct CoolerLoadOptions {
    /// Name of balancing weight column under `bins/` (default `"weight"`).
    pub weight_name: String,
    /// Maximum cis interaction distance to load, in **bins** (`max_dist_bins`).
    pub max_dist_bins: usize,
    /// Fallback `ignore_diags` if the weight dataset does not declare an `ignore_diags` attribute.
    pub default_ignore_diags: usize,
    /// If true, compute ICE balancing on the fly when the weight column is missing.
    pub balance_if_missing: bool,
}

impl Default for CoolerLoadOptions {
    fn default() -> Self {
        Self {
            weight_name: "weight".to_string(),
            max_dist_bins: 2_000,
            default_ignore_diags: 2,
            balance_if_missing: true,
        }
    }
}

/// Open handle to a Cooler (`.cool` or `.mcool`) dataset.
pub struct CoolerReader {
    uri: CoolerUri,
    resolution: u64,
    chroms: Vec<ChromInfo>,
    #[cfg(feature = "hdf5-pure")]
    file: hdf5_pure::File,
    #[cfg(feature = "hdf5-pure")]
    ds_bin1_off: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_b1: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_b2: hdf5_pure::Dataset,
    #[cfg(feature = "hdf5-pure")]
    ds_cnt: hdf5_pure::Dataset,
}

impl CoolerReader {
    /// Open a `.cool` or `.mcool` URI using streaming HDF5 access (no whole-file buffering).
    pub fn open(uri: &str, resolution: Option<u64>) -> Result<Self, IoError> {
        let mut parsed = CoolerUri::parse(uri, resolution)?;

        #[cfg(feature = "hdf5-pure")]
        {
            let file = hdf5_pure::File::open_streaming(&parsed.path)?;

            // Auto-detect single-resolution `.cool` vs `.mcool` if no group was given.
            if parsed.group.is_empty() {
                let root = file.root();
                let groups = root.groups()?;
                if groups.iter().any(|g| g == "chroms") {
                    // Single-resolution `.cool` at root.
                } else if groups.iter().any(|g| g == "resolutions") {
                    let avail = file.group("resolutions")?.groups()?;
                    return Err(IoError::InvalidCoolerUri(format!(
                        "{} is an .mcool file; pass --resolution <bp> or URI `::resolutions/<bp>` (available: {})",
                        parsed.path.display(),
                        avail.join(", ")
                    )));
                } else {
                    return Err(IoError::InvalidCoolerUri(format!(
                        "{} does not contain Cooler `chroms` or `resolutions` groups",
                        parsed.path.display()
                    )));
                }
            } else {
                // If user passed `--resolution` on a single-resolution `.cool`, fall back to root if `resolutions/<res>` is absent.
                if file.group(&parsed.group).is_err() {
                    let root_groups = file.root().groups()?;
                    if root_groups.iter().any(|g| g == "chroms") {
                        parsed.group.clear();
                    } else {
                        let avail = file
                            .group("resolutions")
                            .and_then(|g| g.groups())
                            .unwrap_or_default();
                        return Err(IoError::InvalidCoolerUri(format!(
                            "Group '{}' not found in {} (available resolutions: {})",
                            parsed.group,
                            parsed.path.display(),
                            avail.join(", ")
                        )));
                    }
                }
            }

            let base_group = if parsed.group.is_empty() {
                file.root()
            } else {
                file.group(&parsed.group)?
            };

            let res_bp = read_cooler_resolution_pure(&base_group, resolution)?;
            let chroms = read_cooler_chroms_pure(&base_group)?;
            let ds_bin1_off = base_group.dataset("indexes/bin1_offset")?;
            let ds_b1 = base_group.dataset("pixels/bin1_id")?;
            let ds_b2 = base_group.dataset("pixels/bin2_id")?;
            let ds_cnt = base_group.dataset("pixels/count")?;

            info!(
                path = %parsed.path.display(),
                group = %if parsed.group.is_empty() { "/" } else { &parsed.group },
                resolution = res_bp,
                n_chroms = chroms.len(),
                "Opened Cooler via hdf5-pure streaming reader"
            );

            Ok(Self {
                uri: parsed,
                resolution: res_bp,
                chroms,
                file,
                ds_bin1_off,
                ds_b1,
                ds_b2,
                ds_cnt,
            })
        }

        #[cfg(not(feature = "hdf5-pure"))]
        {
            let _ = parsed;
            Err(IoError::NoHdf5Backend)
        }
    }

    /// Resolution (bin size) in base pairs.
    #[inline]
    pub fn resolution(&self) -> u64 {
        self.resolution
    }

    /// Chromosomes present in this Cooler group.
    #[inline]
    pub fn chroms(&self) -> &[ChromInfo] {
        &self.chroms
    }

    /// Underlying parsed URI.
    #[inline]
    pub fn uri(&self) -> &CoolerUri {
        &self.uri
    }

    /// Load a single chromosome's banded cis contacts (`1 <= j - i <= max_dist_bins`)
    /// and balancing weights via streaming hyperslab reads.
    pub fn load_chrom(&self, chrom_name: &str, opts: &CoolerLoadOptions) -> Result<ChromData, IoError> {
        self.load_chrom_with_blacklist(chrom_name, opts, None)
    }

    /// Load a single chromosome's banded cis contacts and balancing weights, applying an
    /// optional [`Blacklist`] mask *before* fallback ICE balancing and returning masked
    /// `BinMetadata`.
    pub fn load_chrom_with_blacklist(
        &self,
        chrom_name: &str,
        opts: &CoolerLoadOptions,
        blacklist: Option<&Blacklist>,
    ) -> Result<ChromData, IoError> {
        let info = self
            .chroms
            .iter()
            .find(|c| c.name == chrom_name)
            .ok_or_else(|| IoError::ChromNotFound(chrom_name.to_string()))?;

        #[cfg(feature = "hdf5-pure")]
        {
            self.load_chrom_pure(info, opts, blacklist)
        }

        #[cfg(not(feature = "hdf5-pure"))]
        {
            let _ = (info, opts, blacklist);
            Err(IoError::NoHdf5Backend)
        }
    }

    /// Load a chromosome's banded cis contacts and balancing weights with an explicit
    /// normalization override:
    /// - `forced_balance == None`: use precomputed Cooler weights if present (applying
    ///   `blacklist`), else fall back to built-in ICE.
    /// - `forced_balance == Some(mode)`: ignore precomputed Cooler weights and run the
    ///   specified built-in cis balancer (`ICE` or `Robust`) on raw counts with `blacklist`
    ///   masked *before* fitting.
    pub fn load_chrom_with_norm(
        &self,
        chrom_name: &str,
        opts: &CoolerLoadOptions,
        blacklist: Option<&Blacklist>,
        forced_balance: Option<BalanceMode>,
    ) -> Result<ChromData, IoError> {
        let Some(mode) = forced_balance else {
            return self.load_chrom_with_blacklist(chrom_name, opts, blacklist);
        };
        let (matrix, ignore_diags) = self.load_chrom_raw(chrom_name, opts)?;
        let bl_mask = blacklist.map(|bl| {
            bl.mask_for_chrom(
                &matrix.chrom,
                matrix.n_bins,
                self.resolution,
                matrix.chrom_len_bp,
            )
        });
        let bins = balance_matrix(&matrix, mode.with_ignore_diags(ignore_diags), bl_mask.as_deref());
        Ok(ChromData { matrix, bins })
    }

    /// Load only a chromosome's raw banded cis contact [`ChromMatrix`] (plus its configured
    /// `ignore_diags` metadata) without reading or computing per-replicate balancing weights.
    ///
    /// Used by `--replicate-mode pool` so raw counts can be summed across replicates before
    /// running a single ICE balancing pass.
    pub fn load_chrom_raw(
        &self,
        chrom_name: &str,
        opts: &CoolerLoadOptions,
    ) -> Result<(ChromMatrix, usize), IoError> {
        let info = self
            .chroms
            .iter()
            .find(|c| c.name == chrom_name)
            .ok_or_else(|| IoError::ChromNotFound(chrom_name.to_string()))?;

        #[cfg(feature = "hdf5-pure")]
        {
            let matrix = self.load_matrix_pure(info, opts.max_dist_bins)?;
            let grp = if self.uri.group.is_empty() {
                self.file.root()
            } else {
                self.file.group(&self.uri.group)?
            };
            let weight_path = format!("bins/{}", opts.weight_name);
            let ignore_diags = grp
                .dataset(&weight_path)
                .ok()
                .and_then(|ds_w| ds_w.attrs().ok())
                .and_then(|attrs| attrs.get("ignore_diags").and_then(attr_as_usize_pure))
                .unwrap_or(opts.default_ignore_diags);
            Ok((matrix, ignore_diags))
        }

        #[cfg(not(feature = "hdf5-pure"))]
        {
            let _ = (info, opts);
            Err(IoError::NoHdf5Backend)
        }
    }

    #[cfg(feature = "hdf5-pure")]
    fn load_matrix_pure(
        &self,
        info: &ChromInfo,
        max_dist_bins: usize,
    ) -> Result<ChromMatrix, IoError> {
        let n_bins = info.n_bins();
        if n_bins == 0 {
            return Ok(ChromMatrix::from_csr(
                info.name.clone(),
                info.length,
                self.resolution,
                0,
                max_dist_bins,
                vec![0usize],
                Vec::new(),
                Vec::new(),
            ));
        }
        let bin_start = info.bin_start as u64;
        let bin_end = info.bin_end as u64;

        // Read `indexes/bin1_offset` slice for this chromosome to find exact pixel slice bounds.
        let offsets = self
            .ds_bin1_off
            .read_i64_region(&[bin_start], &[(n_bins as u64) + 1])?;
        if offsets.len() != n_bins + 1 || offsets[0] < 0 || offsets[n_bins] < offsets[0] {
            return Err(IoError::Malformed(format!(
                "Invalid indexes/bin1_offset for '{}': len={} (expected {}), range=[{:?}, {:?}]",
                info.name,
                offsets.len(),
                n_bins + 1,
                offsets.first(),
                offsets.last()
            )));
        }
        let pix_start = offsets[0] as u64;
        let pix_end = offsets[n_bins] as u64;
        let total_pix = pix_end.saturating_sub(pix_start);

        debug!(
            chrom = %info.name,
            n_bins,
            pix_start,
            pix_end,
            total_pix,
            max_dist_bins,
            "Streaming chromosome pixels from Cooler"
        );

        let ds_b1 = &self.ds_b1;
        let ds_b2 = &self.ds_b2;
        let ds_cnt = &self.ds_cnt;

        // Stream in bounded chunks directly into CSR arrays with linear growth steps
        // (avoids 2× Vec doubling and simultaneous `shrink_to_fit()` peak copies).
        let init_cap = (total_pix as usize).min(CSR_GROW_STEP);
        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx: Vec<u32> = Vec::with_capacity(init_cap);
        let mut counts: Vec<f64> = Vec::with_capacity(init_cap);
        let mut is_sorted = true;
        let mut last_row: usize = 0;
        let mut last_col: u32 = 0;
        let mut has_prev = false;

        let max_d = max_dist_bins as u64;
        let mut cursor = pix_start;
        while cursor < pix_end {
            let chunk_len = (pix_end - cursor).min(PIXEL_READ_CHUNK);
            let b1_chunk = ds_b1.read_i64_region(&[cursor], &[chunk_len])?;
            let b2_chunk = ds_b2.read_i64_region(&[cursor], &[chunk_len])?;
            let cnt_chunk = ds_cnt.read_f64_region(&[cursor], &[chunk_len])?;

            for k in 0..(chunk_len as usize) {
                let raw_b1 = b1_chunk[k];
                let raw_b2 = b2_chunk[k];
                if raw_b1 < 0 || raw_b2 < 0 {
                    continue;
                }
                let u1 = raw_b1 as u64;
                let u2 = raw_b2 as u64;
                // Strictly cis upper-triangular within [1, max_dist_bins].
                if u1 < bin_start || u1 >= bin_end || u2 <= u1 || u2 >= bin_end {
                    continue;
                }
                let d = u2 - u1;
                if d > max_d {
                    continue;
                }
                let val = cnt_chunk[k];
                if !val.is_finite() || val <= 0.0 {
                    continue;
                }

                let local_r = (u1 - bin_start) as usize;
                let local_c = (u2 - bin_start) as u32;
                if has_prev
                    && (local_r < last_row || (local_r == last_row && local_c <= last_col))
                {
                    is_sorted = false;
                }
                has_prev = true;
                last_row = local_r;
                last_col = local_c;

                if col_idx.len() == col_idx.capacity() {
                    let rem_est = (pix_end - cursor) as usize;
                    let step = rem_est.clamp(65_536, CSR_GROW_STEP);
                    col_idx.reserve_exact(step);
                    counts.reserve_exact(step);
                }

                row_ptr[local_r + 1] += 1;
                col_idx.push(local_c);
                counts.push(val);
            }

            cursor += chunk_len;
        }

        if is_sorted {
            for r in 0..n_bins {
                row_ptr[r + 1] += row_ptr[r];
            }
            Ok(ChromMatrix::from_csr(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                max_dist_bins,
                row_ptr,
                col_idx,
                counts,
            ))
        } else {
            // Defensive fallback if an unconventional Cooler file had unsorted pixels.
            // Drop the first-pass CSR buffers before allocating triplets to avoid doubling peak RAM.
            let est_cap = col_idx.len();
            drop(row_ptr);
            drop(col_idx);
            drop(counts);
            let mut triplets = Vec::with_capacity(est_cap);
            let mut cursor2 = pix_start;
            while cursor2 < pix_end {
                let chunk_len = (pix_end - cursor2).min(PIXEL_READ_CHUNK);
                let b1_chunk = ds_b1.read_i64_region(&[cursor2], &[chunk_len])?;
                let b2_chunk = ds_b2.read_i64_region(&[cursor2], &[chunk_len])?;
                let cnt_chunk = ds_cnt.read_f64_region(&[cursor2], &[chunk_len])?;
                for k in 0..(chunk_len as usize) {
                    let raw_b1 = b1_chunk[k];
                    let raw_b2 = b2_chunk[k];
                    if raw_b1 < 0 || raw_b2 < 0 {
                        continue;
                    }
                    let u1 = raw_b1 as u64;
                    let u2 = raw_b2 as u64;
                    if u1 >= bin_start && u1 < bin_end && u2 > u1 && u2 < bin_end {
                        let d = u2 - u1;
                        if d <= max_d && cnt_chunk[k].is_finite() && cnt_chunk[k] > 0.0 {
                            triplets.push((
                                (u1 - bin_start) as usize,
                                (u2 - bin_start) as usize,
                                cnt_chunk[k],
                            ));
                        }
                    }
                }
                cursor2 += chunk_len;
            }
            Ok(ChromMatrix::from_triplets(
                info.name.clone(),
                info.length,
                self.resolution,
                n_bins,
                max_dist_bins,
                triplets,
            ))
        }
    }

    #[cfg(feature = "hdf5-pure")]
    fn load_chrom_pure(
        &self,
        info: &ChromInfo,
        opts: &CoolerLoadOptions,
        blacklist: Option<&Blacklist>,
    ) -> Result<ChromData, IoError> {
        let matrix = self.load_matrix_pure(info, opts.max_dist_bins)?;
        let n_bins = info.n_bins();
        if n_bins == 0 {
            let bins = BinMetadata::from_weights(Vec::new(), false, opts.default_ignore_diags);
            return Ok(ChromData { matrix, bins });
        }
        let bin_start = info.bin_start as u64;
        let grp = if self.uri.group.is_empty() {
            self.file.root()
        } else {
            self.file.group(&self.uri.group)?
        };
        let bl_mask = blacklist.map(|bl| {
            bl.mask_for_chrom(&info.name, n_bins, self.resolution, info.length)
        });

        // Load balancing weights (slice for this chromosome).
        let weight_path = format!("bins/{}", opts.weight_name);
        let bins = match grp.dataset(&weight_path) {
            Ok(ds_w) => {
                let attrs = ds_w.attrs().unwrap_or_default();
                let divisive = attrs
                    .get("divisive_weights")
                    .is_some_and(attr_is_truthy_pure);
                let ignore_diags = attrs
                    .get("ignore_diags")
                    .and_then(attr_as_usize_pure)
                    .unwrap_or(opts.default_ignore_diags);
                let raw_weights = ds_w.read_f64_region(&[bin_start], &[n_bins as u64])?;
                let mut loaded = BinMetadata::from_weights(raw_weights, divisive, ignore_diags);
                if !loaded.valid.iter().any(|&v| v) && matrix.nnz() > 0 && opts.balance_if_missing {
                    warn!(
                        chrom = %info.name,
                        weight = %opts.weight_name,
                        "Weight column has no finite positive weights; falling back to cis ICE balancing"
                    );
                    balance_ice_masked(
                        &matrix,
                        IceConfig {
                            ignore_diags,
                            ..IceConfig::default()
                        },
                        bl_mask.as_deref(),
                    )
                } else {
                    if let Some(ref mask) = bl_mask {
                        loaded.apply_mask(mask);
                    }
                    loaded
                }
            }
            Err(_) if opts.balance_if_missing => {
                info!(
                    chrom = %info.name,
                    weight = %opts.weight_name,
                    "Weight column absent; running cis ICE balancing"
                );
                balance_ice_masked(
                    &matrix,
                    IceConfig {
                        ignore_diags: opts.default_ignore_diags,
                        ..IceConfig::default()
                    },
                    bl_mask.as_deref(),
                )
            }
            Err(e) => return Err(IoError::Hdf5Pure(e)),
        };

        Ok(ChromData { matrix, bins })
    }
}

#[cfg(feature = "hdf5-pure")]
fn read_cooler_resolution_pure(
    grp: &hdf5_pure::Group,
    requested_res: Option<u64>,
) -> Result<u64, IoError> {
    let mut file_res = grp
        .attrs()
        .ok()
        .and_then(|attrs| attrs.get("bin-size").and_then(attr_as_u64_pure))
        .filter(|&v| v > 0);

    if file_res.is_none()
        && let (Ok(ds_start), Ok(ds_end)) = (grp.dataset("bins/start"), grp.dataset("bins/end"))
        && let (Ok(starts), Ok(ends)) = (
            ds_start.read_i64_region(&[0], &[1]),
            ds_end.read_i64_region(&[0], &[1]),
        )
        && !starts.is_empty()
        && !ends.is_empty()
        && ends[0] > starts[0]
    {
        file_res = Some((ends[0] - starts[0]) as u64);
    }

    match (file_res, requested_res) {
        (Some(actual), Some(req)) if actual != req => Err(IoError::InvalidCoolerUri(format!(
            "Requested resolution {req} bp disagrees with Cooler bin-size {actual} bp"
        ))),
        (Some(actual), _) => Ok(actual),
        (None, Some(req)) if req > 0 => Ok(req),
        _ => Err(IoError::InvalidCoolerUri(
            "Could not determine bin-size from Cooler metadata".into(),
        )),
    }
}

#[cfg(feature = "hdf5-pure")]
fn read_cooler_chroms_pure(grp: &hdf5_pure::Group) -> Result<Vec<ChromInfo>, IoError> {
    let names = grp.dataset("chroms/name")?.read_string()?;
    let lengths = grp.dataset("chroms/length")?.read_i64()?;
    let offsets = grp.dataset("indexes/chrom_offset")?.read_i64()?;

    if names.len() != lengths.len() || offsets.len() != names.len() + 1 {
        return Err(IoError::Malformed(format!(
            "Cooler chrom metadata length mismatch: names={}, lengths={}, chrom_offset={}",
            names.len(),
            lengths.len(),
            offsets.len()
        )));
    }

    let mut out = Vec::with_capacity(names.len());
    for i in 0..names.len() {
        let clean_name = names[i].trim_end_matches('\0').to_string();
        if offsets[i] < 0 || offsets[i + 1] < offsets[i] {
            return Err(IoError::Malformed(format!(
                "Invalid chrom_offset for '{}': [{}, {})",
                clean_name,
                offsets[i],
                offsets[i + 1]
            )));
        }
        out.push(ChromInfo {
            name: clean_name,
            length: lengths[i].max(0) as u64,
            bin_start: offsets[i] as usize,
            bin_end: offsets[i + 1] as usize,
        });
    }
    Ok(out)
}

#[cfg(feature = "hdf5-pure")]
fn attr_as_u64_pure(val: &hdf5_pure::AttrValue) -> Option<u64> {
    use hdf5_pure::AttrValue;
    match *val {
        AttrValue::U8(v) => Some(u64::from(v)),
        AttrValue::U16(v) => Some(u64::from(v)),
        AttrValue::U32(v) => Some(u64::from(v)),
        AttrValue::U64(v) => Some(v),
        AttrValue::I8(v) => u64::try_from(v).ok(),
        AttrValue::I16(v) => u64::try_from(v).ok(),
        AttrValue::I32(v) => u64::try_from(v).ok(),
        AttrValue::I64(v) => u64::try_from(v).ok(),
        _ => None,
    }
}

#[cfg(feature = "hdf5-pure")]
fn attr_as_usize_pure(val: &hdf5_pure::AttrValue) -> Option<usize> {
    attr_as_u64_pure(val).and_then(|v| usize::try_from(v).ok())
}

#[cfg(feature = "hdf5-pure")]
fn attr_is_truthy_pure(val: &hdf5_pure::AttrValue) -> bool {
    if let Some(n) = attr_as_u64_pure(val) {
        return n != 0;
    }
    match val {
        hdf5_pure::AttrValue::String(s) | hdf5_pure::AttrValue::AsciiString(s) => {
            matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
        }
        _ => false,
    }
}

/// Options for streaming a 4DN `.pairs` or `.pairs.gz` file into per-chromosome banded matrices.
#[derive(Debug, Clone)]
pub struct PairsLoadOptions {
    pub resolution: u64,
    pub max_dist_bins: usize,
    /// Optional subset of chromosomes to retain (empty = all chromosomes).
    pub chrom_filter: Vec<String>,
    /// Optional explicit chromosome sizes (overridden or supplemented by `#chromsize:` header lines).
    pub chrom_sizes: HashMap<String, u64>,
    pub ice: IceConfig,
}

/// Read `#chromsize:` header entries from a `.pairs` or `.pairs.gz` file without scanning data rows.
pub fn read_pairs_header_chrom_sizes(path: &Path) -> Result<Vec<(String, u64)>, IoError> {
    let file = StdFile::open(path)?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));
    let mut reader: Box<dyn BufRead> = if is_gz {
        Box::new(BufReader::with_capacity(
            1 << 16,
            MultiGzDecoder::new(file),
        ))
    } else {
        Box::new(BufReader::with_capacity(1 << 16, file))
    };

    let mut out = Vec::new();
    let mut line_buf = String::new();
    while reader.read_line(&mut line_buf)? > 0 {
        let line = line_buf.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            line_buf.clear();
            continue;
        }
        let Some(rest) = line.strip_prefix('#') else {
            break;
        };
        if let Some(cs) = rest.strip_prefix("chromsize:") {
            let mut parts = cs.split_whitespace();
            if let (Some(chr), Some(len_s)) = (parts.next(), parts.next())
                && let Ok(len) = len_s.parse::<u64>()
            {
                out.push((chr.to_string(), len));
            }
        }
        line_buf.clear();
    }
    Ok(out)
}

/// Read chromosome sizes from a standard two-column tab-separated `.chrom.sizes` file.
pub fn read_chrom_sizes(path: &Path) -> Result<HashMap<String, u64>, IoError> {
    let f = StdFile::open(path)?;
    let reader = BufReader::new(f);
    let mut map = HashMap::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        if let (Some(chr), Some(len_str)) = (parts.next(), parts.next())
            && let Ok(len) = len_str.parse::<u64>()
        {
            map.insert(chr.to_string(), len);
        }
    }
    Ok(map)
}

/// Options for streaming one or more 4DN `.pairs` / `.pairs.gz` files across one or more
/// resolutions in a single decompression pass per file.
#[derive(Debug, Clone)]
pub struct PairsMultiLoadOptions {
    /// Requested `(resolution_bp, max_dist_bins)` tiers.
    pub resolutions: Vec<(u64, usize)>,
    /// Optional subset of chromosomes to retain (empty = all chromosomes).
    pub chrom_filter: Vec<String>,
    /// Optional explicit chromosome sizes (overridden or supplemented by `#chromsize:` header lines).
    pub chrom_sizes: HashMap<String, u64>,
    pub ice: IceConfig,
}

/// Per-chromosome pooled contact matrix + ICE weights + optional replicate pixel support.
#[derive(Debug, Clone)]
pub struct PooledPairsChromData {
    pub pooled: PooledChromMatrix,
    pub bins: BinMetadata,
}

/// Stream a 4DN `.pairs` or `.pairs.gz` contact file directly into per-chromosome
/// banded sparse CSR matrices and ICE balancing weights.
///
/// Standard 4DN columns are: `readID chr1 pos1 chr2 pos2 strand1 strand2 ...`
/// (1-based genomic coordinates; `#columns:` header is respected if present).
pub fn load_pairs_file(path: &Path, opts: &PairsLoadOptions) -> Result<Vec<ChromData>, IoError> {
    let multi_opts = PairsMultiLoadOptions {
        resolutions: vec![(opts.resolution, opts.max_dist_bins)],
        chrom_filter: opts.chrom_filter.clone(),
        chrom_sizes: opts.chrom_sizes.clone(),
        ice: opts.ice,
    };
    let mut all = load_pairs_file_multi_res(path, &multi_opts, None)?;
    Ok(all.pop().unwrap_or_default())
}

/// Stream a single `.pairs` / `.pairs.gz` file **once** across all requested resolutions,
/// applying an optional [`Blacklist`] mask before ICE balancing.
///
/// Returns one `Vec<ChromData>` per resolution in the same order as `opts.resolutions`.
pub fn load_pairs_file_multi_res(
    path: &Path,
    opts: &PairsMultiLoadOptions,
    blacklist: Option<&Blacklist>,
) -> Result<Vec<Vec<ChromData>>, IoError> {
    load_pairs_file_multi_res_with_norm(path, opts, blacklist, BalanceMode::Ice(opts.ice))
}

/// Variant of [`load_pairs_file_multi_res`] using an explicit [`BalanceMode`] (`Ice` or `Robust`).
pub fn load_pairs_file_multi_res_with_norm(
    path: &Path,
    opts: &PairsMultiLoadOptions,
    blacklist: Option<&Blacklist>,
    balance_mode: BalanceMode,
) -> Result<Vec<Vec<ChromData>>, IoError> {
    let pooled = load_pairs_pooled_multi_res_with_norm(
        &[path.to_path_buf()],
        opts,
        blacklist,
        None,
        balance_mode,
    )?;
    Ok(pooled
        .into_iter()
        .map(|per_res| {
            per_res
                .into_iter()
                .map(|item| ChromData {
                    matrix: item.pooled.matrix,
                    bins: item.bins,
                })
                .collect()
        })
        .collect())
}

/// Stream one or more `.pairs` / `.pairs.gz` replicate files (each decompressed **once**
/// across all requested resolutions), sum raw cis counts per chromosome, validate compatible
/// `#chromsize:` headers across files, optionally track per-pixel replicate support above
/// `min_rep_count`, and run masked ICE balancing once per `(resolution, chrom)`.
///
/// Returns one `Vec<PooledPairsChromData>` per resolution in the same order as `opts.resolutions`.
pub fn load_pairs_pooled_multi_res(
    paths: &[PathBuf],
    opts: &PairsMultiLoadOptions,
    blacklist: Option<&Blacklist>,
    min_rep_count: Option<f64>,
) -> Result<Vec<Vec<PooledPairsChromData>>, IoError> {
    load_pairs_pooled_multi_res_with_norm(
        paths,
        opts,
        blacklist,
        min_rep_count,
        BalanceMode::Ice(opts.ice),
    )
}

/// Variant of [`load_pairs_pooled_multi_res`] allowing explicit selection of [`BalanceMode`]
/// (`Ice` or `Robust`) after summing raw cis counts across replicates.
pub fn load_pairs_pooled_multi_res_with_norm(
    paths: &[PathBuf],
    opts: &PairsMultiLoadOptions,
    blacklist: Option<&Blacklist>,
    min_rep_count: Option<f64>,
    balance_mode: BalanceMode,
) -> Result<Vec<Vec<PooledPairsChromData>>, IoError> {
    if opts.resolutions.is_empty() {
        return Ok(Vec::new());
    }
    for &(res, _) in &opts.resolutions {
        if res == 0 {
            return Err(IoError::Malformed("resolution must be > 0".into()));
        }
    }

    let n_res = opts.resolutions.len();
    let filter_set: Option<std::collections::HashSet<&str>> = if opts.chrom_filter.is_empty() {
        None
    } else {
        Some(opts.chrom_filter.iter().map(String::as_str).collect())
    };

    let mut chrom_sizes = opts.chrom_sizes.clone();
    let mut header_chrom_sizes: HashMap<String, u64> = HashMap::new();
    let mut header_chrom_order: Vec<String> = Vec::new();
    let mut data_chrom_order: Vec<String> = Vec::new();
    let mut max_pos_by_chrom: HashMap<String, u64> = HashMap::new();

    type PooledPixelMap = HashMap<(u32, u32), (u64, u16)>;
    type FilePixelMap = HashMap<(u32, u32), u32>;

    // Per-resolution pooled pixel accumulators: (total_raw_count, n_reps_ge_min_rep_count).
    let mut pooled_by_res: Vec<HashMap<String, PooledPixelMap>> = vec![HashMap::new(); n_res];
    let track_support = min_rep_count.is_some();
    let thresh = min_rep_count.unwrap_or(0.0);

    for path in paths {
        let file = StdFile::open(path)?;
        let is_gz = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));

        let mut reader: Box<dyn BufRead> = if is_gz {
            Box::new(BufReader::with_capacity(
                1 << 20,
                MultiGzDecoder::new(file),
            ))
        } else {
            Box::new(BufReader::with_capacity(1 << 20, file))
        };

        let mut col_chr1 = 1usize;
        let mut col_pos1 = 2usize;
        let mut col_chr2 = 3usize;
        let mut col_pos2 = 4usize;

        // When tracking replicate support across files, aggregate this replicate first so
        // `count >= thresh` is evaluated on this replicate's total pixel count.
        let mut per_file_by_res: Vec<HashMap<String, FilePixelMap>> = if track_support {
            vec![HashMap::new(); n_res]
        } else {
            Vec::new()
        };

        let mut line_buf = String::new();
        while reader.read_line(&mut line_buf)? > 0 {
            let line = line_buf.trim_end_matches(['\r', '\n']);
            if line.is_empty() {
                line_buf.clear();
                continue;
            }
            if let Some(rest) = line.strip_prefix('#') {
                if let Some(cs) = rest.strip_prefix("chromsize:") {
                    let mut parts = cs.split_whitespace();
                    if let (Some(chr), Some(len_s)) = (parts.next(), parts.next())
                        && let Ok(len) = len_s.parse::<u64>()
                    {
                        if let Some(&prev_len) = header_chrom_sizes.get(chr)
                            && prev_len != len
                        {
                            return Err(IoError::Malformed(format!(
                                "Conflicting #chromsize for '{chr}' across .pairs inputs: {prev_len} vs {len} (in {})",
                                path.display()
                            )));
                        }
                        header_chrom_sizes.insert(chr.to_string(), len);
                        if !header_chrom_order.iter().any(|x| x == chr) {
                            header_chrom_order.push(chr.to_string());
                        }
                        chrom_sizes.insert(chr.to_string(), len);
                    }
                } else if let Some(cols) = rest.strip_prefix("columns:") {
                    for (idx, name) in cols.split_whitespace().enumerate() {
                        match name {
                            "chr1" | "chrom1" => col_chr1 = idx,
                            "pos1" => col_pos1 = idx,
                            "chr2" | "chrom2" => col_chr2 = idx,
                            "pos2" => col_pos2 = idx,
                            _ => {}
                        }
                    }
                }
                line_buf.clear();
                continue;
            }

            let max_col = col_chr1.max(col_pos1).max(col_chr2).max(col_pos2);
            let mut fields = line.split('\t');
            let mut c1 = "";
            let mut p1_s = "";
            let mut c2 = "";
            let mut p2_s = "";
            let mut ok = true;
            for idx in 0..=max_col {
                let Some(tok) = fields.next() else {
                    ok = false;
                    break;
                };
                if idx == col_chr1 {
                    c1 = tok;
                } else if idx == col_pos1 {
                    p1_s = tok;
                } else if idx == col_chr2 {
                    c2 = tok;
                } else if idx == col_pos2 {
                    p2_s = tok;
                }
            }
            if !ok || c1 != c2 {
                line_buf.clear();
                continue;
            }
            if let Some(ref allow) = filter_set
                && !allow.contains(c1)
            {
                line_buf.clear();
                continue;
            }
            let Ok(p1) = p1_s.parse::<u64>() else {
                line_buf.clear();
                continue;
            };
            let Ok(p2) = p2_s.parse::<u64>() else {
                line_buf.clear();
                continue;
            };

            let p1_0 = p1.saturating_sub(1);
            let p2_0 = p2.saturating_sub(1);
            let mut any_kept = false;

            for (r_idx, &(res, max_d)) in opts.resolutions.iter().enumerate() {
                let b1 = (p1_0 / res) as usize;
                let b2 = (p2_0 / res) as usize;
                if b1 == b2 {
                    continue;
                }
                let (i, j) = if b1 < b2 { (b1, b2) } else { (b2, b1) };
                if j - i > max_d {
                    continue;
                }
                let (Ok(i_u32), Ok(j_u32)) = (u32::try_from(i), u32::try_from(j)) else {
                    continue;
                };
                any_kept = true;

                if track_support {
                    if let Some(pm) = per_file_by_res[r_idx].get_mut(c1) {
                        let e = pm.entry((i_u32, j_u32)).or_insert(0);
                        *e = e.saturating_add(1);
                    } else {
                        let mut pm = HashMap::new();
                        pm.insert((i_u32, j_u32), 1u32);
                        per_file_by_res[r_idx].insert(c1.to_string(), pm);
                    }
                } else if let Some(pm) = pooled_by_res[r_idx].get_mut(c1) {
                    let e = pm.entry((i_u32, j_u32)).or_insert((0, 0));
                    e.0 = e.0.saturating_add(1);
                } else {
                    let mut pm = HashMap::new();
                    pm.insert((i_u32, j_u32), (1u64, 0u16));
                    pooled_by_res[r_idx].insert(c1.to_string(), pm);
                }
            }

            if any_kept {
                let max_p = p1.max(p2);
                if let Some(m) = max_pos_by_chrom.get_mut(c1) {
                    if max_p > *m {
                        *m = max_p;
                    }
                } else {
                    data_chrom_order.push(c1.to_string());
                    max_pos_by_chrom.insert(c1.to_string(), max_p);
                }
            }

            line_buf.clear();
        }

        if track_support {
            for r_idx in 0..n_res {
                for (chrom, pm) in std::mem::take(&mut per_file_by_res[r_idx]) {
                    let dst = pooled_by_res[r_idx].entry(chrom).or_default();
                    for (key, cnt) in pm {
                        let e = dst.entry(key).or_insert((0, 0));
                        e.0 = e.0.saturating_add(u64::from(cnt));
                        if f64::from(cnt) >= thresh {
                            e.1 = e.1.saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    // Deterministic chromosome ordering:
    // 1. `#chromsize:` header order first
    // 2. remaining `opts.chrom_sizes` keys in lexicographically sorted order
    // 3. any data-only chromosomes not in headers or `opts.chrom_sizes`, in first-seen order
    let mut chrom_order = header_chrom_order;
    let mut extra_chroms: Vec<&String> = opts
        .chrom_sizes
        .keys()
        .filter(|chr| !chrom_order.iter().any(|x| x == *chr))
        .collect();
    extra_chroms.sort();
    for chr in extra_chroms {
        chrom_order.push(chr.clone());
    }
    for chr in data_chrom_order {
        if !chrom_order.iter().any(|x| x == &chr) {
            chrom_order.push(chr);
        }
    }

    let mut all_results: Vec<Vec<PooledPairsChromData>> = Vec::with_capacity(n_res);
    for (r_idx, &(res, max_d)) in opts.resolutions.iter().enumerate() {
        let mut per_res_out = Vec::new();
        for chrom in &chrom_order {
            if let Some(ref allow) = filter_set
                && !allow.contains(chrom.as_str())
            {
                continue;
            }
            let Some(pixel_map) = pooled_by_res[r_idx].remove(chrom) else {
                continue;
            };
            let len_bp = chrom_sizes
                .get(chrom)
                .copied()
                .or_else(|| max_pos_by_chrom.get(chrom).copied())
                .unwrap_or(0);
            if len_bp == 0 {
                continue;
            }
            let n_bins = len_bp.div_ceil(res) as usize;

            let mut entries: Vec<(u32, u32, f64, u16)> = pixel_map
                .into_iter()
                .filter_map(|((i, j), (cnt, sup))| {
                    if cnt > 0 && (i as usize) < n_bins && (j as usize) < n_bins && i < j {
                        Some((i, j, cnt as f64, sup))
                    } else {
                        None
                    }
                })
                .collect();
            entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut row_ptr = vec![0usize; n_bins + 1];
            let mut col_idx = Vec::with_capacity(entries.len());
            let mut counts = Vec::with_capacity(entries.len());
            let mut rep_sup = if track_support {
                Vec::with_capacity(entries.len())
            } else {
                Vec::new()
            };

            for (i, j, cnt, sup) in entries {
                row_ptr[i as usize + 1] += 1;
                col_idx.push(j);
                counts.push(cnt);
                if track_support {
                    rep_sup.push(sup);
                }
            }
            for r in 0..n_bins {
                row_ptr[r + 1] += row_ptr[r];
            }

            let matrix = ChromMatrix::from_csr(
                chrom.clone(),
                len_bp,
                res,
                n_bins,
                max_d,
                row_ptr,
                col_idx,
                counts,
            );
            let bl_mask = blacklist.map(|bl| bl.mask_for_chrom(chrom, n_bins, res, len_bp));
            let bins = balance_matrix(&matrix, balance_mode, bl_mask.as_deref());
            let pooled = PooledChromMatrix::from_parts(
                matrix,
                if track_support { Some(rep_sup) } else { None },
                min_rep_count,
            );
            per_res_out.push(PooledPairsChromData { pooled, bins });
        }
        all_results.push(per_res_out);
    }

    Ok(all_results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn pairs_gz_roundtrip_loads_and_balances() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.pairs.gz");
        {
            let f = StdFile::create(&path).unwrap();
            let mut gz = GzEncoder::new(f, Compression::default());
            writeln!(gz, "## pairs format v1.0").unwrap();
            writeln!(gz, "#chromsize: chr1 100000").unwrap();
            writeln!(gz, "#columns: readID chr1 pos1 chr2 pos2 strand1 strand2").unwrap();
            // Create dense enough contacts across 10 bins (10kb) so ICE succeeds.
            let mut id = 0usize;
            for i in 0..10u64 {
                for j in (i + 1)..10u64 {
                    for _ in 0..5 {
                        id += 1;
                        writeln!(
                            gz,
                            "r{id}\tchr1\t{}\tchr1\t{}\t+\t-",
                            i * 10_000 + 500,
                            j * 10_000 + 500
                        )
                        .unwrap();
                    }
                }
            }
            gz.finish().unwrap();
        }

        let opts = PairsLoadOptions {
            resolution: 10_000,
            max_dist_bins: 10,
            chrom_filter: vec![],
            chrom_sizes: HashMap::new(),
            ice: IceConfig {
                min_nnz: 1,
                ignore_diags: 1,
                ..IceConfig::default()
            },
        };
        let chroms = load_pairs_file(&path, &opts).unwrap();
        assert_eq!(chroms.len(), 1);
        assert_eq!(chroms[0].matrix.chrom, "chr1");
        assert_eq!(chroms[0].matrix.n_bins, 10);
        assert_eq!(chroms[0].matrix.get(0, 1), 5.0);
        assert!(chroms[0].bins.valid.iter().all(|&v| v));
    }

    #[test]
    fn cooler_uri_parse_variants() {
        let u1 = CoolerUri::parse("/tmp/test.mcool::/resolutions/10000/", None).unwrap();
        assert_eq!(u1.path, PathBuf::from("/tmp/test.mcool"));
        assert_eq!(u1.group, "resolutions/10000");

        let u2 = CoolerUri::parse("/tmp/test.mcool", Some(5000)).unwrap();
        assert_eq!(u2.path, PathBuf::from("/tmp/test.mcool"));
        assert_eq!(u2.group, "resolutions/5000");

        let u3 = CoolerUri::parse("/tmp/single.cool", None).unwrap();
        assert_eq!(u3.path, PathBuf::from("/tmp/single.cool"));
        assert!(u3.group.is_empty());

        assert!(CoolerUri::parse("/tmp/test.mcool", Some(0)).is_err());
    }

    #[test]
    fn pairs_on_the_fly_aggregation_and_deterministic_chrom_sizes_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi_chrom.pairs");
        {
            let mut f = StdFile::create(&path).unwrap();
            writeln!(f, "## pairs format v1.0").unwrap();
            writeln!(f, "#columns: readID chr1 pos1 chr2 pos2 strand1 strand2").unwrap();
            // Intentionally write chromosomes in unsorted order (chrC, chrA, chrB) with
            // duplicate reads at the same pixel (including reversed orientations) + out-of-band reads.
            for rep in 0..7 {
                writeln!(f, "rC{rep}\tchrC\t500\tchrC\t20500\t+\t-").unwrap();
                writeln!(f, "rA{rep}\tchrA\t20500\tchrA\t500\t+\t-").unwrap();
                writeln!(f, "rB{rep}\tchrB\t10500\tchrB\t30500\t+\t-").unwrap();
            }
            // Additional reversed reads on chrC (0, 2) -> total count must equal 10.
            for rep in 0..3 {
                writeln!(f, "rCrev{rep}\tchrC\t25000\tchrC\t1000\t-\t+").unwrap();
            }
            // Out-of-band read on chrC (d = 5 > max_dist_bins = 3) -> must be ignored.
            writeln!(f, "rCfar\tchrC\t500\tchrC\t50500\t+\t-").unwrap();
        }

        let mut chrom_sizes = HashMap::new();
        chrom_sizes.insert("chrC".to_string(), 60_000);
        chrom_sizes.insert("chrB".to_string(), 60_000);
        chrom_sizes.insert("chrA".to_string(), 60_000);

        let opts = PairsLoadOptions {
            resolution: 10_000,
            max_dist_bins: 3,
            chrom_filter: vec![],
            chrom_sizes,
            ice: IceConfig {
                min_nnz: 1,
                ignore_diags: 1,
                ..IceConfig::default()
            },
        };

        let chroms = load_pairs_file(&path, &opts).unwrap();
        let names: Vec<&str> = chroms.iter().map(|c| c.matrix.chrom.as_str()).collect();
        // No `#chromsize:` header -> must follow deterministic sorted `opts.chrom_sizes` order!
        assert_eq!(names, vec!["chrA", "chrB", "chrC"]);
        assert_eq!(chroms[0].matrix.get(0, 2), 7.0);
        assert_eq!(chroms[1].matrix.get(1, 3), 7.0);
        assert_eq!(chroms[2].matrix.get(0, 2), 10.0);
        assert_eq!(chroms[2].matrix.get(0, 5), 0.0);
    }
}
