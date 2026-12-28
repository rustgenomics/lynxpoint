//! Pure-Rust `.pairs` / `.pairs.gz` / `.pairs.bgz` binning into Cooler v3 (`.cool`) and
//! multi-resolution Cooler (`.mcool`) HDF5 files (`#![forbid(unsafe_code)]`, zero C/libhdf5).
//!
//! Supports:
//! - Single or multiple `.pairs` inputs (summed across replicates)
//! - Single-resolution `.cool` and multi-resolution `.mcool` (`-r 1000,5000,10000,25000`)
//! - Fast in-memory coarsening (`zoomify`) for coarser resolutions divisible by the base resolution
//! - Optional integrated balancing (`robust`, `ice`, or `both`) with `--blacklist` masking in one pass
//! - Both cis+trans (Cooler default) and `--cis-only` modes
//! - Standard Cooler v3 / MCOOL v2 HDF5 schema readable by Python `cooler`, `cooltools`, `h5py`,
//!   `Mustache`, `Peakachu`, `HiGlass`, and `lynxpoint`

use std::collections::{HashMap, HashSet};
use std::fs::File as StdFile;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use tracing::info;

use crate::balance::{BalancePreset, default_balance_max_dist_bp, rescale_weights_to_unit_marginal};
use crate::blacklist::Blacklist;
use crate::expected::{BalanceMode, IceConfig, RobustConfig, balance_matrix};
use crate::io::{IoError, read_chrom_sizes};
use crate::matrix::ChromMatrix;

/// Which balancing weight column(s) to compute and embed when running `lynxpoint bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinBalanceMode {
    None,
    Robust,
    Ice,
    Both,
}

/// Configuration for `lynxpoint bin`.
#[derive(Debug, Clone)]
pub struct BinCoolConfig {
    /// Target resolutions in bp (must be non-empty, > 0; automatically sorted ascending & deduped).
    pub resolutions: Vec<u64>,
    /// Optional explicit chrom.sizes file (overrides or supplements `#chromsize:` headers).
    pub chrom_sizes_path: Option<PathBuf>,
    /// Optional chromosome subset to retain.
    pub chroms: Option<Vec<String>>,
    /// Optional genome assembly label stored in Cooler metadata (`"unknown"` if absent in header).
    pub assembly: Option<String>,
    /// Exclude inter-chromosomal (trans) contacts to reduce file size and memory.
    pub cis_only: bool,
    /// Optional maximum cis distance in bp (`None` = keep all cis contacts).
    pub max_dist_bp: Option<u64>,
    /// Force multi-resolution `.mcool` container even for a single resolution.
    pub force_mcool: bool,
    /// Embedded balancing mode (`None`, `Robust`, `Ice`, or `Both`).
    pub balance: BinBalanceMode,
    /// Robust balancer settings when `balance` includes `Robust`.
    pub robust_cfg: RobustConfig,
    /// ICE balancer settings when `balance` includes `Ice`.
    pub ice_cfg: IceConfig,
    /// Cis balancing distance cap (`None` = resolution-adaptive 2 Mb / 10 Mb; `Some(0)` = full chrom).
    pub balance_max_dist_bp: Option<u64>,
    /// Keep raw-count scale for robust weights instead of Cooler's unit-marginal scale.
    pub raw_scale: bool,
    /// Weight dataset name for robust weights (default `"robust_weight"`).
    pub robust_weight_name: String,
    /// Weight dataset name for ICE weights (default `"weight"`).
    pub ice_weight_name: String,
}

impl Default for BinCoolConfig {
    fn default() -> Self {
        Self {
            resolutions: vec![5_000],
            chrom_sizes_path: None,
            chroms: None,
            assembly: None,
            cis_only: false,
            max_dist_bp: None,
            force_mcool: false,
            balance: BinBalanceMode::None,
            robust_cfg: BalancePreset::Diploid.robust_config(),
            ice_cfg: IceConfig::default(),
            balance_max_dist_bp: None,
            raw_scale: false,
            robust_weight_name: "robust_weight".to_string(),
            ice_weight_name: "weight".to_string(),
        }
    }
}

/// Summary statistics for one written Cooler resolution.
#[derive(Debug, Clone)]
pub struct BinnedResSummary {
    pub resolution: u64,
    pub n_bins: usize,
    pub nnz: usize,
    pub total_count: u64,
    pub robust_valid_bins: Option<usize>,
    pub ice_valid_bins: Option<usize>,
}

/// Summary returned by [`bin_pairs_to_cooler`].
#[derive(Debug, Clone)]
pub struct BinCoolResult {
    pub output_path: PathBuf,
    pub is_mcool: bool,
    pub n_chroms: usize,
    pub total_pairs_read: u64,
    pub total_pairs_binned: u64,
    pub resolutions: Vec<BinnedResSummary>,
    pub elapsed_secs: f64,
}

#[derive(Debug, Clone)]
struct ChromEntry {
    name: String,
    length: u64,
}

#[derive(Debug, Clone)]
struct ResGrid {
    res: u64,
    chrom_offsets: Vec<usize>, // len = n_chroms + 1
    n_bins: usize,
}

impl ResGrid {
    fn new(chroms: &[ChromEntry], res: u64) -> Self {
        let mut offsets = Vec::with_capacity(chroms.len() + 1);
        let mut cur = 0usize;
        offsets.push(0);
        for c in chroms {
            let nb = c.length.div_ceil(res) as usize;
            cur += nb;
            offsets.push(cur);
        }
        Self {
            res,
            chrom_offsets: offsets,
            n_bins: cur,
        }
    }
}

/// Compact sorted unique upper-triangular pixel store `(bin1, bin2, count)`.
#[derive(Debug, Clone)]
struct SparsePixels {
    bin1: Vec<u32>,
    bin2: Vec<u32>,
    count: Vec<u64>,
    total_count: u64,
}

impl SparsePixels {
    fn from_runs(runs: Vec<(u64, u64)>) -> Self {
        let mut bin1 = Vec::with_capacity(runs.len());
        let mut bin2 = Vec::with_capacity(runs.len());
        let mut count = Vec::with_capacity(runs.len());
        let mut total = 0u64;
        for (key, c) in runs {
            if c == 0 {
                continue;
            }
            bin1.push((key >> 32) as u32);
            bin2.push((key & 0xFFFF_FFFF) as u32);
            count.push(c);
            total += c;
        }
        Self {
            bin1,
            bin2,
            count,
            total_count: total,
        }
    }

    fn nnz(&self) -> usize {
        self.bin1.len()
    }
}

/// Memory-bounded streaming accumulator for `(bin1_id, bin2_id)` keys.
struct PixelAccumulator {
    pending: Vec<u64>,
    merged: Vec<(u64, u64)>,
    flush_threshold: usize,
}

impl PixelAccumulator {
    fn new(flush_threshold: usize) -> Self {
        Self {
            pending: Vec::with_capacity(flush_threshold.min(1_048_576)),
            merged: Vec::new(),
            flush_threshold: flush_threshold.max(65_536),
        }
    }

    #[inline]
    fn push(&mut self, b1: u32, b2: u32) {
        let (lo, hi) = if b1 <= b2 { (b1, b2) } else { (b2, b1) };
        let key = ((lo as u64) << 32) | (hi as u64);
        self.pending.push(key);
        if self.pending.len() >= self.flush_threshold {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        self.pending.par_sort_unstable();
        // Run-length encode sorted pending keys
        let mut batch: Vec<(u64, u64)> = Vec::new();
        let mut prev = self.pending[0];
        let mut cnt = 1u64;
        for &k in &self.pending[1..] {
            if k == prev {
                cnt += 1;
            } else {
                batch.push((prev, cnt));
                prev = k;
                cnt = 1;
            }
        }
        batch.push((prev, cnt));
        self.pending.clear();

        if self.merged.is_empty() {
            self.merged = batch;
            return;
        }
        // Linear two-pointer merge of sorted `(key, count)` runs
        let mut out = Vec::with_capacity(self.merged.len() + batch.len() / 2);
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.merged.len() && j < batch.len() {
            let (ka, ca) = self.merged[i];
            let (kb, cb) = batch[j];
            if ka < kb {
                out.push((ka, ca));
                i += 1;
            } else if kb < ka {
                out.push((kb, cb));
                j += 1;
            } else {
                out.push((ka, ca + cb));
                i += 1;
                j += 1;
            }
        }
        if i < self.merged.len() {
            out.extend_from_slice(&self.merged[i..]);
        }
        if j < batch.len() {
            out.extend_from_slice(&batch[j..]);
        }
        self.merged = out;
    }

    fn finish(mut self) -> SparsePixels {
        self.flush();
        SparsePixels::from_runs(self.merged)
    }
}

/// Coarsen a fine-resolution [`SparsePixels`] by an exact integer factor `factor = coarse / fine`.
fn coarsen_pixels(
    fine: &SparsePixels,
    fine_grid: &ResGrid,
    coarse_grid: &ResGrid,
    factor: usize,
) -> SparsePixels {
    let n_chroms = fine_grid.chrom_offsets.len().saturating_sub(1);
    // Precompute O(1) mapping from fine global bin -> coarse global bin
    let mut bin_map = vec![0u32; fine_grid.n_bins];
    for c in 0..n_chroms {
        let f0 = fine_grid.chrom_offsets[c];
        let f1 = fine_grid.chrom_offsets[c + 1];
        let c0 = coarse_grid.chrom_offsets[c];
        for (fb, dst) in bin_map.iter_mut().enumerate().take(f1).skip(f0) {
            *dst = (c0 + (fb - f0) / factor) as u32;
        }
    }

    let mut pairs: Vec<(u64, u64)> = fine
        .bin1
        .par_iter()
        .zip(fine.bin2.par_iter())
        .zip(fine.count.par_iter())
        .map(|((&b1, &b2), &cnt)| {
            let cb1 = bin_map[b1 as usize];
            let cb2 = bin_map[b2 as usize];
            let (lo, hi) = if cb1 <= cb2 { (cb1, cb2) } else { (cb2, cb1) };
            ((((lo as u64) << 32) | (hi as u64)), cnt)
        })
        .collect();

    pairs.par_sort_unstable_by_key(|&(k, _)| k);

    let mut collapsed = Vec::with_capacity(pairs.len() / 2 + 1);
    if !pairs.is_empty() {
        let mut prev = pairs[0].0;
        let mut sum = pairs[0].1;
        for &(k, c) in &pairs[1..] {
            if k == prev {
                sum += c;
            } else {
                collapsed.push((prev, sum));
                prev = k;
                sum = c;
            }
        }
        collapsed.push((prev, sum));
    }
    SparsePixels::from_runs(collapsed)
}

fn open_pairs_reader(path: &Path) -> Result<Box<dyn BufRead>, IoError> {
    let mut f = StdFile::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    drop(f);
    let f2 = StdFile::open(path)?;
    if n == 2 && magic == [0x1f, 0x8b] {
        Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            MultiGzDecoder::new(BufReader::with_capacity(1 << 20, f2)),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 20, f2)))
    }
}

/// Inspect `#chromsize:` and `#genome_assembly:` headers across all `.pairs` inputs.
fn resolve_chroms_and_assembly(
    inputs: &[PathBuf],
    chrom_sizes_path: Option<&Path>,
    chrom_filter: Option<&HashSet<String>>,
    assembly_override: Option<&str>,
) -> Result<(Vec<ChromEntry>, String), IoError> {
    let mut header_order: Vec<String> = Vec::new();
    let mut header_lens: HashMap<String, u64> = HashMap::new();
    let mut detected_assembly: Option<String> = None;

    for path in inputs {
        let mut reader = open_pairs_reader(path)?;
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            if !line.starts_with('#') {
                break;
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("#chromsize:") {
                let mut parts = rest.split_whitespace();
                if let (Some(chr), Some(len_s)) = (parts.next(), parts.next())
                    && let Ok(len) = len_s.parse::<u64>()
                    && len > 0
                {
                    if let Some(&prev) = header_lens.get(chr) {
                        if prev != len {
                            return Err(IoError::Malformed(format!(
                                "Conflicting #chromsize for '{chr}': {prev} vs {len} (in {})",
                                path.display()
                            )));
                        }
                    } else {
                        header_order.push(chr.to_string());
                        header_lens.insert(chr.to_string(), len);
                    }
                }
            } else if let Some(rest) = trimmed.strip_prefix("#genome_assembly:")
                && detected_assembly.is_none()
            {
                let a = rest.trim();
                if !a.is_empty() {
                    detected_assembly = Some(a.to_string());
                }
            }
        }
    }

    let mut entries: Vec<ChromEntry> = Vec::new();
    if let Some(cs_path) = chrom_sizes_path {
        // Preserve file order of explicit chrom.sizes file
        let file = StdFile::open(cs_path)?;
        let mut rdr = BufReader::new(file);
        let mut line = String::new();
        let mut seen = HashSet::new();
        while rdr.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let mut parts = trimmed.split_whitespace();
                if let (Some(chr), Some(len_s)) = (parts.next(), parts.next())
                    && let Ok(len) = len_s.parse::<u64>()
                    && len > 0
                    && seen.insert(chr.to_string())
                {
                    entries.push(ChromEntry {
                        name: chr.to_string(),
                        length: len,
                    });
                }
            }
            line.clear();
        }
        // Sanity check via read_chrom_sizes fallback if empty
        if entries.is_empty() {
            let map = read_chrom_sizes(cs_path)?;
            let mut keys: Vec<String> = map.keys().cloned().collect();
            keys.sort();
            for k in keys {
                entries.push(ChromEntry {
                    length: map[&k],
                    name: k,
                });
            }
        }
    } else if !header_order.is_empty() {
        for name in header_order {
            let length = header_lens[&name];
            entries.push(ChromEntry { name, length });
        }
    } else {
        return Err(IoError::Malformed(
            "No #chromsize: headers found in .pairs input; please pass --chrom-sizes <path>".into(),
        ));
    }

    if let Some(filter) = chrom_filter {
        entries.retain(|c| filter.contains(&c.name));
        for req in filter {
            if !entries.iter().any(|c| c.name == *req) {
                return Err(IoError::ChromNotFound(req.clone()));
            }
        }
    }

    if entries.is_empty() {
        return Err(IoError::Malformed(
            "No chromosomes remaining after filtering".into(),
        ));
    }

    let assembly = assembly_override
        .map(ToOwned::to_owned)
        .or(detected_assembly)
        .unwrap_or_else(|| "unknown".to_string());

    Ok((entries, assembly))
}

/// Build per-chromosome banded [`ChromMatrix`] views from [`SparsePixels`] and compute
/// genome-wide Cooler multiplicative weights (`NaN` for masked bins).
fn compute_weights_from_pixels(
    chroms: &[ChromEntry],
    grid: &ResGrid,
    pixels: &SparsePixels,
    mode: BalanceMode,
    balance_max_dist_bp: Option<u64>,
    raw_scale: bool,
    blacklist: Option<&Blacklist>,
) -> (Vec<f64>, usize) {
    let n_chroms = chroms.len();
    let max_dist_bp = balance_max_dist_bp.unwrap_or_else(|| default_balance_max_dist_bp(grid.res));

    // Locate pixel slice boundaries per chromosome using binary search on sorted bin1
    let mut weights = vec![f64::NAN; grid.n_bins];
    let mut valid_total = 0usize;

    for c in 0..n_chroms {
        let ch = &chroms[c];
        let b_start = grid.chrom_offsets[c];
        let b_end = grid.chrom_offsets[c + 1];
        let n_bins = b_end.saturating_sub(b_start);
        if n_bins == 0 {
            continue;
        }
        let max_dist_bins = if max_dist_bp == 0 {
            n_bins.saturating_sub(1)
        } else {
            ((max_dist_bp / grid.res) as usize).min(n_bins.saturating_sub(1))
        };

        let p_lo = pixels.bin1.partition_point(|&b| (b as usize) < b_start);
        let p_hi = pixels.bin1.partition_point(|&b| (b as usize) < b_end);

        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx = Vec::new();
        let mut counts = Vec::new();
        for k in p_lo..p_hi {
            let b1 = pixels.bin1[k] as usize;
            let b2 = pixels.bin2[k] as usize;
            if b2 <= b1 || b2 >= b_end {
                continue;
            }
            let d = b2 - b1;
            if d > max_dist_bins {
                continue;
            }
            let lr = b1 - b_start;
            let lc = (b2 - b_start) as u32;
            row_ptr[lr + 1] += 1;
            col_idx.push(lc);
            counts.push(pixels.count[k] as f64);
        }
        for r in 0..n_bins {
            row_ptr[r + 1] += row_ptr[r];
        }

        let matrix = ChromMatrix::from_csr(
            ch.name.clone(),
            ch.length,
            grid.res,
            n_bins,
            max_dist_bins,
            row_ptr,
            col_idx,
            counts,
        );
        let bl_mask = blacklist.map(|bl| bl.mask_for_chrom(&ch.name, n_bins, grid.res, ch.length));
        let mut meta = balance_matrix(&matrix, mode, bl_mask.as_deref());
        if matches!(mode, BalanceMode::Robust(_)) && !raw_scale {
            rescale_weights_to_unit_marginal(&matrix, &mut meta.weights, meta.ignore_diags);
        }

        for (local_i, &w) in meta.weights.iter().enumerate() {
            if w > 0.0 && w.is_finite() {
                weights[b_start + local_i] = w;
                valid_total += 1;
            }
        }
    }

    (weights, valid_total)
}

#[cfg(feature = "hdf5-pure")]
struct WeightColumnSpec<'a> {
    name: &'a str,
    values: &'a [f64],
    mode: BalanceMode,
}

#[cfg(feature = "hdf5-pure")]
trait Hdf5GroupSink {
    fn sink_set_attr(&mut self, name: &str, value: hdf5_pure::AttrValue);
    fn sink_create_group(&mut self, name: &str) -> hdf5_pure::GroupBuilder;
    fn sink_add_group(&mut self, group: hdf5_pure::FinishedGroup);
}

#[cfg(feature = "hdf5-pure")]
impl Hdf5GroupSink for hdf5_pure::FileBuilder {
    fn sink_set_attr(&mut self, name: &str, value: hdf5_pure::AttrValue) {
        self.set_attr(name, value);
    }
    fn sink_create_group(&mut self, name: &str) -> hdf5_pure::GroupBuilder {
        self.create_group(name)
    }
    fn sink_add_group(&mut self, group: hdf5_pure::FinishedGroup) {
        self.add_group(group);
    }
}

#[cfg(feature = "hdf5-pure")]
impl Hdf5GroupSink for hdf5_pure::GroupBuilder {
    fn sink_set_attr(&mut self, name: &str, value: hdf5_pure::AttrValue) {
        self.set_attr(name, value);
    }
    fn sink_create_group(&mut self, name: &str) -> hdf5_pure::GroupBuilder {
        self.create_group(name)
    }
    fn sink_add_group(&mut self, group: hdf5_pure::FinishedGroup) {
        self.add_group(group);
    }
}

/// Populate a single Cooler v3 HDF5 group (either root `/` for `.cool` or `/resolutions/<bp>` for `.mcool`).
#[cfg(feature = "hdf5-pure")]
fn populate_cooler_group<S: Hdf5GroupSink>(
    sink: &mut S,
    chroms: &[ChromEntry],
    grid: &ResGrid,
    pixels: &SparsePixels,
    assembly: &str,
    weight_cols: &[WeightColumnSpec<'_>],
) -> Result<(), IoError> {
    use hdf5_pure::{AttrValue, DeflateLevel};

    let n_chroms = chroms.len();
    let n_bins = grid.n_bins;
    let nnz = pixels.nnz();

    // Standard Cooler v3 group attributes (variable-length UTF-8 strings so h5py/cooler decode as str)
    sink.sink_set_attr("format", AttrValue::VarLenString("HDF5::Cooler".to_string()));
    sink.sink_set_attr("format-version", AttrValue::I64(3));
    sink.sink_set_attr(
        "format-url",
        AttrValue::VarLenString("https://github.com/open2c/cooler".to_string()),
    );
    sink.sink_set_attr("bin-type", AttrValue::VarLenString("fixed".to_string()));
    sink.sink_set_attr("bin-size", AttrValue::I64(grid.res as i64));
    sink.sink_set_attr(
        "storage-mode",
        AttrValue::VarLenString("symmetric-upper".to_string()),
    );
    sink.sink_set_attr(
        "genome-assembly",
        AttrValue::VarLenString(assembly.to_string()),
    );
    sink.sink_set_attr(
        "generated-by",
        AttrValue::VarLenString(format!("lynxpoint-{}", env!("CARGO_PKG_VERSION"))),
    );
    sink.sink_set_attr("metadata", AttrValue::VarLenString("{}".to_string()));
    sink.sink_set_attr("nchroms", AttrValue::I64(n_chroms as i64));
    sink.sink_set_attr("nbins", AttrValue::I64(n_bins as i64));
    sink.sink_set_attr("nnz", AttrValue::I64(nnz as i64));
    sink.sink_set_attr("sum", AttrValue::I64(pixels.total_count as i64));

    // 1. chroms/
    let chrom_names: Vec<&str> = chroms.iter().map(|c| c.name.as_str()).collect();
    let chrom_lens: Vec<i64> = chroms.iter().map(|c| c.length as i64).collect();
    let mut chroms_grp = sink.sink_create_group("chroms");
    chroms_grp
        .create_dataset("name")
        .with_strings(&chrom_names)
        .map_err(|e| IoError::Malformed(format!("Failed encoding chrom names: {e}")))?;
    let c_chunk = (n_chroms as u64).max(1);
    chroms_grp
        .create_dataset("length")
        .with_i64_data(&chrom_lens)
        .with_chunks(&[c_chunk])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    sink.sink_add_group(chroms_grp.finish());

    // 2. bins/
    let mut bin_chrom = Vec::with_capacity(n_bins);
    let mut bin_start = Vec::with_capacity(n_bins);
    let mut bin_end = Vec::with_capacity(n_bins);
    for (cid, ch) in chroms.iter().enumerate() {
        let nb = grid.chrom_offsets[cid + 1] - grid.chrom_offsets[cid];
        for i in 0..nb {
            let st = (i as u64) * grid.res;
            let en = (st + grid.res).min(ch.length);
            bin_chrom.push(cid as i32);
            bin_start.push(st as i64);
            bin_end.push(en as i64);
        }
    }
    let bin_chunk = (n_bins as u64).clamp(1, 65_536);
    let mut bins_grp = sink.sink_create_group("bins");
    bins_grp
        .create_dataset("chrom")
        .with_i32_data(&bin_chrom)
        .with_chunks(&[bin_chunk])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    bins_grp
        .create_dataset("start")
        .with_i64_data(&bin_start)
        .with_chunks(&[bin_chunk])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    bins_grp
        .create_dataset("end")
        .with_i64_data(&bin_end)
        .with_chunks(&[bin_chunk])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);

    for wc in weight_cols {
        let ds = bins_grp.create_dataset(wc.name);
        ds.with_f64_data(wc.values)
            .with_chunks(&[bin_chunk])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
        ds.set_attr("cis_only", AttrValue::U8(1));
        ds.set_attr("divisive_weights", AttrValue::U8(0));
        match wc.mode {
            BalanceMode::Robust(rc) => {
                ds.set_attr("ignore_diags", AttrValue::I64(rc.ignore_diags as i64));
                ds.set_attr("mad_max", AttrValue::F64(rc.mad_max));
                ds.set_attr("min_nnz", AttrValue::I64(rc.min_nnz as i64));
                ds.set_attr("min_count", AttrValue::F64(rc.min_count));
                ds.set_attr(
                    "lynxpoint_method",
                    AttrValue::VarLenString("robust".to_string()),
                );
                ds.set_attr("huber_delta", AttrValue::F64(rc.huber_delta));
                ds.set_attr("max_bias_fold", AttrValue::F64(rc.max_bias_fold));
                ds.set_attr("bias_ridge", AttrValue::F64(rc.bias_ridge));
            }
            BalanceMode::Ice(ic) => {
                ds.set_attr("ignore_diags", AttrValue::I64(ic.ignore_diags as i64));
                ds.set_attr("mad_max", AttrValue::F64(ic.mad_max));
                ds.set_attr("min_nnz", AttrValue::I64(ic.min_nnz as i64));
                ds.set_attr("min_count", AttrValue::F64(ic.min_count));
                ds.set_attr(
                    "lynxpoint_method",
                    AttrValue::VarLenString("ice".to_string()),
                );
            }
        }
    }
    sink.sink_add_group(bins_grp.finish());

    // 3. pixels/
    let b1_i64: Vec<i64> = pixels.bin1.iter().map(|&v| v as i64).collect();
    let b2_i64: Vec<i64> = pixels.bin2.iter().map(|&v| v as i64).collect();
    let max_cnt = pixels.count.iter().copied().max().unwrap_or(0);
    let pix_chunk = (nnz as u64).clamp(1, 262_144);
    let mut pixels_grp = sink.sink_create_group("pixels");
    if nnz > 0 {
        pixels_grp
            .create_dataset("bin1_id")
            .with_i64_data(&b1_i64)
            .with_chunks(&[pix_chunk])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
        pixels_grp
            .create_dataset("bin2_id")
            .with_i64_data(&b2_i64)
            .with_chunks(&[pix_chunk])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
        if max_cnt <= i32::MAX as u64 {
            let cnt_i32: Vec<i32> = pixels.count.iter().map(|&v| v as i32).collect();
            pixels_grp
                .create_dataset("count")
                .with_i32_data(&cnt_i32)
                .with_chunks(&[pix_chunk])
                .with_shuffle()
                .with_deflate(DeflateLevel::Six);
        } else {
            let cnt_i64: Vec<i64> = pixels.count.iter().map(|&v| v as i64).collect();
            pixels_grp
                .create_dataset("count")
                .with_i64_data(&cnt_i64)
                .with_chunks(&[pix_chunk])
                .with_shuffle()
                .with_deflate(DeflateLevel::Six);
        }
    } else {
        pixels_grp.create_dataset("bin1_id").with_i64_data(&[]);
        pixels_grp.create_dataset("bin2_id").with_i64_data(&[]);
        pixels_grp.create_dataset("count").with_i32_data(&[]);
    }
    sink.sink_add_group(pixels_grp.finish());

    // 4. indexes/
    let chrom_off_i64: Vec<i64> = grid.chrom_offsets.iter().map(|&v| v as i64).collect();
    let mut bin1_off = vec![0i64; n_bins + 1];
    for &b1 in &pixels.bin1 {
        let idx = b1 as usize;
        if idx < n_bins {
            bin1_off[idx + 1] += 1;
        }
    }
    for i in 0..n_bins {
        bin1_off[i + 1] += bin1_off[i];
    }
    let idx_chunk = ((n_bins + 1) as u64).clamp(1, 65_536);
    let mut idx_grp = sink.sink_create_group("indexes");
    idx_grp
        .create_dataset("chrom_offset")
        .with_i64_data(&chrom_off_i64);
    idx_grp
        .create_dataset("bin1_offset")
        .with_i64_data(&bin1_off)
        .with_chunks(&[idx_chunk])
        .with_shuffle()
        .with_deflate(DeflateLevel::Six);
    sink.sink_add_group(idx_grp.finish());

    Ok(())
}

/// Bin one or more 4DN `.pairs` / `.pairs.gz` / `.pairs.bgz` files into a `.cool` or `.mcool`
/// HDF5 file using pure-Rust `hdf5-pure`, optionally computing `robust` and/or `ice` weights
/// in the same pass.
#[cfg(feature = "hdf5-pure")]
pub fn bin_pairs_to_cooler(
    inputs: &[PathBuf],
    output_path: &Path,
    cfg: &BinCoolConfig,
    blacklist: Option<&Blacklist>,
) -> Result<BinCoolResult, IoError> {
    use hdf5_pure::{AttrValue, FileBuilder};

    if inputs.is_empty() {
        return Err(IoError::Malformed("At least one .pairs input is required".into()));
    }
    if cfg.resolutions.is_empty() || cfg.resolutions.contains(&0) {
        return Err(IoError::InvalidCoolerUri(
            "All resolutions must be > 0 bp".into(),
        ));
    }

    let t0 = Instant::now();
    let mut resolutions = cfg.resolutions.clone();
    resolutions.sort_unstable();
    resolutions.dedup();

    let is_mcool = cfg.force_mcool
        || resolutions.len() > 1
        || output_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mcool"));

    let chrom_filter: Option<HashSet<String>> = cfg
        .chroms
        .as_ref()
        .map(|list| list.iter().cloned().collect());

    let (chroms, assembly) = resolve_chroms_and_assembly(
        inputs,
        cfg.chrom_sizes_path.as_deref(),
        chrom_filter.as_ref(),
        cfg.assembly.as_deref(),
    )?;

    let chrom_to_id: HashMap<String, usize> = chroms
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.clone(), i))
        .collect();

    // Determine which resolutions must be binned directly from `.pairs` vs coarsened from `resolutions[0]`.
    let base_res = resolutions[0];
    let mut direct_res_indices: Vec<usize> = vec![0];
    for (idx, &r) in resolutions.iter().enumerate().skip(1) {
        if r % base_res != 0 {
            direct_res_indices.push(idx);
        }
    }

    let grids: Vec<ResGrid> = resolutions.iter().map(|&r| ResGrid::new(&chroms, r)).collect();
    let mut accumulators: Vec<PixelAccumulator> = direct_res_indices
        .iter()
        .map(|_| PixelAccumulator::new(4_000_000))
        .collect();

    // Single streaming pass over all `.pairs` / `.pairs.gz` inputs
    let mut total_pairs_read = 0u64;
    let mut total_pairs_binned = 0u64;
    for path in inputs {
        let mut reader = open_pairs_reader(path)?;
        let mut line = String::new();
        // Default 4DN .pairs columns: readID(0) chr1(1) pos1(2) chr2(3) pos2(4) ...
        let mut col_c1 = 1usize;
        let mut col_p1 = 2usize;
        let mut col_c2 = 3usize;
        let mut col_p2 = 4usize;
        let mut cols_from_header = false;
        let mut first_data_checked = false;

        while reader.read_line(&mut line)? > 0 {
            if line.starts_with('#') {
                if let Some(rest) = line.trim().strip_prefix("#columns:") {
                    let cols: Vec<&str> = rest.split_whitespace().collect();
                    if let (Some(i1), Some(i2), Some(i3), Some(i4)) = (
                        cols.iter().position(|&c| c == "chr1" || c == "chrom1"),
                        cols.iter().position(|&c| c == "pos1"),
                        cols.iter().position(|&c| c == "chr2" || c == "chrom2"),
                        cols.iter().position(|&c| c == "pos2"),
                    ) {
                        col_c1 = i1;
                        col_p1 = i2;
                        col_c2 = i3;
                        col_p2 = i4;
                        cols_from_header = true;
                    }
                }
                line.clear();
                continue;
            }
            if line.len() < 5 {
                line.clear();
                continue;
            }
            let fields: Vec<&str> = line.trim_end_matches(['\r', '\n']).split('\t').collect();
            if !first_data_checked {
                first_data_checked = true;
                if !cols_from_header
                    && fields.len() >= 4
                    && fields[1].parse::<u64>().is_ok()
                    && fields[3].parse::<u64>().is_ok()
                    && chrom_to_id.contains_key(fields[0])
                {
                    // Headerless 6-column or 4-column pairs (chr1 pos1 chr2 pos2 ...)
                    col_c1 = 0;
                    col_p1 = 1;
                    col_c2 = 2;
                    col_p2 = 3;
                }
            }
            let max_col = col_c1.max(col_p1).max(col_c2).max(col_p2);
            if fields.len() <= max_col {
                line.clear();
                continue;
            }
            let (c1_s, p1_s, c2_s, p2_s) = (
                fields[col_c1],
                fields[col_p1],
                fields[col_c2],
                fields[col_p2],
            );
            total_pairs_read += 1;

            let (Some(&cid1), Some(&cid2)) = (chrom_to_id.get(c1_s), chrom_to_id.get(c2_s)) else {
                line.clear();
                continue;
            };
            if cfg.cis_only && cid1 != cid2 {
                line.clear();
                continue;
            }
            let (Ok(p1_raw), Ok(p2_raw)) = (p1_s.trim().parse::<u64>(), p2_s.trim().parse::<u64>())
            else {
                line.clear();
                continue;
            };
            // 4DN .pairs positions are 1-based; convert to 0-based (clamping 0 -> 0)
            let p1 = p1_raw.saturating_sub(1);
            let p2 = p2_raw.saturating_sub(1);
            if p1 >= chroms[cid1].length || p2 >= chroms[cid2].length {
                line.clear();
                continue;
            }
            if cid1 == cid2
                && let Some(max_d) = cfg.max_dist_bp
                && p1.abs_diff(p2) > max_d
            {
                line.clear();
                continue;
            }

            total_pairs_binned += 1;
            for (acc_i, &res_i) in direct_res_indices.iter().enumerate() {
                let grid = &grids[res_i];
                let b1 = (grid.chrom_offsets[cid1] + (p1 / grid.res) as usize) as u32;
                let b2 = (grid.chrom_offsets[cid2] + (p2 / grid.res) as usize) as u32;
                accumulators[acc_i].push(b1, b2);
            }
            line.clear();
        }
    }

    info!(
        total_pairs_read,
        total_pairs_binned,
        n_chroms = chroms.len(),
        elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
        "Finished streaming .pairs into fine bins"
    );

    // Finalize directly-binned resolutions and coarsen all integer multiples of base_res
    let mut direct_map: HashMap<usize, SparsePixels> = HashMap::new();
    for (res_i, acc) in direct_res_indices.into_iter().zip(accumulators) {
        direct_map.insert(res_i, acc.finish());
    }

    let base_pixels = direct_map.remove(&0).expect("base resolution pixels");
    let mut all_pixels: Vec<SparsePixels> = Vec::with_capacity(resolutions.len());
    all_pixels.push(base_pixels);
    for idx in 1..resolutions.len() {
        if let Some(sp) = direct_map.remove(&idx) {
            all_pixels.push(sp);
        } else {
            let factor = (resolutions[idx] / base_res) as usize;
            let t_c = Instant::now();
            let sp = coarsen_pixels(&all_pixels[0], &grids[0], &grids[idx], factor);
            info!(
                resolution = resolutions[idx],
                factor,
                nnz = sp.nnz(),
                elapsed_secs = format_args!("{:.3}", t_c.elapsed().as_secs_f64()),
                "Coarsened resolution"
            );
            all_pixels.push(sp);
        }
    }

    // Build HDF5 file (.cool or .mcool), optionally balancing each resolution in memory
    let mut fb = FileBuilder::new();
    let mut summaries = Vec::with_capacity(resolutions.len());

    if is_mcool {
        fb.set_attr("format", AttrValue::VarLenString("HDF5::MCOOL".to_string()));
        fb.set_attr("format-version", AttrValue::I64(2));
        fb.set_attr(
            "format-url",
            AttrValue::VarLenString("https://github.com/open2c/cooler".to_string()),
        );
        fb.set_attr(
            "generated-by",
            AttrValue::VarLenString(format!("lynxpoint-{}", env!("CARGO_PKG_VERSION"))),
        );

        let mut res_root = fb.create_group("resolutions");
        for (idx, &res) in resolutions.iter().enumerate() {
            let grid = &grids[idx];
            let pix = &all_pixels[idx];
            let EmbeddedWeights {
                rob_w,
                rob_valid,
                ice_w,
                ice_valid,
            } = compute_optional_weights(
                &chroms,
                grid,
                pix,
                cfg,
                blacklist,
            );

            let mut w_specs: Vec<WeightColumnSpec<'_>> = Vec::new();
            if let Some(ref w) = rob_w {
                w_specs.push(WeightColumnSpec {
                    name: &cfg.robust_weight_name,
                    values: w,
                    mode: BalanceMode::Robust(cfg.robust_cfg),
                });
            }
            if let Some(ref w) = ice_w {
                w_specs.push(WeightColumnSpec {
                    name: &cfg.ice_weight_name,
                    values: w,
                    mode: BalanceMode::Ice(cfg.ice_cfg),
                });
            }

            let mut res_grp = res_root.create_group(&res.to_string());
            populate_cooler_group(&mut res_grp, &chroms, grid, pix, &assembly, &w_specs)?;
            res_root.add_group(res_grp.finish());

            summaries.push(BinnedResSummary {
                resolution: res,
                n_bins: grid.n_bins,
                nnz: pix.nnz(),
                total_count: pix.total_count,
                robust_valid_bins: rob_valid,
                ice_valid_bins: ice_valid,
            });
        }
        fb.add_group(res_root.finish());
    } else {
        let grid = &grids[0];
        let pix = &all_pixels[0];
        let EmbeddedWeights {
            rob_w,
            rob_valid,
            ice_w,
            ice_valid,
        } = compute_optional_weights(&chroms, grid, pix, cfg, blacklist);

        let mut w_specs: Vec<WeightColumnSpec<'_>> = Vec::new();
        if let Some(ref w) = rob_w {
            w_specs.push(WeightColumnSpec {
                name: &cfg.robust_weight_name,
                values: w,
                mode: BalanceMode::Robust(cfg.robust_cfg),
            });
        }
        if let Some(ref w) = ice_w {
            w_specs.push(WeightColumnSpec {
                name: &cfg.ice_weight_name,
                values: w,
                mode: BalanceMode::Ice(cfg.ice_cfg),
            });
        }

        populate_cooler_group(&mut fb, &chroms, grid, pix, &assembly, &w_specs)?;

        summaries.push(BinnedResSummary {
            resolution: resolutions[0],
            n_bins: grid.n_bins,
            nnz: pix.nnz(),
            total_count: pix.total_count,
            robust_valid_bins: rob_valid,
            ice_valid_bins: ice_valid,
        });
    }

    fb.write(output_path)?;

    Ok(BinCoolResult {
        output_path: output_path.to_path_buf(),
        is_mcool,
        n_chroms: chroms.len(),
        total_pairs_read,
        total_pairs_binned,
        resolutions: summaries,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

struct EmbeddedWeights {
    rob_w: Option<Vec<f64>>,
    rob_valid: Option<usize>,
    ice_w: Option<Vec<f64>>,
    ice_valid: Option<usize>,
}

fn compute_optional_weights(
    chroms: &[ChromEntry],
    grid: &ResGrid,
    pix: &SparsePixels,
    cfg: &BinCoolConfig,
    blacklist: Option<&Blacklist>,
) -> EmbeddedWeights {
    let mut rob_w = None;
    let mut rob_valid = None;
    let mut ice_w = None;
    let mut ice_valid = None;

    if matches!(cfg.balance, BinBalanceMode::Robust | BinBalanceMode::Both) {
        let t_b = Instant::now();
        let (w, nv) = compute_weights_from_pixels(
            chroms,
            grid,
            pix,
            BalanceMode::Robust(cfg.robust_cfg),
            cfg.balance_max_dist_bp,
            cfg.raw_scale,
            blacklist,
        );
        info!(
            resolution = grid.res,
            method = "robust",
            valid_bins = nv,
            elapsed_secs = format_args!("{:.3}", t_b.elapsed().as_secs_f64()),
            "Computed embedded balancing weights"
        );
        rob_w = Some(w);
        rob_valid = Some(nv);
    }

    if matches!(cfg.balance, BinBalanceMode::Ice | BinBalanceMode::Both) {
        let t_b = Instant::now();
        let (w, nv) = compute_weights_from_pixels(
            chroms,
            grid,
            pix,
            BalanceMode::Ice(cfg.ice_cfg),
            cfg.balance_max_dist_bp,
            false,
            blacklist,
        );
        info!(
            resolution = grid.res,
            method = "ice",
            valid_bins = nv,
            elapsed_secs = format_args!("{:.3}", t_b.elapsed().as_secs_f64()),
            "Computed embedded balancing weights"
        );
        ice_w = Some(w);
        ice_valid = Some(nv);
    }

    EmbeddedWeights {
        rob_w,
        rob_valid,
        ice_w,
        ice_valid,
    }
}

#[cfg(all(test, feature = "hdf5-pure"))]
mod tests {
    use super::*;
    use crate::io::{CoolerLoadOptions, CoolerReader};
    use std::io::Write;
    use tempfile::tempdir;

    #[test]
    fn bin_pairs_to_mcool_with_embedded_robust_and_ice_roundtrips() {
        let dir = tempdir().expect("tempdir");
        let pairs_path = dir.path().join("test.pairs");
        {
            let mut f = StdFile::create(&pairs_path).unwrap();
            writeln!(f, "## pairs format v1.0").unwrap();
            writeln!(f, "#genome_assembly: hg38").unwrap();
            writeln!(f, "#chromsize: chr1 300000").unwrap();
            writeln!(f, "#chromsize: chr2 100000").unwrap();
            // Emit cis pairs on chr1 across 60 bins at 5 kb + a few trans pairs
            for i in 0..60usize {
                for j in (i + 2)..60usize.min(i + 25) {
                    let p1 = i * 5000 + 250;
                    let p2 = j * 5000 + 750;
                    let mult = if i % 2 == 0 { 3 } else { 1 };
                    for k in 0..mult {
                        writeln!(f, "r_{i}_{j}_{k}\tchr1\t{}\tchr1\t{}\t+\t-", p1 + 1, p2 + 1)
                            .unwrap();
                    }
                }
            }
            writeln!(f, "r_trans\tchr1\t5001\tchr2\t5001\t+\t-").unwrap();
        }

        let mcool_path = dir.path().join("out.mcool");
        let cfg = BinCoolConfig {
            resolutions: vec![5_000, 10_000],
            balance: BinBalanceMode::Both,
            robust_cfg: BalancePreset::Cancer.robust_config(),
            ..BinCoolConfig::default()
        };

        let res = bin_pairs_to_cooler(&[pairs_path], &mcool_path, &cfg, None)
            .expect("bin_pairs_to_cooler");
        assert!(res.is_mcool);
        assert_eq!(res.n_chroms, 2);
        assert_eq!(res.resolutions.len(), 2);
        assert_eq!(res.resolutions[0].resolution, 5_000);
        assert_eq!(res.resolutions[1].resolution, 10_000);
        assert_eq!(
            res.resolutions[0].total_count,
            res.resolutions[1].total_count
        );
        assert!(res.resolutions[0].robust_valid_bins.unwrap() >= 50);
        assert!(res.resolutions[0].ice_valid_bins.unwrap() >= 50);

        // Verify CoolerReader reads both resolutions and both embedded weight columns cleanly
        let uri_5k = format!("{}::resolutions/5000", mcool_path.display());
        let rdr = CoolerReader::open(&uri_5k, None).expect("open 5kb");
        assert_eq!(rdr.resolution(), 5_000);
        assert_eq!(rdr.chroms().len(), 2);
        let cd = rdr
            .load_chrom(
                "chr1",
                &CoolerLoadOptions {
                    weight_name: "robust_weight".to_string(),
                    ..CoolerLoadOptions::default()
                },
            )
            .expect("load chr1 robust_weight");
        assert!(cd.bins.valid.iter().filter(|&&v| v).count() >= 50);
    }
}
