//! Standalone Cooler cis balancing (`lynxpoint balance`):
//! deterministic Huber-IRLS distance-conditioned robust balancing (`--norm robust`)
//! and Cooler-compatible cis Sinkhorn-Knopp ICE (`--norm ice`), with pure-Rust
//! in-place HDF5 weight writing (`hdf5-pure`) and optional 4-column TSV export.

use std::collections::HashSet;
use std::io::Write;
use std::time::Instant;

use tracing::info;

use crate::blacklist::Blacklist;
use crate::expected::{BalanceMode, IceConfig, RobustConfig, balance_matrix};
use crate::io::{ChromInfo, CoolerLoadOptions, CoolerReader, CoolerUri, IoError};
use crate::matrix::ChromMatrix;

/// Rescale multiplicative weights `w_i` in place so the mean balanced cis marginal equals `1.0`
/// (standard Cooler / ICE probability scale, preserving all `w_i / w_j` ratios and O/E identically).
pub(crate) fn rescale_weights_to_unit_marginal(
    matrix: &ChromMatrix,
    weights: &mut [f64],
    ignore_diags: usize,
) {
    let n = matrix.n_bins.min(weights.len());
    let min_d = ignore_diags.max(1);
    let mut s = vec![0.0f64; n];
    for i in 0..n {
        let wi = weights[i];
        if !(wi > 0.0 && wi.is_finite()) {
            continue;
        }
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            if j < n && j - i >= min_d {
                let wj = weights[j];
                if wj > 0.0 && wj.is_finite() {
                    let v = c * wi * wj;
                    s[i] += v;
                    s[j] += v;
                }
            }
        }
    }
    let mut sum_s = 0.0;
    let mut cnt_s = 0usize;
    for i in 0..n {
        if weights[i] > 0.0 && weights[i].is_finite() && s[i] > 0.0 {
            sum_s += s[i];
            cnt_s += 1;
        }
    }
    if cnt_s > 0 {
        let scale = (sum_s / (cnt_s as f64)).sqrt();
        if scale > 0.0 && scale.is_finite() {
            for w in &mut weights[..n] {
                if *w > 0.0 && w.is_finite() {
                    *w /= scale;
                }
            }
        }
    }
}

/// Presets for `lynxpoint balance` (`--norm robust`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BalancePreset {
    /// Diploid Micro-C / Hi-C (`bias_ridge = 0.5`, `max_bias_fold = 4.0`):
    /// strong enhancer-promoter hub protection and 1 kb denoising.
    Diploid,
    /// Cancer / rearranged genomes (`bias_ridge = 0.25`, `max_bias_fold = 16.0`):
    /// handles 10x CNVs and ectopic SV blocks while preserving E-P hubs and 1 kb accuracy.
    Cancer,
    /// Extreme focal amplicons / ecDNA (`bias_ridge = 0.0`, `max_bias_fold = 50.0`):
    /// unregularized wide-fold Huber-IRLS for >=50x focal amplifications.
    Ecdna,
}

impl BalancePreset {
    /// Build the default [`RobustConfig`] for this preset.
    pub fn robust_config(self) -> RobustConfig {
        let mut cfg = RobustConfig::default();
        match self {
            Self::Diploid => {
                cfg.bias_ridge = 0.5;
                cfg.max_bias_fold = 4.0;
            }
            Self::Cancer => {
                cfg.bias_ridge = 0.25;
                cfg.max_bias_fold = 16.0;
            }
            Self::Ecdna => {
                cfg.bias_ridge = 0.0;
                cfg.max_bias_fold = 50.0;
            }
        }
        cfg
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Diploid => "diploid",
            Self::Cancer => "cancer",
            Self::Ecdna => "ecdna",
        }
    }
}

/// Configuration for balancing a Cooler dataset.
#[derive(Debug, Clone)]
pub struct CoolerBalanceConfig {
    /// Balancing algorithm and parameters (`Ice` or `Robust`).
    pub mode: BalanceMode,
    /// Maximum cis interaction distance in base pairs.
    /// - `None`: resolution-adaptive default (`2 Mb` at `<= 2 kb`, `10 Mb` at `>= 5 kb`).
    /// - `Some(0)`: full chromosome (`max_dist_bins = n_bins - 1`, matching `cooler balance --cis-only`).
    /// - `Some(bp)`: explicit cis band in base pairs.
    pub max_dist_bp: Option<u64>,
    /// Target weight dataset name under `bins/` (e.g. `"robust_weight"` or `"weight"`).
    pub weight_name: String,
    /// Overwrite an existing `bins/<weight_name>` dataset if present.
    pub force: bool,
    /// Keep geometric-mean-1 raw-count scale (`w_i = 1 / b_i`) for `--norm robust` instead of
    /// rescaling to Cooler's standard mean-balanced-marginal = `1.0` probability scale.
    pub raw_scale: bool,
    /// Optional chromosome subset to balance; `None` balances all chromosomes.
    pub chroms: Option<Vec<String>>,
}

impl Default for CoolerBalanceConfig {
    fn default() -> Self {
        Self {
            mode: BalanceMode::Robust(BalancePreset::Diploid.robust_config()),
            max_dist_bp: None,
            weight_name: "robust_weight".to_string(),
            force: false,
            raw_scale: false,
            chroms: None,
        }
    }
}

/// Output of a Cooler balancing run.
#[derive(Debug, Clone)]
pub struct BalanceResult {
    pub uri: CoolerUri,
    pub resolution: u64,
    pub chroms: Vec<ChromInfo>,
    /// Genome-wide Cooler multiplicative weights (`w_i = 1 / b_i`); masked/unselected bins are `f64::NAN`.
    pub weights: Vec<f64>,
    pub n_chroms_balanced: usize,
    pub n_bins_total: usize,
    pub n_bins_valid: usize,
    pub n_bins_masked: usize,
    pub elapsed_secs: f64,
}

/// Default cis interaction band (bp) for balancing a given resolution.
#[inline]
pub fn default_balance_max_dist_bp(resolution: u64) -> u64 {
    if resolution <= 2_000 {
        2_000_000
    } else {
        10_000_000
    }
}

/// Check whether `bins/<weight_name>` already exists in a Cooler file.
#[cfg(feature = "hdf5-pure")]
pub fn cooler_has_weight_column(uri: &CoolerUri, weight_name: &str) -> Result<bool, IoError> {
    let file = hdf5_pure::File::open_streaming(&uri.path)?;
    let grp = if uri.group.is_empty() {
        file.root()
    } else {
        file.group(&uri.group)?
    };
    let ds_path = format!("bins/{weight_name}");
    Ok(grp.dataset(&ds_path).is_ok())
}

/// Compute Cooler multiplicative balancing weights for a `.cool` / `.mcool` URI.
///
/// Streams one chromosome at a time, masks any `--blacklist` intervals *before* fitting,
/// and emits `f64::NAN` for filtered, blacklisted, zero-coverage, or unselected bins
/// (matching Cooler / `cooltools` conventions).
pub fn balance_cooler(
    uri_str: &str,
    resolution: Option<u64>,
    cfg: &CoolerBalanceConfig,
    blacklist: Option<&Blacklist>,
) -> Result<BalanceResult, IoError> {
    let t0 = Instant::now();
    let reader = CoolerReader::open(uri_str, resolution)?;
    let uri = reader.uri().clone();
    let res = reader.resolution();
    let chroms = reader.chroms().to_vec();

    let total_bins = chroms.iter().map(|c| c.bin_end).max().unwrap_or(0);
    let mut weights = vec![f64::NAN; total_bins];

    let chrom_filter: Option<HashSet<&str>> = cfg
        .chroms
        .as_ref()
        .map(|list| list.iter().map(String::as_str).collect());

    if let Some(ref filter) = chrom_filter {
        for req in filter {
            if !chroms.iter().any(|c| c.name == *req) {
                return Err(IoError::ChromNotFound((*req).to_string()));
            }
        }
    }

    let max_dist_bp_opt = cfg
        .max_dist_bp
        .or_else(|| Some(default_balance_max_dist_bp(res)));

    let mut n_chroms_balanced = 0usize;
    for ch in &chroms {
        if let Some(ref filter) = chrom_filter
            && !filter.contains(ch.name.as_str())
        {
            continue;
        }
        let n_bins = ch.n_bins();
        if n_bins == 0 {
            continue;
        }
        let max_dist_bins = match max_dist_bp_opt {
            Some(0) | None => n_bins.saturating_sub(1),
            Some(bp) => ((bp / res) as usize).min(n_bins.saturating_sub(1)),
        };

        let load_opts = CoolerLoadOptions {
            weight_name: cfg.weight_name.clone(),
            max_dist_bins,
            default_ignore_diags: match cfg.mode {
                BalanceMode::Ice(c) => c.ignore_diags,
                BalanceMode::Robust(c) => c.ignore_diags,
            },
            balance_if_missing: false,
        };

        let t_ch = Instant::now();
        let (matrix, _existing_ignore_diags) = reader.load_chrom_raw(&ch.name, &load_opts)?;
        let bl_mask = blacklist
            .map(|bl| bl.mask_for_chrom(&matrix.chrom, matrix.n_bins, res, matrix.chrom_len_bp));
        let mut meta = balance_matrix(&matrix, cfg.mode, bl_mask.as_deref());
        // Rescale robust weights to Cooler's standard mean-balanced-marginal = 1.0 probability scale
        // (preserving all w_i / w_j ratios and O/E identically, matching `cooler balance` / ICE).
        if matches!(cfg.mode, BalanceMode::Robust(_)) && !cfg.raw_scale {
            rescale_weights_to_unit_marginal(&matrix, &mut meta.weights, meta.ignore_diags);
        }

        let mut valid_ch = 0usize;
        for (local_i, &w) in meta.weights.iter().enumerate() {
            let global_i = ch.bin_start + local_i;
            if global_i < weights.len() && w > 0.0 && w.is_finite() {
                weights[global_i] = w;
                valid_ch += 1;
            }
        }

        n_chroms_balanced += 1;
        info!(
            chrom = %ch.name,
            resolution = res,
            n_bins = n_bins,
            nnz = matrix.nnz(),
            valid_bins = valid_ch,
            elapsed_secs = format_args!("{:.3}", t_ch.elapsed().as_secs_f64()),
            "Balanced chromosome"
        );
    }

    let n_bins_valid = weights.iter().filter(|w| w.is_finite()).count();
    let n_bins_masked = total_bins.saturating_sub(n_bins_valid);

    Ok(BalanceResult {
        uri,
        resolution: res,
        chroms,
        weights,
        n_chroms_balanced,
        n_bins_total: total_bins,
        n_bins_valid,
        n_bins_masked,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Write multiplicative Cooler weights (`bins/<weight_name>`) in-place into an existing
/// `.cool` or `.mcool` HDF5 file using pure-Rust `hdf5-pure` (`#![forbid(unsafe_code)]`,
/// zero C `libhdf5` dependency).
///
/// Stores a chunked, shuffle + deflate-6 compressed `float64` 1D dataset with standard
/// Cooler attributes (`cis_only`, `divisive_weights`, `ignore_diags`, `mad_max`, `min_nnz`,
/// `min_count`, plus `lynxpoint_*` provenance attributes).
#[cfg(feature = "hdf5-pure")]
pub fn write_cooler_weights(
    uri: &CoolerUri,
    weights: &[f64],
    cfg: &CoolerBalanceConfig,
) -> Result<(), IoError> {
    use hdf5_pure::{AttrValue, DeflateLevel, File};

    let weight_name = cfg.weight_name.trim();
    if weight_name.is_empty() || weight_name.contains('/') {
        return Err(IoError::Malformed(format!(
            "Invalid Cooler weight column name '{weight_name}'"
        )));
    }

    let file = File::open_rw(&uri.path)?;
    let bins_path = if uri.group.is_empty() {
        "bins".to_string()
    } else {
        format!("{}/bins", uri.group)
    };
    let bins_group = file.group(&bins_path)?;

    if bins_group.dataset(weight_name).is_ok() {
        if !cfg.force {
            return Err(IoError::Malformed(format!(
                "Weight column '{bins_path}/{weight_name}' already exists in '{}' (pass --force to overwrite)",
                uri.path.display()
            )));
        }
        bins_group.delete(weight_name)?;
    }

    let chunk_len = (weights.len() as u64).clamp(1, 65_536);
    bins_group.create_dataset(weight_name, |b| {
        b.with_f64_data(weights)
            .with_chunks(&[chunk_len])
            .with_shuffle()
            .with_deflate(DeflateLevel::Six);
        // Standard Cooler weight attributes
        b.set_attr("cis_only", AttrValue::U8(1));
        b.set_attr("divisive_weights", AttrValue::U8(0));
        match cfg.mode {
            BalanceMode::Robust(rc) => {
                b.set_attr("ignore_diags", AttrValue::I64(rc.ignore_diags as i64));
                b.set_attr("mad_max", AttrValue::F64(rc.mad_max));
                b.set_attr("min_nnz", AttrValue::I64(rc.min_nnz as i64));
                b.set_attr("min_count", AttrValue::F64(rc.min_count));
                b.set_attr(
                    "lynxpoint_method",
                    AttrValue::VarLenString("robust".to_string()),
                );
                b.set_attr("huber_delta", AttrValue::F64(rc.huber_delta));
                b.set_attr("max_bias_fold", AttrValue::F64(rc.max_bias_fold));
                b.set_attr("bias_ridge", AttrValue::F64(rc.bias_ridge));
            }
            BalanceMode::Ice(IceConfig {
                ignore_diags,
                min_nnz,
                min_count,
                mad_max,
                ..
            }) => {
                b.set_attr("ignore_diags", AttrValue::I64(ignore_diags as i64));
                b.set_attr("mad_max", AttrValue::F64(mad_max));
                b.set_attr("min_nnz", AttrValue::I64(min_nnz as i64));
                b.set_attr("min_count", AttrValue::F64(min_count));
                b.set_attr(
                    "lynxpoint_method",
                    AttrValue::VarLenString("ice".to_string()),
                );
            }
        }
    })?;

    file.commit()?;
    Ok(())
}

/// Write genome-wide balancing weights as a 4-column Cooler-ready TSV (`chrom\tstart\tend\tweight`).
pub fn write_weights_tsv<W: Write>(
    writer: &mut W,
    result: &BalanceResult,
    weight_name: &str,
) -> std::io::Result<()> {
    writeln!(writer, "chrom\tstart\tend\t{weight_name}")?;
    let res = result.resolution;
    for ch in &result.chroms {
        for local_i in 0..ch.n_bins() {
            let global_i = ch.bin_start + local_i;
            let start = (local_i as u64) * res;
            let end = (start + res).min(ch.length);
            let w = result.weights.get(global_i).copied().unwrap_or(f64::NAN);
            if w.is_finite() {
                writeln!(writer, "{}\t{}\t{}\t{:.10e}", ch.name, start, end, w)?;
            } else {
                writeln!(writer, "{}\t{}\t{}\tnan", ch.name, start, end)?;
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "hdf5-pure"))]
mod tests {
    use super::*;
    use hdf5_pure::{AttrValue, FileBuilder};
    use tempfile::NamedTempFile;

    /// Build a minimal valid Cooler v3 `.cool` file in pure Rust for round-trip testing.
    fn make_synthetic_cool(n_bins: usize, resolution: u64) -> NamedTempFile {
        let tmp = NamedTempFile::new().expect("tempfile");
        let chrom_len = (n_bins as u64) * resolution;

        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        let mut cnt = Vec::new();
        let mut bin1_off = vec![0i64; n_bins + 1];

        for (i, off) in bin1_off.iter_mut().enumerate().take(n_bins) {
            *off = b1.len() as i64;
            for j in (i + 2)..n_bins.min(i + 40) {
                let d = (j - i) as f64;
                let bi = if i % 2 == 0 { 1.5 } else { 0.7 };
                let bj = if j % 2 == 0 { 1.5 } else { 0.7 };
                let c = ((120.0 / d) * bi * bj).round().max(1.0) as i32;
                b1.push(i as i64);
                b2.push(j as i64);
                cnt.push(c);
            }
        }
        bin1_off[n_bins] = b1.len() as i64;

        let starts: Vec<i64> = (0..n_bins)
            .map(|i| (i as i64) * (resolution as i64))
            .collect();
        let ends: Vec<i64> = (0..n_bins)
            .map(|i| (((i + 1) as u64) * resolution).min(chrom_len) as i64)
            .collect();
        let chrom_ids = vec![0i32; n_bins];
        let chrom_offsets = vec![0i64, n_bins as i64];

        let mut fb = FileBuilder::new();
        fb.set_attr("bin-size", AttrValue::I64(resolution as i64));
        fb.set_attr("format", AttrValue::String("HDF5::Cooler".to_string()));
        fb.set_attr("format-version", AttrValue::I64(3));

        let mut chroms_grp = fb.create_group("chroms");
        chroms_grp
            .create_dataset("name")
            .with_strings(&["chr1"])
            .expect("chroms/name");
        chroms_grp
            .create_dataset("length")
            .with_i64_data(&[chrom_len as i64]);
        fb.add_group(chroms_grp.finish());

        let mut bins_grp = fb.create_group("bins");
        bins_grp.create_dataset("chrom").with_i32_data(&chrom_ids);
        bins_grp.create_dataset("start").with_i64_data(&starts);
        bins_grp.create_dataset("end").with_i64_data(&ends);
        fb.add_group(bins_grp.finish());

        let mut pixels_grp = fb.create_group("pixels");
        pixels_grp.create_dataset("bin1_id").with_i64_data(&b1);
        pixels_grp.create_dataset("bin2_id").with_i64_data(&b2);
        pixels_grp.create_dataset("count").with_i32_data(&cnt);
        fb.add_group(pixels_grp.finish());

        let mut idx_grp = fb.create_group("indexes");
        idx_grp
            .create_dataset("chrom_offset")
            .with_i64_data(&chrom_offsets);
        idx_grp
            .create_dataset("bin1_offset")
            .with_i64_data(&bin1_off);
        fb.add_group(idx_grp.finish());

        fb.write(tmp.path()).expect("write synthetic .cool");
        tmp
    }

    #[test]
    fn roundtrip_balance_and_inplace_hdf5_write() {
        let tmp = make_synthetic_cool(60, 5_000);
        let uri_str = tmp.path().to_str().unwrap();

        let cfg = CoolerBalanceConfig {
            mode: BalanceMode::Robust(BalancePreset::Cancer.robust_config()),
            max_dist_bp: Some(200_000),
            weight_name: "robust_weight".to_string(),
            force: false,
            raw_scale: false,
            chroms: None,
        };

        let res = balance_cooler(uri_str, None, &cfg, None).expect("balance_cooler");
        assert_eq!(res.n_bins_total, 60);
        assert!(res.n_bins_valid >= 50);

        // Write in place with pure-Rust hdf5-pure
        write_cooler_weights(&res.uri, &res.weights, &cfg).expect("write_cooler_weights");

        // Second write without --force must fail cleanly
        let err = write_cooler_weights(&res.uri, &res.weights, &cfg);
        assert!(err.is_err());

        // Overwrite with --force must succeed
        let mut cfg_force = cfg.clone();
        cfg_force.force = true;
        write_cooler_weights(&res.uri, &res.weights, &cfg_force).expect("overwrite with force");

        // Verify written weights can be read back identically and recover true 1.5 vs 0.7 bias ratio
        let f = hdf5_pure::File::open(tmp.path()).expect("reopen");
        let ds = f.dataset("bins/robust_weight").expect("dataset");
        let stored = ds.read_f64().expect("read_f64");
        assert_eq!(stored.len(), 60);
        let attrs = ds.attrs().expect("attrs");
        assert_eq!(attrs["ignore_diags"], AttrValue::I64(2));
        assert_eq!(
            attrs["lynxpoint_method"],
            AttrValue::VarLenString("robust".to_string())
        );

        // Even bins have higher true bias (1.5) -> lower Cooler weight w = 1/b than odd bins (0.7)
        let even_w = stored[20];
        let odd_w = stored[21];
        assert!(even_w.is_finite() && odd_w.is_finite());
        assert!(
            odd_w > even_w * 1.5,
            "expected odd_w ({odd_w}) > 1.5 * even_w ({even_w})"
        );
    }
}
