//! Base-pair Micro-C / intact Hi-C loop anchor super-resolution, protocol-adaptive
//! strand-resolved CTCF / nucleosome-dipole footprinting, super-resolved functional
//! extrusion polarity, and 4-strand / sub-bin dispersion artifact QC directly from
//! `.pairs` / `.pairs.gz`.
//!
//! Given any chromatin loop BEDPE (`cooltools`, `Mustache`, `Peakachu`, `HiCCUPS`, or 4DN/ENCODE catalogs)
//! and a 4DN `.pairs` / `.pairs.gz` (or BGZF) contact file, streams the pairs file once in
//! `O(n_anchors)` RAM (zero whole-chromosome dense arrays, zero per-line heap allocations) to:
//! 1. **Super-resolve `1–10 kb` loop anchors to base-pair summits** via a hybrid
//!    `1D distal (|pos2 - pos1| >= 10 kb) × per-loop 2D read KDE` (`σ = 150 bp`) estimator,
//!    with automatic 10-lobe phase-locked CTCF nucleosome-array fine-centering across the full
//!    anchor in mononucleosome Micro-C libraries (`z_10lobe >= 3.0`).
//! 2. **Classify structural vs. non-structural loops without ChIP-seq** via protocol-adaptive
//!    auto-detected scoring: light-MNase `intact` Hi-C uses dipole-gated shape + inner `±40 bp`
//!    divergent cut walls (`z_in`), while mononucleosome `microc` uses a zero-shape 10-lobe
//!    anti-linker matched filter (`0.5 * z_10lobe + 0.5 * min(z_sub, z_n1)`) combining the
//!    central `80 bp` sub-nucleosomal CTCF particle (`z_sub`) with phased `±1` and `±2`
//!    nucleosomes, emitting `STRUCTURAL`, `HYBRID`, `NON_STRUCTURAL`, `LOW_COV` (`r250 < 30`),
//!    `RESTRICTION_NA`, `NON_MNASE_NA`, or `TRANS_SKIPPED`.
//! 3. **Measure super-resolved functional extrusion polarity** (`dist_dir_frac`, `dist_dir_z`,
//!    and `|dist_dir_z| >= 2.0`-gated `inferred_strand`) from distal (`>= min_dist_1d_bp`)
//!    right- vs. left-partner contact asymmetry within `±150 bp` of each refined summit.
//! 4. **Quantify per-loop 4-strand orientation uniformity (`++`, `+-`, `-+`, `--`) and sub-bin
//!    spatial dispersion (`min_iqr_bp`, `pileup_50bp_frac`)** to flag repeat/centromere/SV
//!    mismapping artifacts without requiring an external blacklist (with `--restriction`
//!    guardrails disabling cut-site pileup flags for restriction-enzyme Hi-C/HiChIP/PCHi-C).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::Path;

use flate2::bufread::MultiGzDecoder;
use flate2::read::GzDecoder;
use rayon::prelude::*;
use thiserror::Error;
use tracing::{info, warn};

use crate::math::erfc_pos;

/// Number of compressed BGZF blocks read per parallel inflate+parse batch (`128 * <=64 KiB`).
const BGZF_BATCH_BLOCKS: usize = 128;
/// Maximum valid compressed BGZF block size per the SAM/BGZF specification (`64 KiB`).
const BGZF_MAX_BLOCK_SIZE: usize = 65_536;
/// Safety cap on a single line spanning multiple BGZF blocks (`16 MiB`).
const MAX_SPLIT_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Resolution of internal 1D & per-loop histograms in base pairs (`10 bp`).
const HIST_STEP_BP: u64 = 10;
/// Flanking padding added around each anchor for `±[600..1500 bp]` background calibration
/// and `±400 bp` 10-lobe nucleosome-array kernels.
const REGION_PAD_BP: u64 = 1_600;
/// Coarse lookup table stride (`1024 bp`, bit-shift `10`).
const COARSE_SHIFT: u32 = 10;
const COARSE_STRIDE: u64 = 1u64 << COARSE_SHIFT;
/// Minimum distal reads in `±250 bp` around refined center below which `loop_class = LOW_COV`.
pub const DEFAULT_MIN_R250_READS: f64 = 30.0;
/// Default depth- and protocol-stable per-anchor `ctcf_score` cutoff for `STRUCTURAL`/`HYBRID`/`NON_STRUCTURAL`.
pub const DEFAULT_CTCF_SCORE_THRESHOLD: f64 = 1.55;
/// Default `|dist_dir_z|` confidence threshold for gating `inferred_strand` (`+`/`-` vs `.`).
pub const DEFAULT_DIR_Z_THRESHOLD: f64 = 2.0;
/// Depth-normalized strand-dipole gate midpoint (`z_norm = z_in / sqrt(lib_fl_med + 1)`)
/// suppressing unstranded/weak-dipole CRE mimics (`TEAD4`/`SP1`/`H3K4me3`/`H3K27ac`) in `Intact` mode.
const CTCF_DIPOLE_GATE_CENTER: f64 = 1.85;
/// Smoothness scale of the strand-dipole sigmoid gate on `z_norm` in `Intact` mode.
const CTCF_DIPOLE_GATE_SCALE: f64 = 0.30;
/// Footprint FWHM narrowness gate midpoint (bp) separating sharp `±40 bp` CTCF barriers (`~200 bp`)
/// from broad open-chromatin enhancers/promoters (`~270–400 bp`) in `Intact` mode.
const CTCF_FWHM_GATE_CENTER_BP: f64 = 250.0;
/// Smoothness scale (bp) of the FWHM narrowness gate in `Intact` mode.
const CTCF_FWHM_GATE_SCALE_BP: f64 = 60.0;
/// Minimum depth-normalized `p90(z_in) / sqrt(lib_fl_med + 1)` required to select `Intact` MNase
/// mode under `--protocol auto` (separates DNase I tissues `1.1–1.6`, 4-cutter MboI `~1.85`,
/// and acute CTCF-AID `~1.78` from WT MNase intact Hi-C `3.8–4.3`).
const AUTO_PROTOCOL_INTACT_MIN_ZNORM: f64 = 2.0;
/// Minimum 10-lobe matched-filter z-score required to fine-center `summit_bp` in `MicroC` mode.
const MICROC_DIPOLE_CENTER_Z: f64 = 3.0;
/// Scalar calibration aligning zero-shape `MicroC` 10-lobe anti-linker scores to `DEFAULT_CTCF_SCORE_THRESHOLD = 1.55`.
const MICROC_10LOBE_SCALE: f64 = 0.95;
/// Mild log-width damping (`1 / (1 + 0.08 * ln(max(1, width_kb)))`) correcting full-anchor
/// extreme-value shift between `1 kb` (100 bins) and `5 kb` (500 bins) anchors in `MicroC` mode.
const MICROC_WIDTH_LOG_DAMP: f64 = 0.08;
/// Minimum high-coverage (`r250 >= min_r250_reads`) unique anchors required for `Auto` protocol selection.
const AUTO_PROTOCOL_MIN_ANCHORS: usize = 20;
/// Margin required (`p90(z_10lobe) > 1.05 * p90(z_in)` alongside `p90(z_10anti) > 0.60 * p90(z_in)`
/// and `p90(z_10lobe) / sqrt(lib_fl_med + 1) > 2.5`) to select `MicroC` over `Intact`.
const AUTO_PROTOCOL_MICROC_RATIO: f64 = 1.05;
/// Minimum depth-normalized `p90(z_10lobe) / sqrt(lib_fl_med + 1)` required to select `MicroC`
/// over `Intact` (prevents CTCF-depleted intact Hi-C libraries where `z_in` collapses from flipping into `MicroC`).
const AUTO_PROTOCOL_MICROC_MIN_ZNORM: f64 = 2.5;
/// Hard safety cap on a single input anchor width (bp) to prevent OOM on malformed BEDPEs.
pub const MAX_INPUT_ANCHOR_WIDTH_BP: u64 = 50_000;
/// Hard safety cap on `--loop-pad` (bp).
pub const MAX_LOOP_PAD_BP: u64 = 20_000;
/// Hard safety cap on BEDPE coordinate magnitude (4 Gb) to bound coarse lookup tables.
pub const MAX_COORD_BP: u64 = 4_000_000_000;

/// Protocol regime selection for CTCF footprinting and summit fine-centering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefineProtocol {
    /// Auto-detect `Intact`, `MicroC`, or `NonMnase` from the 90th percentile of 10-lobe
    /// `z_10`/`z_10anti` vs. `z_in` across high-coverage (`r250 >= 30`) unique anchors
    /// (falling back to `Dual` if `< 20`).
    #[default]
    Auto,
    /// Light-MNase / ENCODE intact Hi-C regime (inner `±40 bp` divergent cut walls `z_in`).
    Intact,
    /// Mononucleosome Micro-C regime (10-lobe nucleosome + central 80 bp sub-nucleosomal dipole `z_10` + dipole summit centering).
    MicroC,
}

/// Resolved protocol regime actually used during refinement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedProtocol {
    Intact,
    MicroC,
    /// Fallback when `< 20` high-coverage anchors are present in `Auto` mode.
    Dual,
    /// Non-MNase (`DNase I` / restriction-enzyme) or acutely CTCF-depleted library detected in `Auto`
    /// mode (`z_in_norm < 2.0` and Micro-C criteria unmet): disables CTCF classification (`NON_MNASE_NA`)
    /// while preserving hybrid `summit_bp`, Axis 2 extrusion polarity, and Axis 3 four-strand QC.
    NonMnase,
}

impl ResolvedProtocol {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Intact => "intact",
            Self::MicroC => "microc",
            Self::Dual => "dual",
            Self::NonMnase => "non_mnase",
        }
    }
}

/// Genomic coordinate convention recorded in `.pairs` (`pos1`/`pos2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PairPosConvention {
    /// Standard 4DN / `pairtools` / Juicer 5' read-end coordinates (`strand_sign = +1.0`).
    #[default]
    FivePrime,
    /// 3' ligation-junction coordinates (e.g., `drongo --se-pair-pos junction`), which invert
    /// cut-wall strand polarity (`strand_sign = -1.0` so `div_z` / `nuc_dipole_z` remain positive).
    Junction,
}

impl PairPosConvention {
    #[inline]
    fn strand_sign(self) -> f64 {
        match self {
            Self::FivePrime => 1.0,
            Self::Junction => -1.0,
        }
    }
}

#[derive(Debug, Error)]
pub enum RefineError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid BEDPE input: {0}")]
    InvalidBedpe(String),
    #[error("Invalid pairs file: {0}")]
    InvalidPairs(String),
}

/// Configuration for `lynxpoint refine`.
#[derive(Debug, Clone)]
pub struct RefineConfig {
    /// Minimum cis separation (bp) for reads included in the 1D distal anchor track (default: `10_000`).
    pub min_dist_1d_bp: u64,
    /// Optional explicit padding (bp) added around each anchor when collecting per-loop 2D pairs.
    /// If `None`, automatically uses `0` for anchors `>= 4 kb` and `1_000` for anchors `< 4 kb`.
    pub loop_pad_bp: Option<u64>,
    /// Gaussian smoothing width `σ` (bp) for primary summit estimation (default: `150.0`).
    pub smooth_sigma_bp: f64,
    /// Narrow Gaussian smoothing width `σ` (bp) for sharpness & FWHM estimation (default: `60.0`).
    pub narrow_sigma_bp: f64,
    /// Protocol regime (`Auto`, `Intact`, or `MicroC`; default: `Auto`).
    pub protocol: RefineProtocol,
    /// Coordinate convention for `.pairs` (`FivePrime` or `Junction`; default: `FivePrime`).
    pub pair_pos: PairPosConvention,
    /// Restriction-enzyme Hi-C/HiChIP/PCHi-C guardrail mode: preserves 4-strand QC and
    /// functional extrusion polarity (`dist_dir_frac`/`dist_dir_z`) while disabling
    /// cut-site `PILEUP_ARTIFACT` flags and setting `loop_class = "RESTRICTION_NA"`.
    pub restriction: bool,
    /// Depth- and protocol-stable per-anchor `ctcf_score` threshold for structural classification (default: `1.55`).
    pub ctcf_score_threshold: f64,
    /// `|dist_dir_z|` confidence threshold for gating `inferred_strand` (`+`/`-` vs `.`; default: `2.0`).
    pub dir_z_threshold: f64,
    /// Minimum distal reads in `±250 bp` required to classify an anchor instead of `LOW_COV` (default: `30.0`).
    pub min_r250_reads: f64,
    /// If `true`, replace output `start1/end1` and `start2/end2` with `[summit - half_w, summit + half_w]`.
    pub replace_coords: bool,
    /// Half-width (bp) emitted when `replace_coords` is `true` (default: `100` -> 200 bp anchors).
    pub footprint_half_width_bp: u64,
    /// Minimum per-loop read count required to evaluate 4-strand/dispersion QC flags (default: `5`).
    pub min_qc_pairs: u32,
    /// 4-strand χ² p-value cutoff below which `STRAND_SKEW` is flagged (default: `1e-3`).
    pub strand_p_cutoff: f64,
    /// Minimum same-strand deviation `|frac(++,--) - 0.5|` also required for `STRAND_SKEW` (default: `0.15`).
    pub same_strand_dev_cutoff: f64,
    /// 50 bp micro-pileup fraction threshold above which `PILEUP_ARTIFACT` is flagged (default: `0.35`).
    pub pileup_50bp_cutoff: f64,
    /// Minimum spatial IQR (bp) below which tight pileups are flagged when `pileup_50bp_frac` is elevated (default: `200.0`).
    pub min_iqr_cutoff_bp: f64,
}

impl Default for RefineConfig {
    fn default() -> Self {
        Self {
            min_dist_1d_bp: 10_000,
            loop_pad_bp: None,
            smooth_sigma_bp: 150.0,
            narrow_sigma_bp: 60.0,
            protocol: RefineProtocol::Auto,
            pair_pos: PairPosConvention::FivePrime,
            restriction: false,
            ctcf_score_threshold: DEFAULT_CTCF_SCORE_THRESHOLD,
            dir_z_threshold: DEFAULT_DIR_Z_THRESHOLD,
            min_r250_reads: DEFAULT_MIN_R250_READS,
            replace_coords: false,
            footprint_half_width_bp: 100,
            min_qc_pairs: 5,
            strand_p_cutoff: 1e-3,
            same_strand_dev_cutoff: 0.15,
            pileup_50bp_cutoff: 0.35,
            min_iqr_cutoff_bp: 200.0,
        }
    }
}

/// Parsed input BEDPE loop record preserving all original columns verbatim.
#[derive(Debug, Clone)]
pub struct InputLoop {
    pub chrom1: String,
    pub start1: u64,
    pub end1: u64,
    pub chrom2: String,
    pub start2: u64,
    pub end2: u64,
    /// Remaining columns after column 6 (tab-joined); `Some("")` preserves an empty 7th column.
    pub extra_cols: Option<String>,
}

/// Anchor-level super-resolution, protocol-adaptive MNase footprint, and functional extrusion polarity summary.
#[derive(Debug, Clone, Copy)]
pub struct AnchorFootprint {
    pub summit_bp: u64,
    pub sharp: f64,
    pub peak_ratio: f64,
    pub div_z: f64,
    pub fwhm_bp: u64,
    /// 10-lobe Micro-C nucleosome + central 80 bp sub-nucleosomal strand-dipole z-score (`z_10`).
    pub nuc_dipole_z: f64,
    /// Depth- and protocol-stable composite CTCF structural footprint score.
    pub ctcf_score: f64,
    /// Distal (`>= min_dist_1d_bp`) read count in `±250 bp` around refined center (used for `LOW_COV` gating).
    pub r250_dist: f64,
    /// Super-resolved functional extrusion polarity: fraction of distal (`>= min_dist_1d_bp`) partners
    /// lying to the right within `±150 bp` of `summit_bp` (`(r + 0.5) / (r + l + 1)`).
    pub dist_dir_frac: f64,
    /// Signed binomial z-score `(r - l) / sqrt(r + l + 1)` of distal partner directionality in `±150 bp`.
    pub dist_dir_z: f64,
    /// Confidence-gated functional extrusion polarity (`+`, `-`, or `.` when `|dist_dir_z| < dir_z_threshold`).
    pub inferred_strand: &'static str,
}

impl Default for AnchorFootprint {
    fn default() -> Self {
        Self {
            summit_bp: 0,
            sharp: 0.0,
            peak_ratio: 0.0,
            div_z: 0.0,
            fwhm_bp: 0,
            nuc_dipole_z: 0.0,
            ctcf_score: 0.0,
            r250_dist: 0.0,
            dist_dir_frac: 0.5,
            dist_dir_z: 0.0,
            inferred_strand: ".",
        }
    }
}

impl AnchorFootprint {
    /// Fallback footprint for zero-coverage, out-of-bounds, or `TRANS_SKIPPED` anchors.
    /// Reports full anchor width for `fwhm_bp` so downstream sharp-footprint filters
    /// (`fwhm_bp <= 300`) never mistake unmeasured anchors for sharp CTCF peaks.
    #[inline]
    pub fn fallback(anc_start: u64, anc_end: u64) -> Self {
        let width = anc_end.saturating_sub(anc_start);
        Self {
            summit_bp: anc_start.saturating_add(width / 2),
            sharp: 0.0,
            peak_ratio: 0.0,
            div_z: 0.0,
            fwhm_bp: width,
            nuc_dipole_z: 0.0,
            ctcf_score: 0.0,
            r250_dist: 0.0,
            dist_dir_frac: 0.5,
            dist_dir_z: 0.0,
            inferred_strand: ".",
        }
    }
}

/// Loop-level 4-strand orientation, sub-bin spatial dispersion QC, and structural classification.
#[derive(Debug, Clone, Copy)]
pub struct LoopRefinement {
    pub anchor1: AnchorFootprint,
    pub anchor2: AnchorFootprint,
    pub n_pairs: u32,
    pub n_stranded_pairs: u32,
    pub strand_counts: [u32; 4],
    pub strand_chi2_p: f64,
    pub same_strand_frac: f64,
    pub min_iqr_bp: f64,
    pub pileup_50bp_frac: f64,
    pub qc_flag: &'static str,
    pub loop_class: &'static str,
}

/// Output container from [`refine_loops_from_pairs`].
#[derive(Debug, Clone)]
pub struct RefineOutput {
    pub header_cols: Vec<String>,
    pub loops: Vec<(InputLoop, LoopRefinement)>,
    pub total_pairs_read: u64,
    pub cis_endpoints_matched_1d: u64,
    pub cis_pairs_matched_2d: u64,
    pub resolved_protocol: ResolvedProtocol,
    pub lib_flank_med_bin: f64,
}

/// Exact upper tail survival function `P(X >= x)` for `X ~ Chi2(df = 3)`.
///
/// Closed form via integration by parts:
/// `S_3(x) = erfc(sqrt(x / 2)) + sqrt(2 * x / pi) * exp(-x / 2)`.
#[inline]
pub fn chi2_df3_sf(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return 1.0;
    }
    if x > 1_500.0 {
        return 0.0;
    }
    let root = (0.5 * x).sqrt();
    let tail = erfc_pos(root) + (2.0 * x / std::f64::consts::PI).sqrt() * (-0.5 * x).exp();
    tail.clamp(0.0, 1.0)
}

/// Parse any BEDPE / TSV file whose first 6 columns are `chrom1 start1 end1 chrom2 start2 end2`.
pub fn read_loops_bedpe(path: &Path) -> Result<(Vec<String>, Vec<InputLoop>), RefineError> {
    let f = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, f);
    let mut header_cols: Vec<String> = Vec::new();
    let mut expected_cols: Option<usize> = None;
    let mut loops = Vec::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            let clean = trimmed.trim_start_matches('#');
            let parts: Vec<&str> = clean.split('\t').collect();
            if parts.len() >= 6 && header_cols.is_empty() {
                header_cols = parts.into_iter().map(String::from).collect();
            }
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() < 6 {
            return Err(RefineError::InvalidBedpe(format!(
                "line {} has {} columns (expected >= 6)",
                line_no + 1,
                parts.len()
            )));
        }
        let Ok(s1) = parts[1].parse::<u64>() else {
            if loops.is_empty() && header_cols.is_empty() {
                header_cols = parts.into_iter().map(String::from).collect();
                continue;
            }
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: invalid start1 '{}'",
                line_no + 1,
                parts[1]
            )));
        };
        let e1 = parts[2].parse::<u64>().map_err(|_| {
            RefineError::InvalidBedpe(format!("line {}: invalid end1 '{}'", line_no + 1, parts[2]))
        })?;
        let s2 = parts[4].parse::<u64>().map_err(|_| {
            RefineError::InvalidBedpe(format!(
                "line {}: invalid start2 '{}'",
                line_no + 1,
                parts[4]
            ))
        })?;
        let e2 = parts[5].parse::<u64>().map_err(|_| {
            RefineError::InvalidBedpe(format!("line {}: invalid end2 '{}'", line_no + 1, parts[5]))
        })?;
        if e1 <= s1 || e2 <= s2 {
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: zero or negative anchor width ({s1}..{e1}, {s2}..{e2})",
                line_no + 1
            )));
        }
        if e1 > MAX_COORD_BP || e2 > MAX_COORD_BP {
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: coordinate exceeds maximum supported {} bp ({e1}, {e2})",
                line_no + 1,
                MAX_COORD_BP
            )));
        }
        if e1 - s1 > MAX_INPUT_ANCHOR_WIDTH_BP || e2 - s2 > MAX_INPUT_ANCHOR_WIDTH_BP {
            return Err(RefineError::InvalidBedpe(format!(
                "line {}: anchor width exceeds maximum supported {} bp ({} bp, {} bp)",
                line_no + 1,
                MAX_INPUT_ANCHOR_WIDTH_BP,
                e1 - s1,
                e2 - s2
            )));
        }

        let n_cols = parts.len();
        if let Some(exp) = expected_cols {
            if n_cols != exp {
                return Err(RefineError::InvalidBedpe(format!(
                    "line {} has {} columns, expected {} to match previous rows",
                    line_no + 1,
                    n_cols,
                    exp
                )));
            }
        } else {
            if !header_cols.is_empty() && header_cols.len() != n_cols {
                return Err(RefineError::InvalidBedpe(format!(
                    "line {} has {} columns, but BEDPE header has {} columns",
                    line_no + 1,
                    n_cols,
                    header_cols.len()
                )));
            }
            expected_cols = Some(n_cols);
        }

        let extra_cols = if n_cols > 6 {
            Some(parts[6..].join("\t"))
        } else {
            None
        };
        loops.push(InputLoop {
            chrom1: parts[0].to_string(),
            start1: s1,
            end1: e1,
            chrom2: parts[3].to_string(),
            start2: s2,
            end2: e2,
            extra_cols,
        });
    }

    if header_cols.is_empty() {
        header_cols = vec![
            "chrom1".into(),
            "start1".into(),
            "end1".into(),
            "chrom2".into(),
            "start2".into(),
            "end2".into(),
        ];
        if let Some(first) = loops.first()
            && let Some(ref extra) = first.extra_cols
        {
            let n_extra = extra.split('\t').count();
            for k in 0..n_extra {
                header_cols.push(format!("col{}", k + 7));
            }
        }
    }

    Ok((header_cols, loops))
}

struct AnchorRegion {
    start_bp: u64,
    end_bp: u64,
    /// `10 bp` histograms covering `[start_bp, end_bp)` for distal (`>= min_dist_1d_bp`) endpoints.
    cov_plus_dist: Vec<u32>,
    cov_minus_dist: Vec<u32>,
    /// Unstranded distal endpoints (from `.` or missing strand columns), included in total 1D density
    /// without polluting strand-resolved cut-wall / nucleosome-dipole polarity.
    cov_unstranded_dist: Vec<u32>,
    /// Distal endpoints whose partner lies to the right (`p_other > p_self`, `>= min_dist_1d_bp`).
    cov_right_dist: Vec<u32>,
    /// Distal endpoints whose partner lies to the left (`p_other < p_self`, `>= min_dist_1d_bp`).
    cov_left_dist: Vec<u32>,
}

impl AnchorRegion {
    fn new(start_bp: u64, end_bp: u64) -> Self {
        let n_bins = ((end_bp - start_bp).div_ceil(HIST_STEP_BP)) as usize;
        Self {
            start_bp,
            end_bp,
            cov_plus_dist: vec![0u32; n_bins],
            cov_minus_dist: vec![0u32; n_bins],
            cov_unstranded_dist: vec![0u32; n_bins],
            cov_right_dist: vec![0u32; n_bins],
            cov_left_dist: vec![0u32; n_bins],
        }
    }

    #[inline]
    fn n_bins(&self) -> usize {
        self.cov_plus_dist.len()
    }

    #[inline]
    fn total_dist(&self, idx: usize) -> f64 {
        (self.cov_plus_dist[idx] as u64
            + self.cov_minus_dist[idx] as u64
            + self.cov_unstranded_dist[idx] as u64) as f64
    }

    #[inline]
    fn record_distal_bin(&mut self, bin_idx: usize, flags: u8) {
        if bin_idx < self.cov_plus_dist.len() {
            match flags & 0b11 {
                1 => self.cov_plus_dist[bin_idx] = self.cov_plus_dist[bin_idx].saturating_add(1),
                2 => self.cov_minus_dist[bin_idx] = self.cov_minus_dist[bin_idx].saturating_add(1),
                _ => {
                    self.cov_unstranded_dist[bin_idx] =
                        self.cov_unstranded_dist[bin_idx].saturating_add(1);
                }
            }
            match (flags >> 2) & 0b11 {
                1 => self.cov_right_dist[bin_idx] = self.cov_right_dist[bin_idx].saturating_add(1),
                2 => self.cov_left_dist[bin_idx] = self.cov_left_dist[bin_idx].saturating_add(1),
                _ => {}
            }
        }
    }
}

/// Compact cache-friendly entry stored in the per-1kb-slot CSR index for O(1) 2D loop lookup.
#[derive(Debug, Clone, Copy)]
struct SlotLoopEntry {
    q1_s: u64,
    q1_e: u64,
    q2_s: u64,
    q2_e: u64,
    lidx: u32,
}

struct ChromIndex {
    regions: Vec<AnchorRegion>,
    /// Direct `1024 bp`-slot lookup -> region index (`u32::MAX` = no region).
    /// Merging regions with gap `<= 1024 bp` guarantees every coarse slot intersects at most 1 region.
    coarse: Vec<u32>,
    /// Flat CSR indexing loops whose `q1` box overlaps each `1024 bp` coarse slot.
    /// Guarantees O(1) small-slice scan per pair even if regions chain-merge at 50k–100k loops!
    slot_loop_off: Vec<u32>,
    slot_loops: Vec<SlotLoopEntry>,
}

impl ChromIndex {
    #[inline]
    fn find_region(&self, pos: u64) -> Option<usize> {
        let slot = (pos >> COARSE_SHIFT) as usize;
        if slot >= self.coarse.len() {
            return None;
        }
        let ridx = self.coarse[slot];
        if ridx == u32::MAX {
            return None;
        }
        let r = ridx as usize;
        let reg = &self.regions[r];
        if pos >= reg.start_bp && pos < reg.end_bp {
            Some(r)
        } else {
            None
        }
    }

    #[inline]
    fn slot_entries(&self, pos: u64) -> &[SlotLoopEntry] {
        let slot = (pos >> COARSE_SHIFT) as usize;
        if slot + 1 >= self.slot_loop_off.len() {
            return &[];
        }
        let a = self.slot_loop_off[slot] as usize;
        let b = self.slot_loop_off[slot + 1] as usize;
        &self.slot_loops[a..b]
    }
}

struct CisLoopMeta {
    orig_idx: usize,
    chrom_id: usize,
    s1: u64,
    e1: u64,
    s2: u64,
    e2: u64,
    swapped: bool,
    q1_s: u64,
    q1_e: u64,
    q2_s: u64,
    q2_e: u64,
}

struct CisLoopAcc {
    orig_idx: usize,
    chrom_id: usize,
    s1: u64,
    e1: u64,
    s2: u64,
    e2: u64,
    swapped: bool,
    q1_s: u64,
    q2_s: u64,
    reg1: usize,
    reg2: usize,
    n_pairs: u32,
    n_stranded_pairs: u32,
    /// 4-strand counts `[++, +-, -+, --]` for pairs with valid `+`/`-` strands on both ends.
    strand_counts: [u32; 4],
    /// Compact `10 bp` histograms of loop-specific read endpoints over `[q1_s, q1_e)` and `[q2_s, q2_e)`.
    hist1: Vec<u32>,
    hist2: Vec<u32>,
}

/// Compact 1D distal endpoint hit produced by parallel BGZF line parsing.
#[derive(Clone, Copy)]
struct Hit1D {
    chrom_id: u32,
    reg_idx: u32,
    bin_idx: u32,
    /// Low 2 bits: strand (`0 = None`, `1 = '+'`, `2 = '-'`);
    /// bits 2..4: direction (`0 = None`, `1 = right`, `2 = left`).
    flags: u8,
}

/// Compact 2D loop hit produced by parallel BGZF line parsing.
#[derive(Clone, Copy)]
struct Hit2D {
    lidx: u32,
    b1: u32,
    b2: u32,
    /// `0..=3` for `[++, +-, -+, --]`, or `u8::MAX` if unstranded.
    strand_code: u8,
}

/// Parsed output of one inflated BGZF block: boundary prefix/suffix plus compact hits for
/// all complete middle lines contained within the block.
struct BlockParseResult {
    prefix: Vec<u8>,
    suffix: Vec<u8>,
    has_nl: bool,
    n_pairs_read: u64,
    hits_1d: Vec<Hit1D>,
    hits_2d: Vec<Hit2D>,
}

enum PairsInput {
    Bgzf(BufReader<std::io::Chain<Cursor<Vec<u8>>, File>>),
    Stream(Box<dyn BufRead>),
}

/// Read up to `buf.len()` bytes, retrying on `Interrupted` and handling short FIFO reads.
fn read_up_to<R: Read>(r: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < buf.len() {
        match r.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// Detect RFC 1952 + BGZF (`FEXTRA` + `BC` subfield with valid `BSIZE`) from an 18-byte peek.
fn is_bgzf_header_prefix(peek: &[u8]) -> bool {
    if peek.len() < 18 {
        return false;
    }
    if peek[0] != 0x1f || peek[1] != 0x8b || peek[2] != 8 || (peek[3] & 0x04) == 0 {
        return false;
    }
    let xlen = u16::from_le_bytes([peek[10], peek[11]]) as usize;
    if xlen < 6 {
        return false;
    }
    if peek[12] == b'B' && peek[13] == b'C' && peek[14] == 2 && peek[15] == 0 {
        let bsize = u16::from_le_bytes([peek[16], peek[17]]) as usize;
        let total = bsize + 1;
        return total >= 12 + xlen + 8 && total <= BGZF_MAX_BLOCK_SIZE;
    }
    false
}

/// Single-open BGZF / gzip / plain-text reader (works cleanly on regular files AND FIFOs/pipes).
fn open_pairs_input(path: &Path) -> Result<PairsInput, RefineError> {
    let mut f = File::open(path)?;
    let mut peek_buf = [0u8; 18];
    let n_peek = read_up_to(&mut f, &mut peek_buf)?;
    let prefix = peek_buf[..n_peek].to_vec();

    if is_bgzf_header_prefix(&prefix) {
        let chained = Cursor::new(prefix).chain(f);
        return Ok(PairsInput::Bgzf(BufReader::with_capacity(
            512 * 1024,
            chained,
        )));
    }

    let is_gz = prefix.len() >= 2 && prefix[0] == 0x1f && prefix[1] == 0x8b;
    let chained = Cursor::new(prefix).chain(f);
    let br = BufReader::with_capacity(512 * 1024, chained);
    if is_gz {
        // Non-BGZF gzip (including concatenated plain gzip streams): stream via MultiGzDecoder.
        let dec = MultiGzDecoder::new(br);
        Ok(PairsInput::Stream(Box::new(BufReader::with_capacity(
            512 * 1024,
            dec,
        ))))
    } else {
        Ok(PairsInput::Stream(Box::new(br)))
    }
}

/// Read the next complete compressed BGZF block from `r`. Returns `Ok(None)` at clean EOF.
fn read_next_bgzf_block<R: Read>(r: &mut R) -> Result<Option<Vec<u8>>, RefineError> {
    let mut hdr = [0u8; 12];
    let n = read_up_to(r, &mut hdr)?;
    if n == 0 {
        return Ok(None);
    }
    if n < 12 {
        return Err(RefineError::InvalidPairs(
            "truncated BGZF block header".into(),
        ));
    }
    if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 8 || (hdr[3] & 0x04) == 0 {
        return Err(RefineError::InvalidPairs(
            "invalid or non-BGZF member header inside BGZF stream".into(),
        ));
    }
    let xlen = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
    if xlen < 6 {
        return Err(RefineError::InvalidPairs(
            "BGZF FEXTRA length too short for BC subfield".into(),
        ));
    }
    let mut extra = vec![0u8; xlen];
    r.read_exact(&mut extra)?;

    let mut bsize_opt: Option<usize> = None;
    let mut pos = 0usize;
    while pos + 4 <= xlen {
        let si1 = extra[pos];
        let si2 = extra[pos + 1];
        let slen = u16::from_le_bytes([extra[pos + 2], extra[pos + 3]]) as usize;
        pos += 4;
        if pos + slen > xlen {
            return Err(RefineError::InvalidPairs(
                "malformed BGZF FEXTRA subfield length".into(),
            ));
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            bsize_opt = Some(u16::from_le_bytes([extra[pos], extra[pos + 1]]) as usize);
            break;
        }
        pos += slen;
    }
    let bsize = bsize_opt
        .ok_or_else(|| RefineError::InvalidPairs("BGZF block missing BC subfield".into()))?;
    let total_len = bsize + 1;
    let prefix_len = 12 + xlen;
    if total_len < prefix_len + 8 || total_len > BGZF_MAX_BLOCK_SIZE {
        return Err(RefineError::InvalidPairs(format!(
            "invalid BGZF BSIZE ({bsize}) for XLEN ({xlen})"
        )));
    }
    let mut block = Vec::with_capacity(total_len);
    block.extend_from_slice(&hdr);
    block.extend_from_slice(&extra);
    block.resize(total_len, 0);
    r.read_exact(&mut block[prefix_len..])?;
    Ok(Some(block))
}

/// Inflate a single BGZF block via `GzDecoder`, validating RFC 1952 CRC32 and ISIZE.
fn inflate_bgzf_block(compressed: &[u8]) -> Result<Vec<u8>, RefineError> {
    let isize_hint = if compressed.len() >= 4 {
        let n = compressed.len();
        u32::from_le_bytes([
            compressed[n - 4],
            compressed[n - 3],
            compressed[n - 2],
            compressed[n - 1],
        ]) as usize
    } else {
        0
    };
    let mut out = Vec::with_capacity(isize_hint.min(BGZF_MAX_BLOCK_SIZE));
    let mut dec = GzDecoder::new(compressed);
    dec.read_to_end(&mut out)?;
    Ok(out)
}

/// Zero-allocation parser for a single `.pairs` data line against read-only `&[ChromIndex]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn parse_data_line_to_hits(
    raw_line: &[u8],
    col_spec: PairsColumns,
    chrom_to_id: &HashMap<Vec<u8>, usize>,
    chrom_indices: &[ChromIndex],
    min_dist_1d_bp: u64,
    cached_chr: &mut Vec<u8>,
    cached_cid: &mut Option<usize>,
    n_pairs_read: &mut u64,
    hits_1d: &mut Vec<Hit1D>,
    hits_2d: &mut Vec<Hit2D>,
) {
    let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    if line.is_empty() || line[0] == b'#' {
        return;
    }

    let mut c1: &[u8] = b"";
    let mut c2: &[u8] = b"";
    let mut p1_b: &[u8] = b"";
    let mut p2_b: &[u8] = b"";
    let mut s1_b: &[u8] = b"";
    let mut s2_b: &[u8] = b"";
    let mut col_idx = 0usize;
    for field in line.split(|&b| b == b'\t') {
        if col_idx == col_spec.chr1 {
            c1 = field;
        } else if col_idx == col_spec.pos1 {
            p1_b = field;
        } else if col_idx == col_spec.chr2 {
            c2 = field;
        } else if col_idx == col_spec.pos2 {
            p2_b = field;
        } else if Some(col_idx) == col_spec.strand1 {
            s1_b = field;
        } else if Some(col_idx) == col_spec.strand2 {
            s2_b = field;
        }
        if col_idx >= col_spec.max_col {
            col_idx += 1;
            break;
        }
        col_idx += 1;
    }
    if col_idx <= col_spec.max_col {
        return;
    }
    *n_pairs_read += 1;

    if c1 != c2 {
        return;
    }
    let cid = if c1 == cached_chr.as_slice() {
        *cached_cid
    } else {
        cached_chr.clear();
        cached_chr.extend_from_slice(c1);
        *cached_cid = chrom_to_id.get(c1).copied();
        *cached_cid
    };
    let Some(chrom_id) = cid else {
        return;
    };

    // 4DN `.pairs` coordinates are 1-based -> align to 0-based BEDPE coordinates.
    let Some(mut p1) = parse_u64_ascii(p1_b).map(|v| v.saturating_sub(1)) else {
        return;
    };
    let Some(mut p2) = parse_u64_ascii(p2_b).map(|v| v.saturating_sub(1)) else {
        return;
    };
    let mut s1 = if col_spec.strand1.is_some() {
        parse_strand_bytes(s1_b)
    } else {
        None
    };
    let mut s2 = if col_spec.strand2.is_some() {
        parse_strand_bytes(s2_b)
    } else {
        None
    };

    if p1 > p2 {
        std::mem::swap(&mut p1, &mut p2);
        std::mem::swap(&mut s1, &mut s2);
    }
    let is_distal = (p2 - p1) >= min_dist_1d_bp;

    let ci = &chrom_indices[chrom_id];
    let r1_opt = ci.find_region(p1);
    let r2_opt = ci.find_region(p2);

    if is_distal {
        let (dir1_code, dir2_code) = if p1 < p2 { (1u8, 2u8) } else { (0u8, 0u8) };
        if let Some(r1) = r1_opt {
            let reg = &ci.regions[r1];
            let s_code = match s1 {
                Some(true) => 1u8,
                Some(false) => 2u8,
                None => 0u8,
            };
            hits_1d.push(Hit1D {
                chrom_id: chrom_id as u32,
                reg_idx: r1 as u32,
                bin_idx: ((p1 - reg.start_bp) / HIST_STEP_BP) as u32,
                flags: s_code | (dir1_code << 2),
            });
        }
        if let Some(r2) = r2_opt {
            let reg = &ci.regions[r2];
            let s_code = match s2 {
                Some(true) => 1u8,
                Some(false) => 2u8,
                None => 0u8,
            };
            hits_1d.push(Hit1D {
                chrom_id: chrom_id as u32,
                reg_idx: r2 as u32,
                bin_idx: ((p2 - reg.start_bp) / HIST_STEP_BP) as u32,
                flags: s_code | (dir2_code << 2),
            });
        }
    }

    if r1_opt.is_some() && r2_opt.is_some() {
        let strand_code: u8 = match (s1, s2) {
            (Some(true), Some(true)) => 0,   // ++
            (Some(true), Some(false)) => 1,  // +-
            (Some(false), Some(true)) => 2,  // -+
            (Some(false), Some(false)) => 3, // --
            _ => u8::MAX,
        };
        for entry in ci.slot_entries(p1) {
            if p1 >= entry.q1_s && p1 < entry.q1_e && p2 >= entry.q2_s && p2 < entry.q2_e {
                hits_2d.push(Hit2D {
                    lidx: entry.lidx,
                    b1: ((p1 - entry.q1_s) / HIST_STEP_BP) as u32,
                    b2: ((p2 - entry.q2_s) / HIST_STEP_BP) as u32,
                    strand_code,
                });
            }
        }
    }
}

/// Fold compact hits into `chrom_indices` and `cis_loops` in exact deterministic stream order.
#[inline]
fn apply_hits(
    hits_1d: &[Hit1D],
    hits_2d: &[Hit2D],
    chrom_indices: &mut [ChromIndex],
    cis_loops: &mut [CisLoopAcc],
    cis_endpoints_matched_1d: &mut u64,
    cis_pairs_matched_2d: &mut u64,
) {
    for h in hits_1d {
        let reg = &mut chrom_indices[h.chrom_id as usize].regions[h.reg_idx as usize];
        reg.record_distal_bin(h.bin_idx as usize, h.flags);
        *cis_endpoints_matched_1d += 1;
    }
    for h in hits_2d {
        let lp = &mut cis_loops[h.lidx as usize];
        lp.n_pairs = lp.n_pairs.saturating_add(1);
        if h.strand_code < 4 {
            lp.n_stranded_pairs = lp.n_stranded_pairs.saturating_add(1);
            lp.strand_counts[h.strand_code as usize] =
                lp.strand_counts[h.strand_code as usize].saturating_add(1);
        }
        let b1 = h.b1 as usize;
        if b1 < lp.hist1.len() {
            lp.hist1[b1] = lp.hist1[b1].saturating_add(1);
        }
        let b2 = h.b2 as usize;
        if b2 < lp.hist2.len() {
            lp.hist2[b2] = lp.hist2[b2].saturating_add(1);
        }
        *cis_pairs_matched_2d += 1;
    }
}

/// Parse all complete middle lines of an inflated BGZF block in parallel, returning only the
/// boundary prefix/suffix bytes and compact hit buffers so the 64 KiB inflated block is freed immediately.
fn parse_inflated_block(
    inflated: &[u8],
    col_spec: PairsColumns,
    chrom_to_id: &HashMap<Vec<u8>, usize>,
    chrom_indices: &[ChromIndex],
    min_dist_1d_bp: u64,
) -> BlockParseResult {
    let Some(first_nl) = inflated.iter().position(|&b| b == b'\n') else {
        return BlockParseResult {
            prefix: inflated.to_vec(),
            suffix: Vec::new(),
            has_nl: false,
            n_pairs_read: 0,
            hits_1d: Vec::new(),
            hits_2d: Vec::new(),
        };
    };
    let last_nl = inflated
        .iter()
        .rposition(|&b| b == b'\n')
        .unwrap_or(first_nl);
    let prefix = inflated[..first_nl].to_vec();
    let suffix = inflated[last_nl + 1..].to_vec();

    let mut n_pairs_read = 0u64;
    let mut hits_1d = Vec::with_capacity(256);
    let mut hits_2d = Vec::with_capacity(32);

    if first_nl < last_nl {
        let mut cached_chr: Vec<u8> = Vec::with_capacity(32);
        let mut cached_cid: Option<usize> = None;
        for line in inflated[first_nl + 1..last_nl].split(|&b| b == b'\n') {
            parse_data_line_to_hits(
                line,
                col_spec,
                chrom_to_id,
                chrom_indices,
                min_dist_1d_bp,
                &mut cached_chr,
                &mut cached_cid,
                &mut n_pairs_read,
                &mut hits_1d,
                &mut hits_2d,
            );
        }
    }

    BlockParseResult {
        prefix,
        suffix,
        has_nl: true,
        n_pairs_read,
        hits_1d,
        hits_2d,
    }
}

/// Process a single line (header or data), resolving `#columns:` or inferring columns on first data line.
#[allow(clippy::too_many_arguments)]
fn process_header_or_data_line(
    raw_line: &[u8],
    cols: &mut Option<PairsColumns>,
    chrom_to_id: &HashMap<Vec<u8>, usize>,
    chrom_indices: &mut [ChromIndex],
    cis_loops: &mut [CisLoopAcc],
    min_dist_1d_bp: u64,
    cached_chr: &mut Vec<u8>,
    cached_cid: &mut Option<usize>,
    total_pairs_read: &mut u64,
    cis_endpoints_matched_1d: &mut u64,
    cis_pairs_matched_2d: &mut u64,
    tmp_hits_1d: &mut Vec<Hit1D>,
    tmp_hits_2d: &mut Vec<Hit2D>,
) -> Result<(), RefineError> {
    let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    if line.is_empty() {
        return Ok(());
    }
    if line[0] == b'#' {
        if line.starts_with(b"#columns:") {
            *cols = PairsColumns::from_header(line);
        }
        return Ok(());
    }
    let col_spec = match *cols {
        Some(c) => c,
        None => {
            let Some(inferred) = PairsColumns::infer_from_data_line(line) else {
                return Err(RefineError::InvalidPairs(
                    "could not infer column layout from first data line".into(),
                ));
            };
            *cols = Some(inferred);
            inferred
        }
    };
    tmp_hits_1d.clear();
    tmp_hits_2d.clear();
    parse_data_line_to_hits(
        line,
        col_spec,
        chrom_to_id,
        chrom_indices,
        min_dist_1d_bp,
        cached_chr,
        cached_cid,
        total_pairs_read,
        tmp_hits_1d,
        tmp_hits_2d,
    );
    apply_hits(
        tmp_hits_1d,
        tmp_hits_2d,
        chrom_indices,
        cis_loops,
        cis_endpoints_matched_1d,
        cis_pairs_matched_2d,
    );
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct PairsColumns {
    chr1: usize,
    pos1: usize,
    chr2: usize,
    pos2: usize,
    strand1: Option<usize>,
    strand2: Option<usize>,
    max_col: usize,
}

impl PairsColumns {
    fn from_header(header_bytes: &[u8]) -> Option<Self> {
        let s = std::str::from_utf8(header_bytes).ok()?;
        let rest = s.strip_prefix("#columns:")?.trim();
        let cols: Vec<&str> = rest.split_whitespace().collect();
        let mut chr1 = None;
        let mut pos1 = None;
        let mut chr2 = None;
        let mut pos2 = None;
        let mut strand1 = None;
        let mut strand2 = None;
        for (i, &c) in cols.iter().enumerate() {
            match c {
                "chr1" | "chrom1" => chr1 = Some(i),
                "pos1" => pos1 = Some(i),
                "chr2" | "chrom2" => chr2 = Some(i),
                "pos2" => pos2 = Some(i),
                "strand1" => strand1 = Some(i),
                "strand2" => strand2 = Some(i),
                _ => {}
            }
        }
        let (c1, p1, c2, p2) = (chr1?, pos1?, chr2?, pos2?);
        let max_col = [c1, p1, c2, p2]
            .into_iter()
            .chain(strand1)
            .chain(strand2)
            .max()
            .unwrap_or(0);
        Some(Self {
            chr1: c1,
            pos1: p1,
            chr2: c2,
            pos2: p2,
            strand1,
            strand2,
            max_col,
        })
    }

    fn infer_from_data_line(line: &[u8]) -> Option<Self> {
        let mut fields: [&[u8]; 8] = [&[]; 8];
        let mut n = 0usize;
        for f in line.split(|&b| b == b'\t') {
            if n < fields.len() {
                fields[n] = f;
            }
            n += 1;
        }
        let is_strand = |b: &[u8]| b == b"+" || b == b"-" || b == b".";

        // Prefer 6-column format when cols 4 & 5 are strands and cols 1 & 3 are positions
        // (avoids misclassifying Ensembl numeric chroms like `1\t1000\t1\t2000\t+\t-`).
        if n >= 6
            && parse_u64_ascii(fields[1]).is_some()
            && parse_u64_ascii(fields[3]).is_some()
            && is_strand(fields[4])
            && is_strand(fields[5])
        {
            return Some(Self {
                chr1: 0,
                pos1: 1,
                chr2: 2,
                pos2: 3,
                strand1: Some(4),
                strand2: Some(5),
                max_col: 5,
            });
        }
        // Standard 4DN: readID chr1 pos1 chr2 pos2 [strand1 strand2 ...]
        if n >= 5 && parse_u64_ascii(fields[2]).is_some() && parse_u64_ascii(fields[4]).is_some() {
            let has_strands = n >= 7 && is_strand(fields[5]) && is_strand(fields[6]);
            return Some(Self {
                chr1: 1,
                pos1: 2,
                chr2: 3,
                pos2: 4,
                strand1: if has_strands { Some(5) } else { None },
                strand2: if has_strands { Some(6) } else { None },
                max_col: if has_strands { 6 } else { 4 },
            });
        }
        // Minimal 4-column without strands: chr1 pos1 chr2 pos2
        if n >= 4 && parse_u64_ascii(fields[1]).is_some() && parse_u64_ascii(fields[3]).is_some() {
            return Some(Self {
                chr1: 0,
                pos1: 1,
                chr2: 2,
                pos2: 3,
                strand1: None,
                strand2: None,
                max_col: 3,
            });
        }
        None
    }
}

#[inline]
fn parse_u64_ascii(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc = 0u64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

#[inline]
fn parse_strand_bytes(bytes: &[u8]) -> Option<bool> {
    match bytes {
        b"+" => Some(true),
        b"-" => Some(false),
        _ => None,
    }
}

fn gaussian_smooth_1d(src: &[f64], sigma_bins: f64) -> Vec<f64> {
    let n = src.len();
    if n == 0 || !sigma_bins.is_finite() || sigma_bins <= 1e-6 {
        return src.to_vec();
    }
    let rad = ((3.5 * sigma_bins).ceil() as usize).min(n);
    let mut kern = Vec::with_capacity(2 * rad + 1);
    let mut ksum = 0.0;
    let inv2s2 = 0.5 / (sigma_bins * sigma_bins);
    for d in -(rad as isize)..=(rad as isize) {
        let w = (-(d as f64) * (d as f64) * inv2s2).exp();
        kern.push(w);
        ksum += w;
    }
    for w in &mut kern {
        *w /= ksum;
    }

    let mut out = vec![0.0f64; n];
    for (i, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        let mut w_acc = 0.0;
        let lo = i.saturating_sub(rad);
        let hi = (i + rad).min(n - 1);
        for j in lo..=hi {
            let w = kern[j + rad - i];
            acc += src[j] * w;
            w_acc += w;
        }
        *dst = if w_acc > 0.0 { acc / w_acc } else { 0.0 };
    }
    out
}

/// Histogram-based interquartile range (`p75 - p25`) in base pairs from a `10 bp` histogram.
fn histogram_iqr_bp(hist: &[u32], total: u32) -> f64 {
    if total < 2 {
        return 0.0;
    }
    let q25_target = 0.25 * (total as f64);
    let q75_target = 0.75 * (total as f64);
    let mut cum = 0.0f64;
    let mut p25 = 0.0f64;
    let mut p75 = 0.0f64;
    let mut got25 = false;
    for (i, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let prev = cum;
        cum += c as f64;
        let pos_bp = (i as f64) * (HIST_STEP_BP as f64);
        if !got25 && cum >= q25_target {
            let frac = (q25_target - prev) / (c as f64);
            p25 = pos_bp + frac * (HIST_STEP_BP as f64);
            got25 = true;
        }
        if cum >= q75_target {
            let frac = (q75_target - prev) / (c as f64);
            p75 = pos_bp + frac * (HIST_STEP_BP as f64);
            break;
        }
    }
    (p75 - p25).max(0.0)
}

/// Maximum fraction of reads falling in any contiguous `50 bp` (5-bin) micro-window.
fn max_50bp_pileup_frac(hist: &[u32], total: u32) -> f64 {
    if total == 0 || hist.is_empty() {
        return 0.0;
    }
    let w = (50 / HIST_STEP_BP) as usize; // 5 bins
    if hist.len() <= w {
        return 1.0;
    }
    let mut cur: u64 = hist[..w].iter().map(|&c| c as u64).sum();
    let mut best = cur;
    for i in w..hist.len() {
        cur = cur + (hist[i] as u64) - (hist[i - w] as u64);
        if cur > best {
            best = cur;
        }
    }
    (best as f64) / (total as f64)
}

/// Deterministic linear-interpolation percentile on a sorted non-empty slice (`pct` in `[0.0, 1.0]`).
fn sorted_percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = pct.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
}

/// Inner divergent cut-wall z-score (`[c-75, c-15)` `-`, `[c+15, c+75)` `+` around bin center)
/// scaled by `strand_sign`.
#[inline]
fn z_in_at(reg: &AnchorRegion, c: usize, strand_sign: f64) -> f64 {
    if c < 7 || c + 8 > reg.n_bins() {
        return 0.0;
    }
    let lm: f64 = reg.cov_minus_dist[c - 7..c - 1]
        .iter()
        .map(|&v| v as f64)
        .sum();
    let lp: f64 = reg.cov_plus_dist[c - 7..c - 1]
        .iter()
        .map(|&v| v as f64)
        .sum();
    let rp: f64 = reg.cov_plus_dist[c + 2..c + 8]
        .iter()
        .map(|&v| v as f64)
        .sum();
    let rm: f64 = reg.cov_minus_dist[c + 2..c + 8]
        .iter()
        .map(|&v| v as f64)
        .sum();
    let stranded = lm + lp + rp + rm;
    if stranded <= 0.0 {
        return 0.0;
    }
    strand_sign * ((lm + rp) - (lp + rm)) / (stranded + 1.0).sqrt()
}

/// Summary of scanning the 10-lobe phase-locked Micro-C CTCF matched filter over a bin interval.
#[derive(Clone, Copy, Debug)]
struct MicroC10LobeScan {
    /// Region bin achieving max ghost-suppressed summit score `0.7 * z_10lobe + 0.3 * z_sub`
    /// (all 10 lobes symmetric about `reg.start_bp + c_z10 * 10`).
    c_z10: usize,
    /// Maximum 10-lobe matched-filter z-score (`z_sub + z_n1 + z_n2` over `sqrt(sum_10 + 1)`).
    best_z10: f64,
    /// Central `80 bp` sub-nucleosomal dipole `z_sub` evaluated at `c_z10`.
    z_sub_at_z10: f64,
    /// Maximum anti-linker score `0.5 * z_10lobe + 0.5 * min(z_sub, z_n1)` across the scan range.
    best_z10anti: f64,
}

/// Exact `O(scan_len)` prefix-sum scan of the 10-lobe Micro-C CTCF array across `[scan_lo..=scan_hi]`:
/// - Central `80 bp` sub-nucleosomal CTCF particle (`z_sub`): `[-40..0](+)`, `[0..+40](-)`
/// - `±1` phased nucleosomes (`z_n1`): `[-240..-160](+)`, `[-120..-60](-)`, `[+60..+120](+)`, `[+160..+240](-)`
/// - `±2` phased nucleosomes (`z_n2`): `[-400..-340](+)`, `[-300..-240](-)`, `[+240..+300](+)`, `[+340..+400](-)`
///
/// Respects `strand_sign` (`+1.0` for `5prime`, `-1.0` for `junction`).
fn scan_microc_10lobe(
    reg: &AnchorRegion,
    scan_lo: usize,
    scan_hi: usize,
    fallback_c: usize,
    strand_sign: f64,
) -> MicroC10LobeScan {
    let reg_len = reg.n_bins();
    if reg_len < 80 {
        return MicroC10LobeScan {
            c_z10: fallback_c,
            best_z10: 0.0,
            z_sub_at_z10: 0.0,
            best_z10anti: 0.0,
        };
    }
    let lo = scan_lo.max(40);
    let hi = scan_hi.min(reg_len - 40);
    if lo > hi {
        return MicroC10LobeScan {
            c_z10: fallback_c,
            best_z10: 0.0,
            z_sub_at_z10: 0.0,
            best_z10anti: 0.0,
        };
    }

    let base = lo - 40;
    let span_end = hi + 40;
    let span = span_end - base;
    let mut pref_p = Vec::with_capacity(span + 1);
    let mut pref_m = Vec::with_capacity(span + 1);
    pref_p.push(0u64);
    pref_m.push(0u64);
    let mut acc_p = 0u64;
    let mut acc_m = 0u64;
    for i in base..span_end {
        acc_p += reg.cov_plus_dist[i] as u64;
        acc_m += reg.cov_minus_dist[i] as u64;
        pref_p.push(acc_p);
        pref_m.push(acc_m);
    }

    #[inline]
    fn sum_pm(pref_p: &[u64], pref_m: &[u64], a: usize, b: usize) -> (f64, f64) {
        (
            (pref_p[b] - pref_p[a]) as f64,
            (pref_m[b] - pref_m[a]) as f64,
        )
    }

    let mut c_z10 = fallback_c;
    let mut best_summit_sc = f64::NEG_INFINITY;
    let mut best_z10 = f64::NEG_INFINITY;
    let mut z_sub_at_z10 = 0.0f64;
    let mut best_z10anti = f64::NEG_INFINITY;

    for c in lo..=hi {
        let rel = c - base;

        // Central 80 bp sub-nucleosomal CTCF particle: [-40..0](+), [0..+40](-)
        let (lp4, lm4) = sum_pm(&pref_p, &pref_m, rel - 4, rel);
        let (rp4, rm4) = sum_pm(&pref_p, &pref_m, rel, rel + 4);
        let num_sub = (lp4 - lm4) + (rm4 - rp4);
        let den_sub = lp4 + lm4 + rp4 + rm4;
        let z_sub = if den_sub > 0.0 {
            strand_sign * num_sub / (den_sub + 1.0).sqrt()
        } else {
            0.0
        };

        // ±1 phased nucleosomes: [-240..-160](+), [-120..-60](-), [+60..+120](+), [+160..+240](-)
        let (n1_lp, n1_lm) = sum_pm(&pref_p, &pref_m, rel - 24, rel - 16);
        let (n1_ilp, n1_ilm) = sum_pm(&pref_p, &pref_m, rel - 12, rel - 6);
        let (n1_irp, n1_irm) = sum_pm(&pref_p, &pref_m, rel + 6, rel + 12);
        let (n1_rp, n1_rm) = sum_pm(&pref_p, &pref_m, rel + 16, rel + 24);
        let num_n1 = (n1_lp - n1_lm) + (n1_ilm - n1_ilp) + (n1_irp - n1_irm) + (n1_rm - n1_rp);
        let den_n1 = n1_lp + n1_lm + n1_ilp + n1_ilm + n1_irp + n1_irm + n1_rp + n1_rm;
        let z_n1 = if den_n1 > 0.0 {
            strand_sign * num_n1 / (den_n1 + 1.0).sqrt()
        } else {
            0.0
        };

        // ±2 phased nucleosomes: [-400..-340](+), [-300..-240](-), [+240..+300](+), [+340..+400](-)
        let (n2_lp, n2_lm) = sum_pm(&pref_p, &pref_m, rel - 40, rel - 34);
        let (n2_ilp, n2_ilm) = sum_pm(&pref_p, &pref_m, rel - 30, rel - 24);
        let (n2_irp, n2_irm) = sum_pm(&pref_p, &pref_m, rel + 24, rel + 30);
        let (n2_rp, n2_rm) = sum_pm(&pref_p, &pref_m, rel + 34, rel + 40);
        let num_n2 = (n2_lp - n2_lm) + (n2_ilm - n2_ilp) + (n2_irp - n2_irm) + (n2_rm - n2_rp);
        let den_n2 = n2_lp + n2_lm + n2_ilp + n2_ilm + n2_irp + n2_irm + n2_rp + n2_rm;

        let den_10 = den_sub + den_n1 + den_n2;
        let z_10 = if den_10 > 0.0 {
            strand_sign * (num_sub + num_n1 + num_n2) / (den_10 + 1.0).sqrt()
        } else {
            0.0
        };
        let z10anti = 0.5 * z_10 + 0.5 * z_sub.min(z_n1);
        // Emphasize central sub-nucleosomal particle to suppress ±200/320 bp ghost sidelobes.
        let summit_sc = 0.7 * z_10 + 0.3 * z_sub;

        if z_10 > best_z10 {
            best_z10 = z_10;
        }
        if summit_sc > best_summit_sc {
            best_summit_sc = summit_sc;
            c_z10 = c;
            z_sub_at_z10 = z_sub;
        }
        if z10anti > best_z10anti {
            best_z10anti = z10anti;
        }
    }

    MicroC10LobeScan {
        c_z10,
        best_z10: if best_z10.is_finite() { best_z10 } else { 0.0 },
        z_sub_at_z10,
        best_z10anti: if best_z10anti.is_finite() {
            best_z10anti
        } else {
            0.0
        },
    }
}

/// Distal read sum & per-10bp-bin mean in `±250 bp` around `c`, plus per-10bp-bin mean in
/// flanking background `±[600..1500 bp]` (boundary-safe near chromosome start/end).
#[inline]
fn wide_window_stats(reg: &AnchorRegion, c: usize) -> (f64, f64, f64) {
    let n = reg.n_bins();
    if n == 0 || c >= n {
        return (0.0, 0.0, 0.0);
    }
    let in_lo = c.saturating_sub(25);
    let in_hi = (c + 25).min(n - 1);
    let r250: f64 = (in_lo..=in_hi).map(|i| reg.total_dist(i)).sum();
    let m_in = r250 / ((in_hi - in_lo + 1) as f64);

    let mut fl_sum = 0.0f64;
    let mut fl_bins = 0usize;
    if c > 60 {
        let l_lo = c.saturating_sub(150);
        let l_hi = c - 60;
        for i in l_lo..l_hi {
            fl_sum += reg.total_dist(i);
            fl_bins += 1;
        }
    }
    if c + 61 < n {
        let r_lo = c + 61;
        let r_hi = (c + 151).min(n);
        for i in r_lo..r_hi {
            fl_sum += reg.total_dist(i);
            fl_bins += 1;
        }
    }
    let m_fl = if fl_bins > 0 {
        fl_sum / (fl_bins as f64)
    } else {
        0.0
    };
    (r250, m_in, m_fl)
}

/// Super-resolved functional extrusion polarity (`dist_dir_frac`, `dist_dir_z`, `inferred_strand`)
/// measured from distal (`>= min_dist_1d_bp`) right- vs. left-partner reads in `±150 bp` of `summit_bp`.
#[inline]
fn extrusion_polarity_at(
    reg: &AnchorRegion,
    summit_bp: u64,
    dir_z_threshold: f64,
) -> (f64, f64, &'static str) {
    let n = reg.n_bins();
    if n == 0 || summit_bp < reg.start_bp || summit_bp >= reg.end_bp {
        return (0.5, 0.0, ".");
    }
    let s_bin = (((summit_bp - reg.start_bp) / HIST_STEP_BP) as usize).min(n - 1);
    let lo = s_bin.saturating_sub(15);
    let hi = (s_bin + 15).min(n - 1);
    let r10: f64 = reg.cov_right_dist[lo..=hi].iter().map(|&v| v as f64).sum();
    let l10: f64 = reg.cov_left_dist[lo..=hi].iter().map(|&v| v as f64).sum();
    let tot = r10 + l10;
    let frac = (r10 + 0.5) / (tot + 1.0);
    let z = (r10 - l10) / (tot + 1.0).sqrt();
    let strand = if z >= dir_z_threshold {
        "+"
    } else if z <= -dir_z_threshold {
        "-"
    } else {
        "."
    };
    (frac, z, strand)
}

/// Stage-A summary for one unique anchor used to calibrate library flanking background and protocol regime.
struct AnchorCalibSample {
    r250: f64,
    flank_bg_bin: f64,
    max_z_in: f64,
    max_z_10lobe: f64,
    max_z_10anti: f64,
}

/// Compute 1D-only smooth summit and shift-invariant dipole maxima (`z_in` over `±60 bp`,
/// `z_10lobe` & `z_10anti` over `±200 bp`) for library-wide flanking background calibration and protocol auto-detection.
fn probe_anchor_for_calibration(
    reg: &AnchorRegion,
    anc_start: u64,
    anc_end: u64,
    cfg: &RefineConfig,
) -> AnchorCalibSample {
    let reg_len = reg.n_bins();
    if reg_len == 0 || anc_start < reg.start_bp || anc_end > reg.end_bp {
        return AnchorCalibSample {
            r250: 0.0,
            flank_bg_bin: 0.0,
            max_z_in: 0.0,
            max_z_10lobe: 0.0,
            max_z_10anti: 0.0,
        };
    }
    let win_start = anc_start.saturating_sub(REGION_PAD_BP).max(reg.start_bp);
    let win_end = anc_end.saturating_add(REGION_PAD_BP).min(reg.end_bp);
    let rb0 = ((win_start - reg.start_bp) / HIST_STEP_BP) as usize;
    let rb1 = (((win_end - reg.start_bp).div_ceil(HIST_STEP_BP)) as usize).min(reg_len);
    let wlen = rb1.saturating_sub(rb0);
    if wlen == 0 {
        return AnchorCalibSample {
            r250: 0.0,
            flank_bg_bin: 0.0,
            max_z_in: 0.0,
            max_z_10lobe: 0.0,
            max_z_10anti: 0.0,
        };
    }
    let actual_win_start = reg.start_bp + (rb0 as u64) * HIST_STEP_BP;
    let d10: Vec<f64> = (rb0..rb1).map(|i| reg.total_dist(i)).collect();
    let tr_150 = gaussian_smooth_1d(&d10, cfg.smooth_sigma_bp / (HIST_STEP_BP as f64));
    let ab0 = (anc_start.saturating_sub(actual_win_start) / HIST_STEP_BP) as usize;
    let ab1 = ((anc_end
        .saturating_sub(actual_win_start)
        .div_ceil(HIST_STEP_BP)) as usize)
        .min(wlen);
    if ab0 >= ab1 {
        return AnchorCalibSample {
            r250: 0.0,
            flank_bg_bin: 0.0,
            max_z_in: 0.0,
            max_z_10lobe: 0.0,
            max_z_10anti: 0.0,
        };
    }
    let mut best_k = ab0 + (ab1 - ab0) / 2;
    let mut best_s = 0.0f64;
    for (k, &s1d) in tr_150.iter().enumerate().take(ab1).skip(ab0) {
        if s1d > best_s {
            best_s = s1d;
            best_k = k;
        }
    }
    let g_pk = rb0 + best_k;
    let (r250, _m_in, flank_bg_bin) = wide_window_stats(reg, g_pk);

    let g_ab0 = rb0 + ab0;
    let g_ab1 = rb0 + ab1;
    let strand_sign = cfg.pair_pos.strand_sign();

    let (_c_in, max_z_in) = find_best_z_in(reg, g_pk, g_ab0, g_ab1, strand_sign);
    let mc_local = scan_microc_10lobe(
        reg,
        g_pk.saturating_sub(20).max(g_ab0),
        (g_pk + 20).min(g_ab1.saturating_sub(1)),
        g_pk,
        strand_sign,
    );

    AnchorCalibSample {
        r250,
        flank_bg_bin,
        max_z_in: max_z_in.max(0.0),
        max_z_10lobe: mc_local.best_z10.max(0.0),
        max_z_10anti: mc_local.best_z10anti.max(0.0),
    }
}

/// Unified inner (`-40/+40 bp`) divergent cut-wall center selection within `±60 bp` of `g_pk`,
/// clamped to `[g_ab0, g_ab1)` and valid histogram bounds.
/// Only shifts away from `g_pk` when a strictly positive divergent doublet (`z_in > 0.0`) exists.
fn find_best_z_in(
    reg: &AnchorRegion,
    g_pk: usize,
    g_ab0: usize,
    g_ab1: usize,
    strand_sign: f64,
) -> (usize, f64) {
    let reg_len = reg.n_bins();
    let in_lo = g_pk.saturating_sub(6).max(g_ab0).max(7);
    let in_hi = (g_pk + 6)
        .min(g_ab1.saturating_sub(1))
        .min(reg_len.saturating_sub(8));
    let mut c_in = g_pk;
    let mut best_z = z_in_at(reg, g_pk, strand_sign);
    if in_lo <= in_hi {
        let mut best_pos = 0.0f64;
        for cand in in_lo..=in_hi {
            let zi = z_in_at(reg, cand, strand_sign);
            if zi > best_pos {
                best_pos = zi;
                c_in = cand;
            }
        }
        if best_pos > 0.0 {
            best_z = best_pos;
        }
    }
    (c_in, best_z)
}

/// Compute super-resolved summit, protocol-adaptive MNase footprint features, and functional
/// extrusion polarity for one anchor.
#[allow(clippy::too_many_arguments)]
fn refine_single_anchor(
    reg: &AnchorRegion,
    anc_start: u64,
    anc_end: u64,
    loop_q_start: u64,
    loop_hist: &[u32],
    loop_n_pairs: u32,
    is_short_range: bool,
    resolved_protocol: ResolvedProtocol,
    lib_fl_med: f64,
    cfg: &RefineConfig,
) -> AnchorFootprint {
    let default_mid = anc_start + (anc_end - anc_start) / 2;
    let reg_len = reg.n_bins();
    if reg_len == 0 || anc_start < reg.start_bp || anc_end > reg.end_bp {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }

    // Extract padded slice [anc_start - REGION_PAD_BP, anc_end + REGION_PAD_BP] aligned strictly
    // to the region's 10 bp grid so non-10bp-aligned BEDPE coordinates suffer zero sub-bin drift.
    let win_start = anc_start.saturating_sub(REGION_PAD_BP).max(reg.start_bp);
    let win_end = anc_end.saturating_add(REGION_PAD_BP).min(reg.end_bp);
    let rb0 = ((win_start - reg.start_bp) / HIST_STEP_BP) as usize;
    let rb1 = (((win_end - reg.start_bp).div_ceil(HIST_STEP_BP)) as usize).min(reg_len);
    let wlen = rb1.saturating_sub(rb0);
    if wlen == 0 {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }
    let actual_win_start = reg.start_bp + (rb0 as u64) * HIST_STEP_BP;

    let mut d10 = vec![0.0f64; wlen];
    let mut d10_sum = 0.0f64;
    for (k, dst) in d10.iter_mut().enumerate() {
        let v = reg.total_dist(rb0 + k);
        *dst = v;
        d10_sum += v;
    }

    if d10_sum == 0.0 && loop_n_pairs == 0 {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }

    let tr_150 = gaussian_smooth_1d(&d10, cfg.smooth_sigma_bp / (HIST_STEP_BP as f64));
    let tr_60 = gaussian_smooth_1d(&d10, cfg.narrow_sigma_bp / (HIST_STEP_BP as f64));

    // Restrict summit search strictly to bins overlapping the original anchor interval [anc_start, anc_end).
    let ab0 = (anc_start.saturating_sub(actual_win_start) / HIST_STEP_BP) as usize;
    let ab1 = ((anc_end
        .saturating_sub(actual_win_start)
        .div_ceil(HIST_STEP_BP)) as usize)
        .min(wlen);
    if ab0 >= ab1 {
        return AnchorFootprint::fallback(anc_start, anc_end);
    }

    let use_loop_kde = loop_n_pairs >= 3 && !loop_hist.is_empty();
    let loop_kde: Vec<f64> = if use_loop_kde {
        let raw_lh: Vec<f64> = loop_hist.iter().map(|&c| c as f64).collect();
        gaussian_smooth_1d(&raw_lh, cfg.smooth_sigma_bp / (HIST_STEP_BP as f64))
    } else {
        Vec::new()
    };

    let max_s1d_in_anc = tr_150[ab0..ab1].iter().copied().fold(0.0f64, f64::max);

    let mut best_k = ab0 + (ab1 - ab0) / 2;
    let mut best_sc = 0.0f64;
    let mut found_positive = false;
    for (k, &s1d) in tr_150.iter().enumerate().take(ab1).skip(ab0) {
        let sc = if use_loop_kde {
            let pos_bp = actual_win_start + (k as u64) * HIST_STEP_BP;
            let skde = if pos_bp >= loop_q_start {
                let lk = ((pos_bp - loop_q_start) / HIST_STEP_BP) as usize;
                loop_kde.get(lk).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            if is_short_range {
                (1.0 + skde).ln() * (1.5 + s1d).ln()
            } else if max_s1d_in_anc > 0.0 {
                (1.0 + s1d).ln() * (1.5 + skde).ln()
            } else {
                skde
            }
        } else {
            s1d
        };
        if sc > best_sc {
            best_sc = sc;
            best_k = k;
            found_positive = true;
        }
    }

    let smooth_summit_bp = if found_positive {
        let raw_summit = actual_win_start + (best_k as u64) * HIST_STEP_BP + HIST_STEP_BP / 2;
        raw_summit.clamp(anc_start, anc_end.saturating_sub(1))
    } else {
        default_mid
    };

    let strand_sign = cfg.pair_pos.strand_sign();
    let g_pk = rb0 + best_k;
    let g_ab0 = rb0 + ab0;
    let g_ab1 = rb0 + ab1;

    // 1. Inner (-40/+40 bp) divergent cut-wall doublet search (unified with Stage A calibration).
    let (c_in, best_z_in) = find_best_z_in(reg, g_pk, g_ab0, g_ab1, strand_sign);

    // 2. Full-anchor 10-lobe phase-locked Micro-C CTCF array scan across [g_ab0, g_ab1).
    let mc_scan = scan_microc_10lobe(reg, g_ab0, g_ab1.saturating_sub(1), g_pk, strand_sign);

    // 3. Resolve protocol-specific summit_bp, footprint evaluation center `c_fp`, and scoring regime.
    let (summit_bp, c_fp, use_microc_score) = if cfg.restriction {
        (smooth_summit_bp, c_in, false)
    } else {
        match resolved_protocol {
            ResolvedProtocol::Intact | ResolvedProtocol::NonMnase => {
                (smooth_summit_bp, c_in, false)
            }
            ResolvedProtocol::MicroC => {
                if mc_scan.best_z10 >= MICROC_DIPOLE_CENTER_Z {
                    let s_bp = (reg.start_bp + (mc_scan.c_z10 as u64) * HIST_STEP_BP)
                        .clamp(anc_start, anc_end.saturating_sub(1));
                    (s_bp, mc_scan.c_z10, true)
                } else {
                    (smooth_summit_bp, g_pk, true)
                }
            }
            ResolvedProtocol::Dual => {
                // Only engage 10-lobe Micro-C centering & zero-shape scoring when a genuine
                // 10-lobe CTCF array (positive central sub-nucleosomal particle `z_sub > 0`
                // and positive anti-linker score) outperforms `z_in`; otherwise keep Intact.
                let is_true_microc_10lobe = mc_scan.best_z10 >= MICROC_DIPOLE_CENTER_Z
                    && mc_scan.best_z10anti > 0.0
                    && mc_scan.z_sub_at_z10 > 0.0
                    && mc_scan.best_z10 > 1.10 * best_z_in.max(0.0);
                if is_true_microc_10lobe {
                    let s_bp = (reg.start_bp + (mc_scan.c_z10 as u64) * HIST_STEP_BP)
                        .clamp(anc_start, anc_end.saturating_sub(1));
                    (s_bp, mc_scan.c_z10, true)
                } else {
                    (smooth_summit_bp, c_in, false)
                }
            }
        }
    };

    // 4. Narrow footprint metrics (`sharp`, depth-invariant `sh_core`, `peak_ratio`, `div_z`, `fwhm_bp`).
    //    Evaluate `div_z` consistently at the finalized `c_fp` (which equals `c_in` in Intact
    //    mode and the finalized `summit_bp` center in MicroC mode).
    let div_z_at_fp = z_in_at(reg, c_fp, strand_sign);
    let (sharp, sh_core, div_z, peak_ratio, fwhm_bp) = if c_fp >= 40 && c_fp + 41 <= reg_len {
        let total_walls: f64 = (c_fp - 7..c_fp - 1)
            .chain(c_fp + 2..c_fp + 8)
            .map(|i| reg.total_dist(i))
            .sum();
        let flank_l: f64 = (c_fp - 40..c_fp - 15).map(|i| reg.total_dist(i)).sum();
        let flank_r: f64 = (c_fp + 16..c_fp + 41).map(|i| reg.total_dist(i)).sum();
        let flank = flank_l + flank_r;
        let sharp = ((total_walls / 12.0 + 0.5) / (flank / 50.0 + 0.5)).ln();
        let alpha_core = (0.5 * lib_fl_med).max(0.02);
        let sh_core = ((total_walls / 12.0 + alpha_core) / (flank / 50.0 + alpha_core)).ln();

        let loc_c = c_fp.saturating_sub(rb0).min(wlen - 1);
        let peak_ratio = tr_60[loc_c] / (tr_150[loc_c] + 0.1);

        let flank_mean = flank / 50.0;
        let fwhm_bp = if tr_60[loc_c] <= flank_mean || tr_60[loc_c] <= 0.0 {
            anc_end - anc_start
        } else {
            let half = 0.5 * (tr_60[loc_c] + flank_mean);
            let mut l_off = 1usize;
            while loc_c >= l_off && l_off < 100 && tr_60[loc_c - l_off] > half {
                l_off += 1;
            }
            let mut r_off = 1usize;
            while loc_c + r_off < wlen && r_off < 100 && tr_60[loc_c + r_off] > half {
                r_off += 1;
            }
            ((l_off + r_off) as u64) * HIST_STEP_BP
        };
        (sharp, sh_core, div_z_at_fp, peak_ratio, fwhm_bp)
    } else {
        (0.0, 0.0, div_z_at_fp, 0.0, anc_end - anc_start)
    };

    // 5. Depth- and protocol-stable `ctcf_score` using flanking-background calibration (`lib_fl_med`).
    let (r250_dist, _m_in, _m_fl) = wide_window_stats(reg, c_fp);
    let ctcf_score = if cfg.restriction || resolved_protocol == ResolvedProtocol::NonMnase {
        0.0
    } else if use_microc_score {
        // Zero-shape 10-lobe anti-linker Micro-C detector: requires BOTH phased nucleosomes and
        // the central 80 bp sub-nucleosomal CTCF particle, normalized by `(lib_fl_med + 1.0).sqrt()`
        // and mildly width-damped so 1 kb and 5 kb anchors share the universal 1.55 threshold.
        let width_kb = ((anc_end - anc_start) as f64 / 1000.0).max(1.0);
        let scale_eff = MICROC_10LOBE_SCALE / (1.0 + MICROC_WIDTH_LOG_DAMP * width_kb.ln());
        scale_eff * mc_scan.best_z10anti / (lib_fl_med + 1.0).sqrt()
    } else {
        // Tight ±40 bp core-sharpness × FWHM narrowness gated by depth-normalized ±40 bp strand dipole:
        // suppresses broad open-chromatin CRE mimics (`TEAD4`/`SP1`/`H3K4me3`/`H3K27ac`/`EWS::FLI1`)
        // while preserving sharp `±40 bp` MNase-wall CTCF sensitivity and depth invariance.
        let z_norm = best_z_in.max(0.0) / (lib_fl_med + 1.0).sqrt();
        let gate_arg =
            (-(z_norm - CTCF_DIPOLE_GATE_CENTER) / CTCF_DIPOLE_GATE_SCALE).clamp(-40.0, 40.0);
        let dipole_gate = 1.0 / (1.0 + gate_arg.exp());
        let fwhm_arg = ((fwhm_bp as f64 - CTCF_FWHM_GATE_CENTER_BP) / CTCF_FWHM_GATE_SCALE_BP)
            .clamp(-40.0, 40.0);
        let fwhm_gate = 0.40 + 0.60 / (1.0 + fwhm_arg.exp());
        0.70 * z_norm.asinh() + 0.75 * sh_core.clamp(0.0, 1.6) * dipole_gate * fwhm_gate
    };

    // 6. Super-resolved functional extrusion polarity around `summit_bp` (always computed, incl. --restriction).
    let (dist_dir_frac, dist_dir_z, inferred_strand) =
        extrusion_polarity_at(reg, summit_bp, cfg.dir_z_threshold);

    AnchorFootprint {
        summit_bp,
        sharp,
        peak_ratio,
        div_z,
        fwhm_bp,
        nuc_dipole_z: mc_scan.best_z10,
        ctcf_score,
        r250_dist,
        dist_dir_frac,
        dist_dir_z,
        inferred_strand,
    }
}

#[derive(Clone, Copy, Debug)]
struct LoopQcMetrics {
    strand_chi2_p: f64,
    same_strand_frac: f64,
    min_iqr_bp: f64,
    pileup_50bp_frac: f64,
    qc_flag: &'static str,
}

fn evaluate_loop_qc(lp: &CisLoopAcc, cfg: &RefineConfig) -> LoopQcMetrics {
    let n_pairs = lp.n_pairs;
    let n_stranded = lp.n_stranded_pairs;
    let min_qc = cfg.min_qc_pairs.max(1);
    if n_pairs < min_qc {
        return LoopQcMetrics {
            strand_chi2_p: 1.0,
            same_strand_frac: 0.5,
            min_iqr_bp: 0.0,
            pileup_50bp_frac: 0.0,
            qc_flag: "LOW_READS",
        };
    }

    let (strand_chi2_p, same_strand_frac, bad_strand) = if n_stranded >= min_qc {
        let ns = n_stranded as f64;
        let exp = ns * 0.25;
        let chi2_stat: f64 = lp
            .strand_counts
            .iter()
            .map(|&c| {
                let d = (c as f64) - exp;
                d * d / exp
            })
            .sum();
        let p = chi2_df3_sf(chi2_stat);
        let sf = ((lp.strand_counts[0] as u64 + lp.strand_counts[3] as u64) as f64) / ns;
        let bad = p < cfg.strand_p_cutoff && (sf - 0.5).abs() >= cfg.same_strand_dev_cutoff;
        (p, sf, bad)
    } else {
        (1.0, 0.5, false)
    };

    let iqr1 = histogram_iqr_bp(&lp.hist1, n_pairs);
    let iqr2 = histogram_iqr_bp(&lp.hist2, n_pairs);
    let min_iqr_bp = iqr1.min(iqr2);
    let pileup_50bp_frac =
        max_50bp_pileup_frac(&lp.hist1, n_pairs).max(max_50bp_pileup_frac(&lp.hist2, n_pairs));

    // In `--restriction` mode (DpnII/MboI/HindIII), natural cut-site clustering
    // causes high 50 bp pileup fractions; skip pileup flagging while keeping 4-strand QC.
    let bad_pileup = !cfg.restriction
        && pileup_50bp_frac >= cfg.pileup_50bp_cutoff
        && min_iqr_bp <= cfg.min_iqr_cutoff_bp;
    let qc_flag = match (bad_strand, bad_pileup) {
        (true, true) => "STRAND_AND_PILEUP",
        (true, false) => "STRAND_SKEW",
        (false, true) => "PILEUP_ARTIFACT",
        (false, false) => "PASS",
    };

    LoopQcMetrics {
        strand_chi2_p,
        same_strand_frac,
        min_iqr_bp,
        pileup_50bp_frac,
        qc_flag,
    }
}

/// Stream a 4DN `.pairs` / `.pairs.gz` file once and refine all loops in `bedpe_path`.
pub fn refine_loops_from_pairs(
    bedpe_path: &Path,
    pairs_path: &Path,
    cfg: &RefineConfig,
) -> Result<RefineOutput, RefineError> {
    if !cfg.smooth_sigma_bp.is_finite()
        || cfg.smooth_sigma_bp <= 0.0
        || cfg.smooth_sigma_bp > 5_000.0
    {
        return Err(RefineError::InvalidBedpe(format!(
            "smooth_sigma_bp ({}) must be finite and in (0, 5000]",
            cfg.smooth_sigma_bp
        )));
    }
    if !cfg.narrow_sigma_bp.is_finite()
        || cfg.narrow_sigma_bp <= 0.0
        || cfg.narrow_sigma_bp > 5_000.0
    {
        return Err(RefineError::InvalidBedpe(format!(
            "narrow_sigma_bp ({}) must be finite and in (0, 5000]",
            cfg.narrow_sigma_bp
        )));
    }
    if cfg.replace_coords && cfg.footprint_half_width_bp == 0 {
        return Err(RefineError::InvalidBedpe(
            "footprint_half_width_bp must be >= 1 when replace_coords is true".into(),
        ));
    }
    if let Some(pad) = cfg.loop_pad_bp
        && pad > MAX_LOOP_PAD_BP
    {
        return Err(RefineError::InvalidBedpe(format!(
            "loop_pad_bp ({pad}) exceeds maximum supported {MAX_LOOP_PAD_BP} bp"
        )));
    }
    if !cfg.dir_z_threshold.is_finite() || cfg.dir_z_threshold <= 0.0 {
        return Err(RefineError::InvalidBedpe(format!(
            "dir_z_threshold ({}) must be finite and > 0",
            cfg.dir_z_threshold
        )));
    }
    if !cfg.ctcf_score_threshold.is_finite() {
        return Err(RefineError::InvalidBedpe(format!(
            "ctcf_score_threshold ({}) must be finite",
            cfg.ctcf_score_threshold
        )));
    }
    if !cfg.min_r250_reads.is_finite() || cfg.min_r250_reads < 0.0 {
        return Err(RefineError::InvalidBedpe(format!(
            "min_r250_reads ({}) must be finite and >= 0",
            cfg.min_r250_reads
        )));
    }

    let (header_cols, input_loops) = read_loops_bedpe(bedpe_path)?;

    // 1. Collect per-chromosome padded anchor intervals for all cis loops.
    let mut chrom_to_id: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut raw_intervals: Vec<Vec<(u64, u64)>> = Vec::new();
    let mut cis_meta: Vec<CisLoopMeta> = Vec::new();

    for (orig_idx, lp) in input_loops.iter().enumerate() {
        if lp.chrom1 != lp.chrom2 {
            continue;
        }
        let chrom_bytes = lp.chrom1.as_bytes();
        let chrom_id = if let Some(&id) = chrom_to_id.get(chrom_bytes) {
            id
        } else {
            let id = raw_intervals.len();
            chrom_to_id.insert(chrom_bytes.to_vec(), id);
            raw_intervals.push(Vec::new());
            id
        };
        let (s1, e1, s2, e2, swapped) = if lp.start1 <= lp.start2 {
            (lp.start1, lp.end1, lp.start2, lp.end2, false)
        } else {
            (lp.start2, lp.end2, lp.start1, lp.end1, true)
        };
        let pad1 = cfg
            .loop_pad_bp
            .unwrap_or_else(|| if e1 - s1 >= 4_000 { 0 } else { 1_000 });
        let pad2 = cfg
            .loop_pad_bp
            .unwrap_or_else(|| if e2 - s2 >= 4_000 { 0 } else { 1_000 });
        let q1_s = s1.saturating_sub(pad1);
        let q2_e = e2.saturating_add(pad2);
        // Keep padded query boxes strictly disjoint when input anchors are non-overlapping
        // (`e1 <= s2`) so close cis loops never admit `<1 kb` self-ligation/mononucleosome reads.
        let (q1_e, q2_s) = if e1 <= s2 {
            let mid = e1 + (s2 - e1) / 2;
            (
                e1.saturating_add(pad1).min(mid),
                s2.saturating_sub(pad2).max(mid),
            )
        } else {
            (e1.saturating_add(pad1), s2.saturating_sub(pad2))
        };

        raw_intervals[chrom_id].push((
            q1_s.saturating_sub(REGION_PAD_BP),
            q1_e.saturating_add(REGION_PAD_BP),
        ));
        raw_intervals[chrom_id].push((
            q2_s.saturating_sub(REGION_PAD_BP),
            q2_e.saturating_add(REGION_PAD_BP),
        ));
        cis_meta.push(CisLoopMeta {
            orig_idx,
            chrom_id,
            s1,
            e1,
            s2,
            e2,
            swapped,
            q1_s,
            q1_e,
            q2_s,
            q2_e,
        });
    }

    // Early return if there are zero cis loops (empty or trans-only BEDPE): verify pairs_path is
    // readable so typos / missing files still fail fast, then skip streaming `.pairs`.
    if cis_meta.is_empty() {
        let _ = File::open(pairs_path)?;
        let resolved_protocol = match cfg.protocol {
            RefineProtocol::Intact => ResolvedProtocol::Intact,
            RefineProtocol::MicroC => ResolvedProtocol::MicroC,
            RefineProtocol::Auto => ResolvedProtocol::Dual,
        };
        let out_loops = input_loops
            .into_iter()
            .map(|lp| {
                let r = LoopRefinement {
                    anchor1: AnchorFootprint::fallback(lp.start1, lp.end1),
                    anchor2: AnchorFootprint::fallback(lp.start2, lp.end2),
                    n_pairs: 0,
                    n_stranded_pairs: 0,
                    strand_counts: [0; 4],
                    strand_chi2_p: 1.0,
                    same_strand_frac: 0.5,
                    min_iqr_bp: 0.0,
                    pileup_50bp_frac: 0.0,
                    qc_flag: "TRANS_SKIPPED",
                    loop_class: "TRANS_SKIPPED",
                };
                (lp, r)
            })
            .collect();
        return Ok(RefineOutput {
            header_cols,
            loops: out_loops,
            total_pairs_read: 0,
            cis_endpoints_matched_1d: 0,
            cis_pairs_matched_2d: 0,
            resolved_protocol,
            lib_flank_med_bin: 0.0,
        });
    }

    // 2. Merge padded anchor intervals with gap <= COARSE_STRIDE (1024 bp) so every
    //    coarse lookup slot maps to at most one region (O(1) exact lookup).
    let mut chrom_indices: Vec<ChromIndex> = Vec::with_capacity(raw_intervals.len());
    for mut ivs in raw_intervals {
        ivs.sort_unstable();
        let mut regions: Vec<AnchorRegion> = Vec::new();
        for (s, e) in ivs {
            if let Some(last) = regions.last_mut()
                && s <= last.end_bp.saturating_add(COARSE_STRIDE)
            {
                if e > last.end_bp {
                    last.end_bp = e;
                }
                continue;
            }
            regions.push(AnchorRegion {
                start_bp: s,
                end_bp: e,
                cov_plus_dist: Vec::new(),
                cov_minus_dist: Vec::new(),
                cov_unstranded_dist: Vec::new(),
                cov_right_dist: Vec::new(),
                cov_left_dist: Vec::new(),
            });
        }
        let max_end = regions.last().map(|r| r.end_bp).unwrap_or(0);
        let n_slots = ((max_end >> COARSE_SHIFT) as usize) + 2;
        let mut coarse = vec![u32::MAX; n_slots];
        for (ridx, reg) in regions.iter_mut().enumerate() {
            *reg = AnchorRegion::new(reg.start_bp, reg.end_bp);
            let s_slot = (reg.start_bp >> COARSE_SHIFT) as usize;
            let e_slot = ((reg.end_bp.saturating_sub(1)) >> COARSE_SHIFT) as usize;
            for slot in &mut coarse[s_slot..=e_slot] {
                *slot = ridx as u32;
            }
        }
        chrom_indices.push(ChromIndex {
            regions,
            coarse,
            slot_loop_off: vec![0u32; n_slots + 1],
            slot_loops: Vec::new(),
        });
    }

    // 3. Build per-loop 2D accumulators and a flat per-1kb-slot CSR index for O(1) 2D pair matching.
    let mut slot_counts: Vec<Vec<u32>> = chrom_indices
        .iter()
        .map(|ci| vec![0u32; ci.coarse.len()])
        .collect();
    let mut cis_loops: Vec<CisLoopAcc> = Vec::with_capacity(cis_meta.len());
    let mut slot_entries_tmp: Vec<(usize, usize, usize, SlotLoopEntry)> =
        Vec::with_capacity(cis_meta.len());

    for m in cis_meta {
        let ci = &chrom_indices[m.chrom_id];
        let reg1 = ci
            .find_region(m.s1)
            .expect("anchor1 must fall inside region");
        let reg2 = ci
            .find_region(m.s2)
            .expect("anchor2 must fall inside region");
        let lidx = cis_loops.len() as u32;
        let h1_len = ((m.q1_e - m.q1_s).div_ceil(HIST_STEP_BP)) as usize;
        let h2_len = ((m.q2_e - m.q2_s).div_ceil(HIST_STEP_BP)) as usize;
        let s_slot = (m.q1_s >> COARSE_SHIFT) as usize;
        let e_slot = ((m.q1_e.saturating_sub(1)) >> COARSE_SHIFT) as usize;
        for c in &mut slot_counts[m.chrom_id][s_slot..=e_slot] {
            *c += 1;
        }
        slot_entries_tmp.push((
            m.chrom_id,
            s_slot,
            e_slot,
            SlotLoopEntry {
                q1_s: m.q1_s,
                q1_e: m.q1_e,
                q2_s: m.q2_s,
                q2_e: m.q2_e,
                lidx,
            },
        ));
        cis_loops.push(CisLoopAcc {
            orig_idx: m.orig_idx,
            chrom_id: m.chrom_id,
            s1: m.s1,
            e1: m.e1,
            s2: m.s2,
            e2: m.e2,
            swapped: m.swapped,
            q1_s: m.q1_s,
            q2_s: m.q2_s,
            reg1,
            reg2,
            n_pairs: 0,
            n_stranded_pairs: 0,
            strand_counts: [0u32; 4],
            hist1: vec![0u32; h1_len],
            hist2: vec![0u32; h2_len],
        });
    }

    let mut slot_cursors: Vec<Vec<u32>> = Vec::with_capacity(chrom_indices.len());
    for (cid, ci) in chrom_indices.iter_mut().enumerate() {
        let mut acc = 0u32;
        for (slot, &cnt) in slot_counts[cid].iter().enumerate() {
            ci.slot_loop_off[slot] = acc;
            acc += cnt;
        }
        ci.slot_loop_off[slot_counts[cid].len()] = acc;
        ci.slot_loops = vec![
            SlotLoopEntry {
                q1_s: 0,
                q1_e: 0,
                q2_s: 0,
                q2_e: 0,
                lidx: 0,
            };
            acc as usize
        ];
        slot_cursors.push(ci.slot_loop_off[..slot_counts[cid].len()].to_vec());
    }
    for (cid, s_slot, e_slot, entry) in slot_entries_tmp {
        let ci = &mut chrom_indices[cid];
        let cursors = &mut slot_cursors[cid];
        for cursor in &mut cursors[s_slot..=e_slot] {
            let pos = *cursor as usize;
            ci.slot_loops[pos] = entry;
            *cursor += 1;
        }
    }

    // 4. Single-pass zero-allocation streaming over `.pairs` / `.pairs.gz` / parallel BGZF.
    let pairs_input = open_pairs_input(pairs_path)?;
    let mut cols: Option<PairsColumns> = None;
    let mut total_pairs_read = 0u64;
    let mut cis_endpoints_matched_1d = 0u64;
    let mut cis_pairs_matched_2d = 0u64;

    let mut cached_chr: Vec<u8> = Vec::with_capacity(32);
    let mut cached_cid: Option<usize> = None;
    let mut tmp_hits_1d: Vec<Hit1D> = Vec::with_capacity(64);
    let mut tmp_hits_2d: Vec<Hit2D> = Vec::with_capacity(16);

    let first_bedpe_chrom = input_loops
        .iter()
        .find(|lp| lp.chrom1 == lp.chrom2)
        .map(|lp| lp.chrom1.as_str())
        .unwrap_or("");
    let is_bgzf_parallel = matches!(pairs_input, PairsInput::Bgzf(_));
    match pairs_input {
        PairsInput::Bgzf(mut br) => {
            let mut carry: Vec<u8> = Vec::with_capacity(512);
            let mut batch: Vec<Vec<u8>> = Vec::with_capacity(BGZF_BATCH_BLOCKS);
            let mut saw_any_bgzf_block = false;
            let mut last_bgzf_block_empty = false;

            let fold_parsed_blocks = |parsed: Vec<Option<BlockParseResult>>,
                                      col_spec: PairsColumns,
                                      carry: &mut Vec<u8>,
                                      chrom_indices: &mut [ChromIndex],
                                      cis_loops: &mut [CisLoopAcc],
                                      cached_chr: &mut Vec<u8>,
                                      cached_cid: &mut Option<usize>,
                                      total_pairs_read: &mut u64,
                                      cis_endpoints_matched_1d: &mut u64,
                                      cis_pairs_matched_2d: &mut u64,
                                      tmp_hits_1d: &mut Vec<Hit1D>,
                                      tmp_hits_2d: &mut Vec<Hit2D>|
             -> Result<(), RefineError> {
                for blk in parsed.into_iter().flatten() {
                    if !blk.has_nl {
                        if carry.len() + blk.prefix.len() > MAX_SPLIT_LINE_BYTES {
                            return Err(RefineError::InvalidPairs(
                                "line in BGZF stream exceeds 16 MiB safety cap".into(),
                            ));
                        }
                        carry.extend_from_slice(&blk.prefix);
                        continue;
                    }
                    if carry.len() + blk.prefix.len() > MAX_SPLIT_LINE_BYTES {
                        return Err(RefineError::InvalidPairs(
                            "line in BGZF stream exceeds 16 MiB safety cap".into(),
                        ));
                    }
                    carry.extend_from_slice(&blk.prefix);
                    tmp_hits_1d.clear();
                    tmp_hits_2d.clear();
                    parse_data_line_to_hits(
                        carry,
                        col_spec,
                        &chrom_to_id,
                        chrom_indices,
                        cfg.min_dist_1d_bp,
                        cached_chr,
                        cached_cid,
                        total_pairs_read,
                        tmp_hits_1d,
                        tmp_hits_2d,
                    );
                    apply_hits(
                        tmp_hits_1d,
                        tmp_hits_2d,
                        chrom_indices,
                        cis_loops,
                        cis_endpoints_matched_1d,
                        cis_pairs_matched_2d,
                    );
                    *total_pairs_read += blk.n_pairs_read;
                    apply_hits(
                        &blk.hits_1d,
                        &blk.hits_2d,
                        chrom_indices,
                        cis_loops,
                        cis_endpoints_matched_1d,
                        cis_pairs_matched_2d,
                    );
                    carry.clear();
                    carry.extend_from_slice(&blk.suffix);
                }
                Ok(())
            };

            loop {
                batch.clear();
                while batch.len() < BGZF_BATCH_BLOCKS {
                    match read_next_bgzf_block(&mut br)? {
                        Some(blk) => batch.push(blk),
                        None => break,
                    }
                }
                if batch.is_empty() {
                    break;
                }
                saw_any_bgzf_block = true;

                if let Some(col_spec) = cols {
                    let parsed: Vec<Option<BlockParseResult>> = batch
                        .par_iter()
                        .map(|raw_blk| -> Result<Option<BlockParseResult>, RefineError> {
                            let inflated = inflate_bgzf_block(raw_blk)?;
                            if inflated.is_empty() {
                                return Ok(None);
                            }
                            Ok(Some(parse_inflated_block(
                                &inflated,
                                col_spec,
                                &chrom_to_id,
                                &chrom_indices,
                                cfg.min_dist_1d_bp,
                            )))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    last_bgzf_block_empty = parsed.last().is_some_and(Option::is_none);

                    fold_parsed_blocks(
                        parsed,
                        col_spec,
                        &mut carry,
                        &mut chrom_indices,
                        &mut cis_loops,
                        &mut cached_chr,
                        &mut cached_cid,
                        &mut total_pairs_read,
                        &mut cis_endpoints_matched_1d,
                        &mut cis_pairs_matched_2d,
                        &mut tmp_hits_1d,
                        &mut tmp_hits_2d,
                    )?;
                } else {
                    // Initial batch: inflate all blocks in parallel, resolve header / column
                    // layout sequentially on the first block(s), then parse remaining blocks in parallel.
                    let inflated_batch: Vec<Vec<u8>> = batch
                        .par_iter()
                        .map(|raw_blk| inflate_bgzf_block(raw_blk))
                        .collect::<Result<Vec<_>, _>>()?;

                    let mut idx = 0usize;
                    while idx < inflated_batch.len() && cols.is_none() {
                        let buf = &inflated_batch[idx];
                        idx += 1;
                        if buf.is_empty() {
                            continue;
                        }
                        let mut start = 0usize;
                        for (pos, &b) in buf.iter().enumerate() {
                            if b == b'\n' {
                                if carry.len() + (pos - start) > MAX_SPLIT_LINE_BYTES {
                                    return Err(RefineError::InvalidPairs(
                                        "line in BGZF stream exceeds 16 MiB safety cap".into(),
                                    ));
                                }
                                carry.extend_from_slice(&buf[start..pos]);
                                process_header_or_data_line(
                                    &carry,
                                    &mut cols,
                                    &chrom_to_id,
                                    &mut chrom_indices,
                                    &mut cis_loops,
                                    cfg.min_dist_1d_bp,
                                    &mut cached_chr,
                                    &mut cached_cid,
                                    &mut total_pairs_read,
                                    &mut cis_endpoints_matched_1d,
                                    &mut cis_pairs_matched_2d,
                                    &mut tmp_hits_1d,
                                    &mut tmp_hits_2d,
                                )?;
                                carry.clear();
                                start = pos + 1;
                            }
                        }
                        if start < buf.len() {
                            if carry.len() + (buf.len() - start) > MAX_SPLIT_LINE_BYTES {
                                return Err(RefineError::InvalidPairs(
                                    "line in BGZF stream exceeds 16 MiB safety cap".into(),
                                ));
                            }
                            carry.extend_from_slice(&buf[start..]);
                        }
                    }

                    if let Some(last_buf) = inflated_batch.last() {
                        last_bgzf_block_empty = last_buf.is_empty();
                    }
                    if let Some(col_spec) = cols
                        && idx < inflated_batch.len()
                    {
                        let parsed: Vec<Option<BlockParseResult>> = inflated_batch[idx..]
                            .par_iter()
                            .map(|buf| {
                                if buf.is_empty() {
                                    None
                                } else {
                                    Some(parse_inflated_block(
                                        buf,
                                        col_spec,
                                        &chrom_to_id,
                                        &chrom_indices,
                                        cfg.min_dist_1d_bp,
                                    ))
                                }
                            })
                            .collect();

                        fold_parsed_blocks(
                            parsed,
                            col_spec,
                            &mut carry,
                            &mut chrom_indices,
                            &mut cis_loops,
                            &mut cached_chr,
                            &mut cached_cid,
                            &mut total_pairs_read,
                            &mut cis_endpoints_matched_1d,
                            &mut cis_pairs_matched_2d,
                            &mut tmp_hits_1d,
                            &mut tmp_hits_2d,
                        )?;
                    }
                }
            }

            if !carry.is_empty() {
                process_header_or_data_line(
                    &carry,
                    &mut cols,
                    &chrom_to_id,
                    &mut chrom_indices,
                    &mut cis_loops,
                    cfg.min_dist_1d_bp,
                    &mut cached_chr,
                    &mut cached_cid,
                    &mut total_pairs_read,
                    &mut cis_endpoints_matched_1d,
                    &mut cis_pairs_matched_2d,
                    &mut tmp_hits_1d,
                    &mut tmp_hits_2d,
                )?;
            }
            if saw_any_bgzf_block && !last_bgzf_block_empty {
                warn!(
                    "BGZF pairs stream ended without the standard 28-byte EOF block; input file may be truncated"
                );
            }
        }
        PairsInput::Stream(mut reader) => {
            let mut line_buf: Vec<u8> = Vec::with_capacity(512);
            loop {
                line_buf.clear();
                let n_read = reader
                    .by_ref()
                    .take((MAX_SPLIT_LINE_BYTES + 1) as u64)
                    .read_until(b'\n', &mut line_buf)?;
                if n_read == 0 {
                    break;
                }
                if line_buf.len() > MAX_SPLIT_LINE_BYTES {
                    return Err(RefineError::InvalidPairs(
                        "line in pairs stream exceeds 16 MiB safety cap".into(),
                    ));
                }
                while line_buf.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
                    line_buf.pop();
                }
                process_header_or_data_line(
                    &line_buf,
                    &mut cols,
                    &chrom_to_id,
                    &mut chrom_indices,
                    &mut cis_loops,
                    cfg.min_dist_1d_bp,
                    &mut cached_chr,
                    &mut cached_cid,
                    &mut total_pairs_read,
                    &mut cis_endpoints_matched_1d,
                    &mut cis_pairs_matched_2d,
                    &mut tmp_hits_1d,
                    &mut tmp_hits_2d,
                )?;
            }
        }
    }

    info!(
        total_pairs_read,
        cis_endpoints_matched_1d,
        cis_pairs_matched_2d,
        cis_loops = cis_loops.len(),
        bgzf_parallel = is_bgzf_parallel,
        "Completed single-pass pairs streaming for loop refinement"
    );

    if total_pairs_read == 0 {
        warn!(
            "Pairs file contained 0 data records; all cis loops will be marked LOW_READS / LOW_COV"
        );
    } else if cis_endpoints_matched_1d == 0 && cis_pairs_matched_2d == 0 {
        warn!(
            total_pairs_read,
            bedpe_chrom = first_bedpe_chrom,
            "Read pairs but matched 0 cis endpoints or 2D loop boxes; check chromosome naming (e.g. 'chr1' vs '1'), coordinate ranges, or 4DN .pairs column layout"
        );
    } else {
        let any_stranded_dist = chrom_indices.iter().flat_map(|ci| &ci.regions).any(|r| {
            r.cov_plus_dist
                .iter()
                .chain(&r.cov_minus_dist)
                .any(|&v| v > 0)
        });
        if !any_stranded_dist {
            warn!(
                "Matched distal pairs have no +/- strand annotations; nuclease cleavage-wall footprinting is disabled (ctcf_score=0, NON_MNASE_NA)"
            );
        }
    }

    // 5a-0. Compute per-loop 4-strand / spatial-dispersion QC before library calibration
    //       so repeat/centromere artifact spikes on unblacklisted BEDPEs cannot distort
    //       `lib_fl_med` or `Auto` protocol detection.
    let loop_qcs: Vec<LoopQcMetrics> = cis_loops
        .par_iter()
        .map(|lp| evaluate_loop_qc(lp, cfg))
        .collect();

    // 5a. Deterministic library-wide flanking background calibration & protocol auto-detection
    //     over deduplicated unique cis anchors (invariant to hub multiplicity and thread count).
    //     Track each unique anchor's highest QC tier across incident loops:
    //       2 = PASS, 1 = LOW_READS (clean, sparse 2D), 0 = QC-flagged artifact.
    //     Prefer `PASS` anchors (`>= 20`), then clean (`PASS | LOW_READS`, `>= 20`) so sparse
    //     2D libraries never fall back to admitting `STRAND_SKEW` / `PILEUP_ARTIFACT` spikes,
    //     and only fall back to all covered anchors when `< 20` clean covered anchors exist.
    let mut raw_anchors: Vec<(usize, usize, u64, u64, u8)> =
        Vec::with_capacity(cis_loops.len() * 2);
    for (lp, qc) in cis_loops.iter().zip(&loop_qcs) {
        let tier = match qc.qc_flag {
            "PASS" => 2u8,
            "LOW_READS" => 1u8,
            _ => 0u8,
        };
        raw_anchors.push((lp.chrom_id, lp.reg1, lp.s1, lp.e1, tier));
        raw_anchors.push((lp.chrom_id, lp.reg2, lp.s2, lp.e2, tier));
    }
    raw_anchors.sort_unstable_by(|a, b| {
        (a.0, a.1, a.2, a.3)
            .cmp(&(b.0, b.1, b.2, b.3))
            .then_with(|| b.4.cmp(&a.4))
    });
    let mut unique_anchors: Vec<(usize, usize, u64, u64, u8)> =
        Vec::with_capacity(raw_anchors.len());
    for item in raw_anchors {
        if let Some(last) = unique_anchors.last_mut()
            && (last.0, last.1, last.2, last.3) == (item.0, item.1, item.2, item.3)
        {
            last.4 = last.4.max(item.4);
            continue;
        }
        unique_anchors.push(item);
    }

    let calib_samples: Vec<AnchorCalibSample> = unique_anchors
        .par_iter()
        .map(|&(cid, ridx, s, e, _)| {
            probe_anchor_for_calibration(&chrom_indices[cid].regions[ridx], s, e, cfg)
        })
        .collect();

    let pass_cov_count = unique_anchors
        .iter()
        .zip(&calib_samples)
        .filter(|(a, s)| a.4 >= 2 && s.r250 >= cfg.min_r250_reads)
        .count();
    let clean_cov_count = unique_anchors
        .iter()
        .zip(&calib_samples)
        .filter(|(a, s)| a.4 >= 1 && s.r250 >= cfg.min_r250_reads)
        .count();
    let min_calib_tier: u8 = if pass_cov_count >= AUTO_PROTOCOL_MIN_ANCHORS {
        2
    } else if clean_cov_count >= AUTO_PROTOCOL_MIN_ANCHORS {
        1
    } else {
        0
    };

    // Calibrate flanking background median strictly over selected covered anchors so
    // uncovered chromosomes/slices in a multi-chrom BEDPE never collapse `lib_fl_med` toward 0!
    let mut fl_vals: Vec<f64> = unique_anchors
        .iter()
        .zip(&calib_samples)
        .filter(|(a, s)| a.4 >= min_calib_tier && s.r250 >= cfg.min_r250_reads)
        .map(|(_, s)| s.flank_bg_bin)
        .collect();
    if fl_vals.is_empty() {
        fl_vals = calib_samples
            .iter()
            .filter(|s| s.flank_bg_bin > 0.0)
            .map(|s| s.flank_bg_bin)
            .collect();
    }
    fl_vals.sort_by(|a, b| a.total_cmp(b));
    let lib_fl_med = sorted_percentile(&fl_vals, 0.5).max(1e-4);

    let resolved_protocol = if cfg.restriction {
        ResolvedProtocol::Intact
    } else {
        match cfg.protocol {
            RefineProtocol::Intact => ResolvedProtocol::Intact,
            RefineProtocol::MicroC => ResolvedProtocol::MicroC,
            RefineProtocol::Auto => {
                let mut z_ins: Vec<f64> = Vec::new();
                let mut z_10s: Vec<f64> = Vec::new();
                let mut z_antis: Vec<f64> = Vec::new();
                for (a, s) in unique_anchors.iter().zip(&calib_samples) {
                    if a.4 >= min_calib_tier && s.r250 >= cfg.min_r250_reads {
                        z_ins.push(s.max_z_in);
                        z_10s.push(s.max_z_10lobe);
                        z_antis.push(s.max_z_10anti);
                    }
                }
                if z_ins.len() < AUTO_PROTOCOL_MIN_ANCHORS {
                    ResolvedProtocol::Dual
                } else {
                    z_ins.sort_by(|a, b| a.total_cmp(b));
                    z_10s.sort_by(|a, b| a.total_cmp(b));
                    z_antis.sort_by(|a, b| a.total_cmp(b));
                    let p90_in = sorted_percentile(&z_ins, 0.90);
                    let p90_z10 = sorted_percentile(&z_10s, 0.90);
                    let p90_anti = sorted_percentile(&z_antis, 0.90);
                    let z_in_norm = p90_in.max(0.0) / (lib_fl_med + 1.0).sqrt();
                    let z10_norm = p90_z10 / (lib_fl_med + 1.0).sqrt();
                    info!(
                        p90_in = format_args!("{p90_in:.3}"),
                        p90_z10 = format_args!("{p90_z10:.3}"),
                        p90_anti = format_args!("{p90_anti:.3}"),
                        z_in_norm = format_args!("{z_in_norm:.3}"),
                        z10_norm = format_args!("{z10_norm:.3}"),
                        "Auto-protocol dipole quantiles"
                    );
                    if p90_z10 > AUTO_PROTOCOL_MICROC_RATIO * p90_in.max(0.0)
                        && p90_anti > 0.60 * p90_in.max(0.0)
                        && z10_norm > AUTO_PROTOCOL_MICROC_MIN_ZNORM
                    {
                        ResolvedProtocol::MicroC
                    } else if z_in_norm < AUTO_PROTOCOL_INTACT_MIN_ZNORM {
                        warn!(
                            z_in_norm = format_args!("{z_in_norm:.3}"),
                            z10_norm = format_args!("{z10_norm:.3}"),
                            min_intact_znorm = AUTO_PROTOCOL_INTACT_MIN_ZNORM,
                            "Low nuclease cleavage-wall dipole signal indicates non-MNase (DNase I or restriction-enzyme) chemistry, missing +/- strand annotations, wrong --pair-pos, or acute genome-wide CTCF depletion; setting ctcf_score=0 and loop_class=NON_MNASE_NA while keeping hybrid 1D×2D summit_bp, inferred_strand extrusion polarity, and four-strand QC active. Pass --protocol intact or --protocol microc explicitly for depleted paired comparisons, or --restriction for 4-cutter Hi-C."
                        );
                        ResolvedProtocol::NonMnase
                    } else {
                        ResolvedProtocol::Intact
                    }
                }
            }
        }
    };

    info!(
        resolved_protocol = resolved_protocol.as_str(),
        lib_fl_med = format_args!("{lib_fl_med:.3}"),
        unique_anchors = unique_anchors.len(),
        pass_cov_anchors = pass_cov_count,
        clean_cov_anchors = clean_cov_count,
        min_calib_tier,
        "Calibrated flanking background and protocol regime"
    );

    // 5b. Refine every cis loop in parallel (bit-deterministic: indexed by `lidx`).
    let refined_cis: Vec<(usize, LoopRefinement)> = cis_loops
        .par_iter()
        .zip(&loop_qcs)
        .map(|(lp, qc)| {
            let ci = &chrom_indices[lp.chrom_id];
            let n_pairs = lp.n_pairs;
            let n_stranded = lp.n_stranded_pairs;

            let mid1 = lp.s1 + (lp.e1 - lp.s1) / 2;
            let mid2 = lp.s2 + (lp.e2 - lp.s2) / 2;
            let is_short_range = mid2.saturating_sub(mid1) < cfg.min_dist_1d_bp;

            let fp1 = refine_single_anchor(
                &ci.regions[lp.reg1],
                lp.s1,
                lp.e1,
                lp.q1_s,
                &lp.hist1,
                n_pairs,
                is_short_range,
                resolved_protocol,
                lib_fl_med,
                cfg,
            );
            let fp2 = refine_single_anchor(
                &ci.regions[lp.reg2],
                lp.s2,
                lp.e2,
                lp.q2_s,
                &lp.hist2,
                n_pairs,
                is_short_range,
                resolved_protocol,
                lib_fl_med,
                cfg,
            );
            let (anchor1, anchor2) = if lp.swapped { (fp2, fp1) } else { (fp1, fp2) };

            let loop_class = if cfg.restriction {
                "RESTRICTION_NA"
            } else if resolved_protocol == ResolvedProtocol::NonMnase {
                "NON_MNASE_NA"
            } else if anchor1.r250_dist < cfg.min_r250_reads
                || anchor2.r250_dist < cfg.min_r250_reads
            {
                "LOW_COV"
            } else {
                let n_ctcf = u8::from(anchor1.ctcf_score >= cfg.ctcf_score_threshold)
                    + u8::from(anchor2.ctcf_score >= cfg.ctcf_score_threshold);
                match n_ctcf {
                    2 => "STRUCTURAL",
                    1 => "HYBRID",
                    _ => "NON_STRUCTURAL",
                }
            };

            (
                lp.orig_idx,
                LoopRefinement {
                    anchor1,
                    anchor2,
                    n_pairs,
                    n_stranded_pairs: n_stranded,
                    strand_counts: lp.strand_counts,
                    strand_chi2_p: qc.strand_chi2_p,
                    same_strand_frac: qc.same_strand_frac,
                    min_iqr_bp: qc.min_iqr_bp,
                    pileup_50bp_frac: qc.pileup_50bp_frac,
                    qc_flag: qc.qc_flag,
                    loop_class,
                },
            )
        })
        .collect();

    // 6. Merge back into original input order (preserving any trans rows cleanly).
    let mut ref_by_orig: Vec<Option<LoopRefinement>> = vec![None; input_loops.len()];
    for (orig_idx, r) in refined_cis {
        ref_by_orig[orig_idx] = Some(r);
    }
    let mut out_loops = Vec::with_capacity(input_loops.len());
    for (lp, r_opt) in input_loops.into_iter().zip(ref_by_orig) {
        let r = r_opt.unwrap_or_else(|| LoopRefinement {
            anchor1: AnchorFootprint::fallback(lp.start1, lp.end1),
            anchor2: AnchorFootprint::fallback(lp.start2, lp.end2),
            n_pairs: 0,
            n_stranded_pairs: 0,
            strand_counts: [0; 4],
            strand_chi2_p: 1.0,
            same_strand_frac: 0.5,
            min_iqr_bp: 0.0,
            pileup_50bp_frac: 0.0,
            qc_flag: "TRANS_SKIPPED",
            loop_class: "TRANS_SKIPPED",
        });
        out_loops.push((lp, r));
    }

    Ok(RefineOutput {
        header_cols,
        loops: out_loops,
        total_pairs_read,
        cis_endpoints_matched_1d,
        cis_pairs_matched_2d,
        resolved_protocol,
        lib_flank_med_bin: lib_fl_med,
    })
}

/// Write refined loops BEDPE preserving all original columns and appending refinement,
/// functional extrusion polarity, structural classification, and QC columns.
pub fn write_refined_bedpe<W: Write>(
    writer: &mut W,
    out: &RefineOutput,
    cfg: &RefineConfig,
) -> std::io::Result<()> {
    write!(writer, "{}", out.header_cols.join("\t"))?;
    writeln!(
        writer,
        "\tsummit1_bp\tsummit2_bp\tfootprint_sharp1\tfootprint_sharp2\tfootprint_peak_ratio1\tfootprint_peak_ratio2\tfootprint_div_z1\tfootprint_div_z2\tfootprint_fwhm1_bp\tfootprint_fwhm2_bp\tn_pairs\tstrand_chi2_p\tsame_strand_frac\tmin_iqr_bp\tpileup_50bp_frac\tqc_flag\tnuc_dipole_z1\tnuc_dipole_z2\tctcf_score1\tctcf_score2\tdist_dir_frac1\tdist_dir_frac2\tdist_dir_z1\tdist_dir_z2\tinferred_strand1\tinferred_strand2\tloop_class"
    )?;

    let hw = cfg.footprint_half_width_bp;
    for (lp, r) in &out.loops {
        let (s1, e1, s2, e2) = if cfg.replace_coords && r.qc_flag != "TRANS_SKIPPED" {
            (
                r.anchor1.summit_bp.saturating_sub(hw),
                r.anchor1.summit_bp.saturating_add(hw),
                r.anchor2.summit_bp.saturating_sub(hw),
                r.anchor2.summit_bp.saturating_add(hw),
            )
        } else {
            (lp.start1, lp.end1, lp.start2, lp.end2)
        };
        write!(
            writer,
            "{}\t{}\t{}\t{}\t{}\t{}",
            lp.chrom1, s1, e1, lp.chrom2, s2, e2
        )?;
        if let Some(ref extra) = lp.extra_cols {
            write!(writer, "\t{extra}")?;
        }
        writeln!(
            writer,
            "\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{:.3e}\t{:.4}\t{:.1}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}",
            r.anchor1.summit_bp,
            r.anchor2.summit_bp,
            r.anchor1.sharp,
            r.anchor2.sharp,
            r.anchor1.peak_ratio,
            r.anchor2.peak_ratio,
            r.anchor1.div_z,
            r.anchor2.div_z,
            r.anchor1.fwhm_bp,
            r.anchor2.fwhm_bp,
            r.n_pairs,
            r.strand_chi2_p,
            r.same_strand_frac,
            r.min_iqr_bp,
            r.pileup_50bp_frac,
            r.qc_flag,
            r.anchor1.nuc_dipole_z,
            r.anchor2.nuc_dipole_z,
            r.anchor1.ctcf_score,
            r.anchor2.ctcf_score,
            r.anchor1.dist_dir_frac,
            r.anchor2.dist_dir_frac,
            r.anchor1.dist_dir_z,
            r.anchor2.dist_dir_z,
            r.anchor1.inferred_strand,
            r.anchor2.inferred_strand,
            r.loop_class,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    #[test]
    fn chi2_df3_sf_matches_known_quantiles() {
        assert!((chi2_df3_sf(0.0) - 1.0).abs() < 1e-12);
        assert!((chi2_df3_sf(-5.0) - 1.0).abs() < 1e-12);
        assert!((chi2_df3_sf(f64::NAN) - 1.0).abs() < 1e-12);
        assert!((chi2_df3_sf(f64::NEG_INFINITY) - 1.0).abs() < 1e-12);
        assert_eq!(chi2_df3_sf(f64::INFINITY), 0.0);
        assert_eq!(chi2_df3_sf(1e308), 0.0);
        assert!((chi2_df3_sf(7.8147279) - 0.05).abs() < 1e-4);
        assert!((chi2_df3_sf(11.3448667) - 0.01).abs() < 1e-4);
        assert!((chi2_df3_sf(16.2662362) - 0.001).abs() < 1e-4);
        assert!(chi2_df3_sf(100.0) < 1e-20 && chi2_df3_sf(100.0) >= 0.0);
    }

    #[test]
    fn synthetic_ctcf_doublet_super_resolves_within_20bp_and_flags_repeat_artifact() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("loops.bedpe");
        let pairs_gz = dir.path().join("contacts.pairs.gz");

        std::fs::write(
            &bedpe,
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\n\
             chr1\t100000\t105000\tchr1\t200000\t205000\tctcf_loop\n\
             chr1\t300000\t305000\tchr1\t400000\t405000\tartifact_loop\n",
        )
        .unwrap();

        let mut gz = GzEncoder::new(File::create(&pairs_gz).unwrap(), Compression::fast());
        writeln!(
            gz,
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2"
        )
        .unwrap();

        for off in (0..5000).step_by(50) {
            writeln!(
                gz,
                "bg1_{off}\tchr1\t{}\tchr1\t{}\t+\t-",
                100_000 + off,
                150_000 + off
            )
            .unwrap();
            writeln!(
                gz,
                "bg2_{off}\tchr1\t{}\tchr1\t{}\t-\t+",
                150_000 + off,
                200_000 + off
            )
            .unwrap();
        }
        let true_a1 = 101_320u64;
        let true_a2 = 203_780u64;
        for k in 0..80u64 {
            let jitter = (k % 5) * 5;
            writeln!(
                gz,
                "c1l_{k}\tchr1\t{}\tchr1\t{}\t-\t+",
                true_a1 - 45 + jitter,
                140_000 + k * 20
            )
            .unwrap();
            writeln!(
                gz,
                "c1r_{k}\tchr1\t{}\tchr1\t{}\t+\t-",
                true_a1 + 25 + jitter,
                145_000 + k * 20
            )
            .unwrap();
            writeln!(
                gz,
                "c2l_{k}\tchr1\t{}\tchr1\t{}\t+\t-",
                160_000 + k * 20,
                true_a2 - 45 + jitter
            )
            .unwrap();
            writeln!(
                gz,
                "c2r_{k}\tchr1\t{}\tchr1\t{}\t-\t+",
                165_000 + k * 20,
                true_a2 + 25 + jitter
            )
            .unwrap();
        }
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];
        for k in 0..40u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            let d1 = ((k * 37) % 700) as i64 - 350;
            let d2 = ((k * 53) % 700) as i64 - 350;
            writeln!(
                gz,
                "lp_{k}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}",
                (true_a1 as i64 + d1) as u64,
                (true_a2 as i64 + d2) as u64
            )
            .unwrap();
        }
        for k in 0..40u64 {
            writeln!(
                gz,
                "art_{k}\tchr1\t{}\tchr1\t{}\t+\t+",
                302_100 + (k % 15),
                402_100 + (k % 15)
            )
            .unwrap();
        }
        gz.finish().unwrap();

        let cfg = RefineConfig::default();
        let out = refine_loops_from_pairs(&bedpe, &pairs_gz, &cfg).unwrap();
        assert_eq!(out.loops.len(), 2);

        let r1 = &out.loops[0].1;
        assert!(
            r1.anchor1.summit_bp.abs_diff(true_a1) <= 20,
            "anchor1 summit {} too far from {true_a1}",
            r1.anchor1.summit_bp
        );
        assert!(
            r1.anchor2.summit_bp.abs_diff(true_a2) <= 20,
            "anchor2 summit {} too far from {true_a2}",
            r1.anchor2.summit_bp
        );
        assert!(r1.anchor1.div_z > 5.0);
        assert!(r1.anchor1.sharp > 1.0);
        assert_eq!(r1.n_pairs, 40);
        assert!((r1.same_strand_frac - 0.5).abs() < 1e-9);
        assert_eq!(r1.qc_flag, "PASS");

        let r2 = &out.loops[1].1;
        assert_eq!(r2.n_pairs, 40);
        assert!((r2.same_strand_frac - 1.0).abs() < 1e-9);
        assert!(r2.strand_chi2_p < 1e-10);
        assert!(r2.pileup_50bp_frac > 0.9);
        assert!(r2.min_iqr_bp < 30.0);
        assert_eq!(r2.qc_flag, "STRAND_AND_PILEUP");

        let mut buf = Vec::new();
        write_refined_bedpe(&mut buf, &out, &cfg).unwrap();
        let txt = String::from_utf8(buf).unwrap();
        assert_eq!(txt.lines().count(), 3);
        assert!(txt.contains("STRAND_AND_PILEUP"));
    }

    #[test]
    fn handles_dot_strands_short_range_loops_unaligned_coords_empty_col7_and_trans() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("edge.bedpe");
        let pairs = dir.path().join("edge.pairs");

        // Row 1: unaligned non-10bp short-range (<10kb) loop with empty 7th column
        // Row 2: trans loop (should be preserved with TRANS_SKIPPED)
        std::fs::write(
            &bedpe,
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\n\
             chr1\t50003\t52007\tchr1\t55003\t57007\t\n\
             chr1\t10000\t15000\tchr2\t20000\t25000\ttrans_1\n",
        )
        .unwrap();

        // Pairs using 4DN `.` unknown strands, separation ~5 kb (< min_dist_1d_bp = 10_000)
        // concentrated around 51_400 <-> 56_600 so 2D loop KDE must localize without left-edge pinning!
        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        for k in 0..30u64 {
            let d1 = ((k * 29) % 500) as i64 - 250;
            let d2 = ((k * 41) % 500) as i64 - 250;
            ptxt.push_str(&format!(
                "r{k}\tchr1\t{}\tchr1\t{}\t.\t.\n",
                (51_400i64 + d1) as u64,
                (56_600i64 + d2) as u64,
            ));
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig::default();
        let out = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();
        assert_eq!(out.loops.len(), 2);

        let r0 = &out.loops[0].1;
        // Must NOT falsely flag STRAND_SKEW on `.` strands, and div_z must be exactly 0.0!
        assert_eq!(r0.n_pairs, 30);
        assert_eq!(r0.n_stranded_pairs, 0);
        assert_eq!(r0.qc_flag, "PASS");
        assert!((r0.same_strand_frac - 0.5).abs() < 1e-12);
        assert_eq!(r0.anchor1.div_z, 0.0);
        // Must localize via 2D KDE near 51_400 and 56_600 (NOT pinned to left edge 50_003 / 55_003!)
        assert!(
            r0.anchor1.summit_bp.abs_diff(51_400) < 200,
            "short-range anchor1 summit {} not near 51_400",
            r0.anchor1.summit_bp
        );
        assert!(
            r0.anchor2.summit_bp.abs_diff(56_600) < 200,
            "short-range anchor2 summit {} not near 56_600",
            r0.anchor2.summit_bp
        );
        assert!(r0.anchor1.summit_bp >= 50_003 && r0.anchor1.summit_bp < 52_007);
        assert!(r0.anchor2.summit_bp >= 55_003 && r0.anchor2.summit_bp < 57_007);

        let r1 = &out.loops[1].1;
        assert_eq!(r1.qc_flag, "TRANS_SKIPPED");
        assert_eq!(r1.anchor1.fwhm_bp, 5_000);
        assert_eq!(r1.anchor2.fwhm_bp, 5_000);

        // Verify empty 7th column does NOT misalign output TSV column counts!
        let mut buf = Vec::new();
        write_refined_bedpe(&mut buf, &out, &cfg).unwrap();
        let txt = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = txt.lines().collect();
        let hdr_cols = lines[0].split('\t').count();
        assert_eq!(lines[1].split('\t').count(), hdr_cols);
        assert_eq!(lines[2].split('\t').count(), hdr_cols);
    }

    #[test]
    fn close_cis_loop_keeps_padded_boxes_disjoint_and_short_range_ignores_stray_distal() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("close.bedpe");
        let pairs = dir.path().join("close.pairs");

        // Loop 1: 2 kb separation (100000..101000 <-> 102000..103000), default pad=1000 would
        // overlap [101000, 102000) without disjoint midpoint clamping at 101500.
        // Loop 2: 5 kb short-range loop (200000..203000 <-> 205000..208000) with a stray distal
        // read at 200200 while the true 2D loop summit sits at 202400 <-> 207400.
        // Loop 3: zero-read loop (must report full width FWHM, never 0, even if min_qc_pairs == 0).
        std::fs::write(
            &bedpe,
            "chr1\t100000\t101000\tchr1\t102000\t103000\n\
             chr1\t200000\t203000\tchr1\t205000\t208000\n\
             chr1\t300000\t305000\tchr1\t400000\t405000\n",
        )
        .unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        // 20 true balanced loop pairs spanning ~720 bp across 100100..100850 <-> 102100..102850
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];
        for k in 0..20u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            ptxt.push_str(&format!(
                "true_{k}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                100_100 + (k % 10) * 80,
                102_100 + (k % 10) * 80
            ));
        }
        // 200 short ~150 bp mononucleosome `+-` reads inside the inter-anchor gap [101100, 101400)
        // and [101600, 101900) — MUST NOT contaminate Loop 1!
        for k in 0..100u64 {
            ptxt.push_str(&format!(
                "mono_l_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                101_100 + k,
                101_250 + k
            ));
            ptxt.push_str(&format!(
                "mono_r_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                101_600 + k,
                101_750 + k
            ));
        }
        // Stray distal background reads near the left edge of Loop 2 anchor1 (200200) and anchor2 (205200)
        for k in 0..3u64 {
            ptxt.push_str(&format!(
                "stray1_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                200_200 + k * 5,
                250_000 + k * 5
            ));
            ptxt.push_str(&format!(
                "stray2_{k}\tchr1\t{}\tchr1\t{}\t+\t-\n",
                205_200 + k * 5,
                260_000 + k * 5
            ));
        }
        // 40 true short-range 2D loop pairs concentrated at 202400 <-> 207400
        for k in 0..40u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            let d1 = ((k * 31) % 300) as i64 - 150;
            let d2 = ((k * 47) % 300) as i64 - 150;
            ptxt.push_str(&format!(
                "sr_{k}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                (202_400i64 + d1) as u64,
                (207_400i64 + d2) as u64
            ));
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig {
            min_qc_pairs: 0, // also verifies min_qc_pairs = 0 guard (clamped to >= 1)
            ..RefineConfig::default()
        };
        let out = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();

        let r0 = &out.loops[0].1;
        assert_eq!(
            r0.n_pairs, 20,
            "mononucleosome reads leaked into close cis loop"
        );
        assert!((r0.same_strand_frac - 0.5).abs() < 1e-9);
        assert_eq!(r0.qc_flag, "PASS");

        let r1 = &out.loops[1].1;
        assert!(
            r1.anchor1.summit_bp.abs_diff(202_400) < 200,
            "short-range anchor1 summit {} stolen by stray distal read",
            r1.anchor1.summit_bp
        );
        assert!(
            r1.anchor2.summit_bp.abs_diff(207_400) < 200,
            "short-range anchor2 summit {} stolen by stray distal read",
            r1.anchor2.summit_bp
        );

        let r2 = &out.loops[2].1;
        assert_eq!(r2.n_pairs, 0);
        assert_eq!(r2.qc_flag, "LOW_READS");
        assert_eq!(r2.anchor1.fwhm_bp, 5_000);
        assert_eq!(r2.anchor2.fwhm_bp, 5_000);
        assert!(!r2.strand_chi2_p.is_nan());
    }

    #[test]
    fn unstranded_4col_no_left_shift_and_ensembl_6col_and_swapped_inputs_and_multimember_bgzf() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Unbounded coordinate rejection (prevents OOM in ChromIndex).
        let huge_bedpe = dir.path().join("huge.bedpe");
        std::fs::write(
            &huge_bedpe,
            "chr1\t999999999900\t999999999999\tchr1\t1000000000100\t1000000000200\n",
        )
        .unwrap();
        let dummy_pairs = dir.path().join("dummy.pairs");
        std::fs::write(&dummy_pairs, "").unwrap();
        assert!(
            refine_loops_from_pairs(&huge_bedpe, &dummy_pairs, &RefineConfig::default()).is_err()
        );

        // 2. Headerless 4-column unstranded `.pairs`: sharp distal peak at 52_500 must NOT
        //    shift left by -60 bp during doublet fine-centering (peak_ratio stays well above 1.0).
        let bedpe4 = dir.path().join("unstranded.bedpe");
        let pairs4 = dir.path().join("unstranded.pairs");
        std::fs::write(&bedpe4, "1\t50000\t55000\t1\t150000\t155000\n").unwrap();
        let mut p4 = String::new();
        for k in 0..80u64 {
            // Symmetric sharp peak centered at 52_500 and 152_500
            let off = (k % 5) as i64 * 10 - 20;
            p4.push_str(&format!(
                "1\t{}\t1\t{}\n",
                (52_500i64 + off) as u64,
                (152_500i64 + off) as u64
            ));
        }
        std::fs::write(&pairs4, p4).unwrap();
        let out4 = refine_loops_from_pairs(&bedpe4, &pairs4, &RefineConfig::default()).unwrap();
        let u0 = &out4.loops[0].1;
        assert_eq!(u0.n_pairs, 80);
        assert_eq!(u0.n_stranded_pairs, 0);
        assert_eq!(u0.anchor1.div_z, 0.0);
        assert!(
            u0.anchor1.peak_ratio > 1.8,
            "unstranded peak_ratio {} dropped (likely -60 bp doublet shift)",
            u0.anchor1.peak_ratio
        );
        assert!(u0.anchor1.summit_bp.abs_diff(52_500) <= 20);

        // 3. Unsorted cis `.pairs` (pos1 > pos2), reverse-ordered BEDPE anchors (start1 > start2),
        //    near-zero anchor with --replace-coords clamping, headerless 6-col Ensembl chrom `1`,
        //    concatenated multi-member gzip (BGZF), and 1-thread vs 4-thread bit-determinism.
        let bedpe_sw = dir.path().join("swapped.bedpe");
        let pairs_bgz = dir.path().join("multi.pairs.gz");
        // Row 0: reverse-ordered anchors (200000..205000 <-> 100000..105000)
        // Row 1: near-0 anchor (0..2000 <-> 50000..52000) to test saturating_sub on --replace-coords
        // Row 2: trans row preserved verbatim under --replace-coords
        std::fs::write(
            &bedpe_sw,
            "1\t200000\t205000\t1\t100000\t105000\trev_cis\n\
             1\t0\t2000\t1\t50000\t52000\tnear_zero\n\
             1\t10000\t15000\t2\t20000\t25000\ttrans_keep\n",
        )
        .unwrap();

        // Build concatenated 2-member gzip (BGZF-style) with headerless 6-column Ensembl lines
        // where pos1 > pos2 on cis pairs (verifying s1/s2 swap together with p1/p2).
        let mut raw_gz = Vec::new();
        {
            let mut m1 = GzEncoder::new(&mut raw_gz, Compression::fast());
            // CTCF doublet at 101_400 and 203_600 written with pos1 > pos2 (swapped order!)
            for k in 0..40u64 {
                let jitter = (k % 3) * 5;
                // Left wall of 101_400 has `-` strand; written as (pos1=150_000 +, pos2=101_360 -)
                writeln!(m1, "1\t{}\t1\t{}\t+\t-", 150_000 + k * 10, 101_360 + jitter).unwrap();
                // Right wall of 101_400 has `+` strand; written as (pos1=155_000 -, pos2=101_430 +)
                writeln!(m1, "1\t{}\t1\t{}\t-\t+", 155_000 + k * 10, 101_430 + jitter).unwrap();
                // Left wall of 203_600 has `-` strand; written as (pos1=203_560 -, pos2=160_000 +)
                writeln!(m1, "1\t{}\t1\t{}\t-\t+", 203_560 + jitter, 160_000 + k * 10).unwrap();
                // Right wall of 203_600 has `+` strand; written as (pos1=203_630 +, pos2=165_000 -)
                writeln!(m1, "1\t{}\t1\t{}\t+\t-", 203_630 + jitter, 165_000 + k * 10).unwrap();
            }
            m1.finish().unwrap();
        }
        {
            let mut m2 = GzEncoder::new(&mut raw_gz, Compression::fast());
            // 20 loop pairs between 203_600 and 101_400 spanning ~675 bp, written in pos1 > pos2
            // order, all `+-` after swapping (which means written as `-+` when pos1 > pos2!).
            for k in 0..20u64 {
                let off = (k % 10) * 75;
                writeln!(m2, "1\t{}\t1\t{}\t-\t+", 203_250 + off, 101_050 + off).unwrap();
            }
            // Near-zero peak at bp 30 <-> 51_000
            for k in 0..10u64 {
                writeln!(m2, "1\t{}\t1\t{}\t+\t-", 51_000 + k * 20, 20 + (k % 3) * 5).unwrap();
            }
            m2.finish().unwrap();
        }
        std::fs::write(&pairs_bgz, raw_gz).unwrap();

        let cfg_rc = RefineConfig {
            replace_coords: true,
            footprint_half_width_bp: 100,
            ..RefineConfig::default()
        };
        let out_a = refine_loops_from_pairs(&bedpe_sw, &pairs_bgz, &cfg_rc).unwrap();
        // Verify bit-determinism across explicit 1-thread vs 4-thread Rayon pools.
        let out_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe_sw, &pairs_bgz, &cfg_rc).unwrap());
        let out_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe_sw, &pairs_bgz, &cfg_rc).unwrap());

        let mut txt_1 = Vec::new();
        let mut txt_4 = Vec::new();
        write_refined_bedpe(&mut txt_1, &out_1, &cfg_rc).unwrap();
        write_refined_bedpe(&mut txt_4, &out_4, &cfg_rc).unwrap();
        assert_eq!(
            txt_1, txt_4,
            "1-thread and 4-thread outputs must be bit-identical"
        );

        // Row 0 had reversed BEDPE anchors (200k..205k, 100k..105k), so anchor1 must be ~203_600
        // and anchor2 must be ~101_400; both must have strong positive div_z after (p1,p2)/(s1,s2) swap!
        let sw0 = &out_a.loops[0].1;
        assert!(sw0.anchor1.summit_bp.abs_diff(203_600) <= 30);
        assert!(sw0.anchor2.summit_bp.abs_diff(101_400) <= 30);
        assert!(
            sw0.anchor1.div_z > 4.0,
            "div_z1={} after pos1>pos2 swap",
            sw0.anchor1.div_z
        );
        assert!(
            sw0.anchor2.div_z > 4.0,
            "div_z2={} after pos1>pos2 swap",
            sw0.anchor2.div_z
        );
        // Written as pos1>pos2 `-+`, which swaps to `+-` (index 1)!
        assert_eq!(sw0.strand_counts, [0, 20, 0, 0]);
        assert_eq!(sw0.qc_flag, "STRAND_SKEW");

        // Check --replace-coords clamping near 0 and preserving TRANS_SKIPPED coordinates verbatim.
        let rendered = String::from_utf8(txt_1).unwrap();
        let lines: Vec<&str> = rendered.lines().collect();
        let near0_cols: Vec<&str> = lines[2].split('\t').collect();
        assert_eq!(near0_cols[1], "0");
        assert!(near0_cols[2].parse::<u64>().unwrap() > 0);
        let trans_cols: Vec<&str> = lines[3].split('\t').collect();
        assert_eq!(
            &trans_cols[0..6],
            &["1", "10000", "15000", "2", "20000", "25000"]
        );
        assert_eq!(*trans_cols.last().unwrap(), "TRANS_SKIPPED");
    }

    #[test]
    fn microc_dipole_autodetect_and_summit_snapping_and_junction_sign() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("microc.bedpe");
        let pairs_5p = dir.path().join("microc_5p.pairs");
        let pairs_junc = dir.path().join("microc_junc.pairs");

        // 12 cis loops = 24 unique high-coverage anchors (>= 20 threshold for Auto protocol detection).
        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\n");
        for i in 0..12u64 {
            let base = 100_000 + i * 200_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\n",
                base,
                base + 5_000,
                base + 80_000,
                base + 85_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let mut p5 = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut pj = p5.clone();

        // Plant textbook mononucleosome Micro-C 10-lobe phase-locked strand dipole around true CTCF
        // centers (`base + 2500` and `base + 82500`), PLUS make the -1 nucleosome slightly taller
        // so the 150 bp smooth peak is pulled ~170 bp off-center while the 10-lobe dipole sits at 0 bp!
        let mut rid = 0u64;
        for i in 0..12u64 {
            let base = 100_000 + i * 200_000;
            let c1 = base + 2_500;
            let c2 = base + 82_500;
            // Uniform mononucleosome flanking background across [base-2000..base+7000] and [base+78000..base+87000]
            for off in (-1800i64..=1800).step_by(40) {
                for &ctr in &[c1, c2] {
                    let pos = (ctr as i64 + off) as u64;
                    let partner = if ctr == c1 {
                        pos + 50_000
                    } else {
                        pos - 50_000
                    };
                    let (a, b) = if pos < partner {
                        (pos, partner)
                    } else {
                        (partner, pos)
                    };
                    rid += 1;
                    p5.push_str(&format!("bg{rid}\tchr1\t{a}\tchr1\t{b}\t+\t-\n"));
                    pj.push_str(&format!("bg{rid}\tchr1\t{a}\tchr1\t{b}\t-\t+\n"));
                }
            }
            // 10-lobe phase-locked Micro-C CTCF array:
            //   ±2 nucleosomes: -370(+), -270(-), +270(+), +370(-)
            //   ±1 nucleosomes: -200(+), -90(-),  +90(+),  +200(-)
            //   central 80 bp sub-nucleosomal CTCF particle: -25(+), +25(-)
            // Extra reads at -200 bp pull the smooth σ=150 peak ~150-180 bp left of true center
            // while the 10-lobe matched filter snaps back within <= 20 bp of the exact center!
            let lobes: &[(i64, char, char, u64)] = &[
                (-370, '+', '-', 18),
                (-270, '-', '+', 18),
                (-200, '+', '-', 45),
                (-90, '-', '+', 30),
                (-25, '+', '-', 24),
                (25, '-', '+', 24),
                (90, '+', '-', 28),
                (200, '-', '+', 28),
                (270, '+', '-', 18),
                (370, '-', '+', 18),
            ];
            for &(off, st5, stj, reps) in lobes {
                for r in 0..reps {
                    let jitter = (r % 5) as i64 * 5;
                    // Anchor 1: partners strictly to the RIGHT (+40 kb) -> inferred_strand1 == "+"
                    let pos1 = (c1 as i64 + off + jitter) as u64;
                    let partner1 = c1 + 40_000 + r * 10;
                    rid += 1;
                    p5.push_str(&format!(
                        "m{rid}\tchr1\t{pos1}\tchr1\t{partner1}\t{st5}\t-\n"
                    ));
                    pj.push_str(&format!(
                        "m{rid}\tchr1\t{pos1}\tchr1\t{partner1}\t{stj}\t+\n"
                    ));

                    // Anchor 2: partners strictly to the LEFT (-40 kb) -> inferred_strand2 == "-"
                    let pos2 = (c2 as i64 + off + jitter) as u64;
                    let partner2 = c2 - 40_000 - r * 10;
                    rid += 1;
                    p5.push_str(&format!(
                        "m{rid}\tchr1\t{partner2}\tchr1\t{pos2}\t+\t{st5}\n"
                    ));
                    pj.push_str(&format!(
                        "m{rid}\tchr1\t{partner2}\tchr1\t{pos2}\t-\t{stj}\n"
                    ));
                }
            }
        }
        std::fs::write(&pairs_5p, p5).unwrap();
        std::fs::write(&pairs_junc, pj).unwrap();

        // 1. Auto mode on 5' Micro-C must detect MicroC, snap summit_bp within <= 25 bp of true
        //    center (despite off-center -190 bp smooth peak!), classify STRUCTURAL, and infer +/- strands.
        let cfg_auto = RefineConfig::default();
        let out_5p = refine_loops_from_pairs(&bedpe, &pairs_5p, &cfg_auto).unwrap();
        assert_eq!(out_5p.resolved_protocol, ResolvedProtocol::MicroC);
        let r0 = &out_5p.loops[0].1;
        assert!(
            r0.anchor1.summit_bp.abs_diff(102_500) <= 25,
            "Micro-C 10-lobe summit {} did not snap to 102_500",
            r0.anchor1.summit_bp
        );
        assert!(
            r0.anchor2.summit_bp.abs_diff(182_500) <= 25,
            "Micro-C 10-lobe summit {} did not snap to 182_500",
            r0.anchor2.summit_bp
        );
        assert!(r0.anchor1.nuc_dipole_z > 5.0);
        assert_eq!(r0.anchor1.inferred_strand, "+");
        assert_eq!(r0.anchor2.inferred_strand, "-");
        assert!(r0.anchor1.dist_dir_frac > 0.75);
        assert!(r0.anchor2.dist_dir_frac < 0.25);
        assert_eq!(r0.loop_class, "STRUCTURAL");

        // 2. Junction-encoded pairs under FivePrime invert the dipole (negative), while
        //    --pair-pos junction recovers identical positive nuc_dipole_z and MicroC auto-detection!
        let cfg_junc = RefineConfig {
            pair_pos: PairPosConvention::Junction,
            ..RefineConfig::default()
        };
        let out_junc = refine_loops_from_pairs(&bedpe, &pairs_junc, &cfg_junc).unwrap();
        assert_eq!(out_junc.resolved_protocol, ResolvedProtocol::MicroC);
        let rj0 = &out_junc.loops[0].1;
        assert!(
            (rj0.anchor1.nuc_dipole_z - r0.anchor1.nuc_dipole_z).abs() < 1e-6,
            "junction mode dipole {} != 5prime dipole {}",
            rj0.anchor1.nuc_dipole_z,
            r0.anchor1.nuc_dipole_z
        );
        assert_eq!(rj0.anchor1.summit_bp, r0.anchor1.summit_bp);
        assert_eq!(rj0.loop_class, "STRUCTURAL");

        // Confirm wrong convention (FivePrime on junction data) shifts summit_bp off-center by
        // ~half a nucleosome (> 60 bp) instead of snapping to the true CTCF center 102_500!
        let out_wrong = refine_loops_from_pairs(
            &bedpe,
            &pairs_junc,
            &RefineConfig {
                protocol: RefineProtocol::MicroC,
                ..RefineConfig::default()
            },
        )
        .unwrap();
        assert!(
            out_wrong.loops[0].1.anchor1.summit_bp.abs_diff(102_500) > 60,
            "wrong FivePrime convention on junction data unexpectedly stayed at {}",
            out_wrong.loops[0].1.anchor1.summit_bp
        );
    }

    #[test]
    fn intact_autodetect_structural_hybrid_nonstructural_lowcov_and_restriction_mode() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("classes.bedpe");
        let pairs = dir.path().join("classes.pairs");

        // 13 loops:
        //   0..10: 10 intact-Hi-C CTCF-CTCF structural loops (20 high-coverage anchors -> Auto = Intact)
        //   10   : HYBRID loop (anchor1 sharp CTCF, anchor2 broad flat non-CTCF enhancer)
        //   11   : NON_STRUCTURAL loop (both anchors broad flat non-CTCF)
        //   12   : LOW_COV loop (only 10 distal reads < 30 min_r250_reads)
        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..13u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tloop_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;

        fn add_ctcf_intact(ptxt: &mut String, rid: &mut u64, ctr: u64, partner_right: bool) {
            // Light background over ±1800 bp
            for off in (-1800i64..=1800).step_by(120) {
                let pos = (ctr as i64 + off) as u64;
                let other = if partner_right {
                    pos + 50_000
                } else {
                    pos - 50_000
                };
                let (a, b) = if pos < other {
                    (pos, other)
                } else {
                    (other, pos)
                };
                *rid += 1;
                ptxt.push_str(&format!("b{rid}\tchr1\t{a}\tchr1\t{b}\t+\t-\n"));
            }
            // Sharp inner (-40 bp `-`, +40 bp `+`) cut walls
            for k in 0..50u64 {
                let jitter = (k % 5) as i64 * 5;
                let pl = (ctr as i64 - 45 + jitter) as u64;
                let pr = (ctr as i64 + 25 + jitter) as u64;
                let ol = if partner_right {
                    pl + 60_000 + k * 10
                } else {
                    pl - 60_000 - k * 10
                };
                let or = if partner_right {
                    pr + 62_000 + k * 10
                } else {
                    pr - 62_000 - k * 10
                };
                *rid += 1;
                if partner_right {
                    ptxt.push_str(&format!("c{rid}\tchr1\t{pl}\tchr1\t{ol}\t-\t+\n"));
                    *rid += 1;
                    ptxt.push_str(&format!("c{rid}\tchr1\t{pr}\tchr1\t{or}\t+\t-\n"));
                } else {
                    ptxt.push_str(&format!("c{rid}\tchr1\t{ol}\tchr1\t{pl}\t+\t-\n"));
                    *rid += 1;
                    ptxt.push_str(&format!("c{rid}\tchr1\t{or}\tchr1\t{pr}\t-\t+\n"));
                }
            }
        }

        fn add_flat_nonctcf(ptxt: &mut String, rid: &mut u64, ctr: u64) {
            // Flat uniform distal coverage (~60 reads in ±250 bp, symmetric left/right partners, balanced strands)
            for (idx, off) in (-1800i64..=1800).step_by(15).enumerate() {
                let pos = (ctr as i64 + off) as u64;
                let go_right = idx.is_multiple_of(2);
                let st = if (idx % 4) < 2 { '+' } else { '-' };
                let other = if go_right { pos + 50_000 } else { pos - 50_000 };
                let (a, b, s1, s2) = if pos < other {
                    (pos, other, st, '-')
                } else {
                    (other, pos, '+', st)
                };
                *rid += 1;
                ptxt.push_str(&format!("f{rid}\tchr1\t{a}\tchr1\t{b}\t{s1}\t{s2}\n"));
            }
        }

        for i in 0..10u64 {
            let base = 100_000 + i * 300_000;
            add_ctcf_intact(&mut ptxt, &mut rid, base + 2_500, true);
            add_ctcf_intact(&mut ptxt, &mut rid, base + 102_500, false);
        }
        // Loop 10: HYBRID
        let b10 = 100_000 + 10 * 300_000;
        add_ctcf_intact(&mut ptxt, &mut rid, b10 + 2_500, true);
        add_flat_nonctcf(&mut ptxt, &mut rid, b10 + 102_500);
        // Loop 11: NON_STRUCTURAL (also add a tight 20 bp 4-strand-balanced cut-site pileup for --restriction test!)
        let b11 = 100_000 + 11 * 300_000;
        add_flat_nonctcf(&mut ptxt, &mut rid, b11 + 2_500);
        add_flat_nonctcf(&mut ptxt, &mut rid, b11 + 102_500);
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];
        for k in 0..40u64 {
            let (s1, s2) = strands[(k % 4) as usize];
            rid += 1;
            ptxt.push_str(&format!(
                "cut{rid}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                b11 + 2_500 + (k % 10),
                b11 + 102_500 + (k % 10)
            ));
        }
        // Loop 12: LOW_COV (only 8 distal reads) + skewed strands (`++`) to verify --restriction still flags STRAND_SKEW!
        let b12 = 100_000 + 12 * 300_000;
        for k in 0..8u64 {
            rid += 1;
            ptxt.push_str(&format!(
                "lc{rid}\tchr1\t{}\tchr1\t{}\t+\t+\n",
                b12 + 2_500 + k * 20,
                b12 + 102_500 + k * 20
            ));
        }
        std::fs::write(&pairs, ptxt).unwrap();

        // Standard Auto mode: must resolve to Intact and classify all 4 classes accurately.
        let cfg = RefineConfig::default();
        let out_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap());
        let out_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap());

        let mut b1 = Vec::new();
        let mut b4 = Vec::new();
        write_refined_bedpe(&mut b1, &out_1, &cfg).unwrap();
        write_refined_bedpe(&mut b4, &out_4, &cfg).unwrap();
        assert_eq!(
            b1, b4,
            "refine output must be bit-identical across -t 1 and -t 4"
        );

        assert_eq!(out_1.resolved_protocol, ResolvedProtocol::Intact);
        assert_eq!(out_1.loops[0].1.loop_class, "STRUCTURAL");
        assert_eq!(out_1.loops[0].1.anchor1.inferred_strand, "+");
        assert_eq!(out_1.loops[0].1.anchor2.inferred_strand, "-");
        assert_eq!(out_1.loops[10].1.loop_class, "HYBRID");
        assert_eq!(out_1.loops[10].1.anchor1.inferred_strand, "+");
        assert_eq!(out_1.loops[10].1.anchor2.inferred_strand, ".");
        assert_eq!(out_1.loops[11].1.loop_class, "NON_STRUCTURAL");
        assert_eq!(out_1.loops[11].1.qc_flag, "PILEUP_ARTIFACT");
        assert_eq!(out_1.loops[12].1.loop_class, "LOW_COV");
        assert_eq!(out_1.loops[12].1.qc_flag, "STRAND_AND_PILEUP");

        // Restriction mode: disables cut-site PILEUP_ARTIFACT on loop 11 (PILEUP_ARTIFACT -> PASS)
        // and loop 12 (STRAND_AND_PILEUP -> STRAND_SKEW), preserves functional extrusion polarity
        // on loop 0, and sets RESTRICTION_NA everywhere.
        let cfg_r = RefineConfig {
            restriction: true,
            ..RefineConfig::default()
        };
        let out_r = refine_loops_from_pairs(&bedpe, &pairs, &cfg_r).unwrap();
        assert_eq!(out_r.loops[0].1.loop_class, "RESTRICTION_NA");
        assert_eq!(out_r.loops[0].1.anchor1.inferred_strand, "+");
        assert_eq!(out_r.loops[0].1.anchor2.inferred_strand, "-");
        assert_eq!(out_r.loops[0].1.anchor1.ctcf_score, 0.0);
        assert_eq!(out_r.loops[11].1.qc_flag, "PASS");
        assert_eq!(out_r.loops[11].1.loop_class, "RESTRICTION_NA");
        assert_eq!(out_r.loops[12].1.qc_flag, "STRAND_SKEW");
        assert_eq!(out_r.loops[12].1.loop_class, "RESTRICTION_NA");
    }

    #[test]
    fn pass_only_calibration_ignores_high_cov_repeat_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe_clean = dir.path().join("clean.bedpe");
        let bedpe_contam = dir.path().join("contam.bedpe");
        let pairs_clean = dir.path().join("clean.pairs");
        let pairs_contam = dir.path().join("contam.pairs");

        // 10 genuine `PASS` euchromatin loops (20 unique covered `PASS` anchors -> `min_calib_tier = 2`)
        let mut b_clean = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..10u64 {
            let base = 100_000 + i * 300_000;
            b_clean.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tpass_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        // Plus 15 unblacklisted centromere/repeat artifact loops with 30x inflated background
        let mut b_contam = b_clean.clone();
        for i in 0..15u64 {
            let base = 5_000_000 + i * 300_000;
            b_contam.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tcent_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe_clean, &b_clean).unwrap();
        std::fs::write(&bedpe_contam, &b_contam).unwrap();

        let mut p_clean = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];

        for i in 0..10u64 {
            let base = 100_000 + i * 300_000;
            let c1 = base + 2_500;
            let c2 = base + 102_500;
            // Light euchromatic flanking background + intact CTCF cut walls at both anchors
            for &ctr in &[c1, c2] {
                for off in (-1800i64..=1800).step_by(90) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    p_clean.push_str(&format!(
                        "bg{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 45_000
                    ));
                }
                for k in 0..35u64 {
                    let j = (k % 5) as i64 * 4;
                    let pl = (ctr as i64 - 45 + j) as u64;
                    let pr = (ctr as i64 + 25 + j) as u64;
                    rid += 1;
                    p_clean.push_str(&format!(
                        "w{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                        pl + 55_000
                    ));
                    rid += 1;
                    p_clean.push_str(&format!(
                        "w{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                        pr + 57_000
                    ));
                }
            }
            // 20 well-dispersed, 4-strand-balanced 2D loop pairs so qc_flag == "PASS"
            for k in 0..20u64 {
                let (s1, s2) = strands[(k % 4) as usize];
                let d = (k % 10) * 80;
                rid += 1;
                p_clean.push_str(&format!(
                    "lp{rid}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                    c1 - 360 + d,
                    c2 - 360 + d
                ));
            }
        }
        std::fs::write(&pairs_clean, &p_clean).unwrap();

        let mut p_contam = p_clean;
        for i in 0..15u64 {
            let base = 5_000_000 + i * 300_000;
            let c1 = base + 2_500;
            let c2 = base + 102_500;
            // 30x inflated repeat flanking coverage + tight 10 bp same-strand pileup -> STRAND_AND_PILEUP
            for &ctr in &[c1, c2] {
                for off in (-1800i64..=1800).step_by(3) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    p_contam.push_str(&format!(
                        "rep{rid}\tchr1\t{pos}\tchr1\t{}\t+\t+\n",
                        pos + 45_000
                    ));
                }
            }
            for k in 0..60u64 {
                rid += 1;
                p_contam.push_str(&format!(
                    "art{rid}\tchr1\t{}\tchr1\t{}\t+\t+\n",
                    c1 + (k % 10),
                    c2 + (k % 10)
                ));
            }
        }
        std::fs::write(&pairs_contam, &p_contam).unwrap();

        let cfg = RefineConfig::default();
        let out_clean = refine_loops_from_pairs(&bedpe_clean, &pairs_clean, &cfg).unwrap();
        let out_contam = refine_loops_from_pairs(&bedpe_contam, &pairs_contam, &cfg).unwrap();

        assert_eq!(out_clean.resolved_protocol, ResolvedProtocol::Intact);
        assert_eq!(out_contam.resolved_protocol, ResolvedProtocol::Intact);
        assert!(
            (out_clean.lib_flank_med_bin - out_contam.lib_flank_med_bin).abs() < 1e-12,
            "artifact loops shifted lib_flank_med_bin from {} to {}",
            out_clean.lib_flank_med_bin,
            out_contam.lib_flank_med_bin
        );
        for i in 0..10 {
            assert_eq!(out_contam.loops[i].1.qc_flag, "PASS");
            assert!(
                (out_clean.loops[i].1.anchor1.ctcf_score
                    - out_contam.loops[i].1.anchor1.ctcf_score)
                    .abs()
                    < 1e-12
            );
            assert_eq!(
                out_clean.loops[i].1.loop_class,
                out_contam.loops[i].1.loop_class
            );
        }
        for (_, r) in &out_contam.loops[10..25] {
            assert_ne!(r.qc_flag, "PASS");
        }
    }

    /// Encode `payload` into one spec-compliant RFC 1952 + BGZF compressed block (`BC` subfield).
    fn append_bgzf_block(out: &mut Vec<u8>, payload: &[u8]) {
        use flate2::Crc;
        use flate2::write::DeflateEncoder;

        let mut def = DeflateEncoder::new(Vec::new(), Compression::fast());
        def.write_all(payload).unwrap();
        let cdata = def.finish().unwrap();

        let mut crc = Crc::new();
        crc.update(payload);
        let crc32 = crc.sum();
        let isize_val = payload.len() as u32;

        // 12 (gzip hdr + XLEN) + 6 (BC subfield) + cdata.len() + 8 (CRC32 + ISIZE)
        let total_len = 18 + cdata.len() + 8;
        let bsize = (total_len - 1) as u16;
        // RFC 1952 header with FLG = FEXTRA (0x04), OS = 255, XLEN = 6
        out.extend_from_slice(&[
            0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 0xff, 0x06, 0x00, b'B', b'C', 0x02, 0x00,
        ]);
        out.extend_from_slice(&bsize.to_le_bytes());
        out.extend_from_slice(&cdata);
        out.extend_from_slice(&crc32.to_le_bytes());
        out.extend_from_slice(&isize_val.to_le_bytes());
    }

    #[test]
    fn parallel_bgzf_matches_plain_and_gz_across_split_lines_eof_markers_and_threads() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("bgzf.bedpe");
        let pairs_plain = dir.path().join("test.pairs");
        let pairs_gz = dir.path().join("test.plain.pairs.gz");
        let pairs_bgzf = dir.path().join("test.bgzf.pairs.gz");
        let pairs_bad_crc = dir.path().join("test.badcrc.bgzf.gz");

        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tbg_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        // Build > 2500 pairs spanning many blocks (including a final line with no trailing '\n').
        let mut ptxt = String::from(
            "## pairs format v1.0\n#chromsize: chr1 248956422\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let strands = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")];
        let mut rid = 0u64;
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            let c1 = base + 2_500;
            let c2 = base + 102_500;
            for &ctr in &[c1, c2] {
                for off in (-1800i64..=1800).step_by(60) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "bg{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 50_000
                    ));
                }
                for k in 0..45u64 {
                    let j = (k % 5) as i64 * 4;
                    let pl = (ctr as i64 - 45 + j) as u64;
                    let pr = (ctr as i64 + 25 + j) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "w{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                        pl + 60_000
                    ));
                    rid += 1;
                    ptxt.push_str(&format!(
                        "w{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                        pr + 62_000
                    ));
                }
            }
            for k in 0..24u64 {
                let (s1, s2) = strands[(k % 4) as usize];
                let d = (k % 12) * 70;
                rid += 1;
                ptxt.push_str(&format!(
                    "lp{rid}\tchr1\t{}\tchr1\t{}\t{s1}\t{s2}\n",
                    c1 - 350 + d,
                    c2 - 350 + d
                ));
            }
        }
        // Final line intentionally without trailing '\n'
        ptxt.push_str("final_no_nl\tchr1\t102480\tchr1\t202480\t+\t-");
        let raw_bytes = ptxt.as_bytes();
        std::fs::write(&pairs_plain, raw_bytes).unwrap();

        // Standard non-BGZF multi-member `.gz` (no FEXTRA BC subfield)
        let mut gz_bytes = Vec::new();
        {
            let mid = raw_bytes.len() / 2;
            let mut e1 = GzEncoder::new(&mut gz_bytes, Compression::fast());
            e1.write_all(&raw_bytes[..mid]).unwrap();
            e1.finish().unwrap();
            let mut e2 = GzEncoder::new(&mut gz_bytes, Compression::fast());
            e2.write_all(&raw_bytes[mid..]).unwrap();
            e2.finish().unwrap();
        }
        assert!(!is_bgzf_header_prefix(&gz_bytes[..18]));
        std::fs::write(&pairs_gz, &gz_bytes).unwrap();

        // Multi-block BGZF intentionally slicing at awkward offsets:
        // - splits `#columns:` header across Block 0 & Block 1 (offset 62)
        // - splits a single data line across 3 consecutive blocks (no '\n' in middle block!)
        // - inserts an embedded 28-byte 0-byte BGZF EOF marker mid-stream (concatenated BGZF!)
        // - uses tiny ~400-byte chunks to produce > 200 BGZF blocks (> BGZF_BATCH_BLOCKS = 128!)
        let mut bgzf_bytes = Vec::new();
        // Block 0: splits right inside `#columns: readID chr1 ...`
        append_bgzf_block(&mut bgzf_bytes, &raw_bytes[0..62]);
        let mut pos = 62usize;
        // Block 1: rest of header + a few lines + partial line
        append_bgzf_block(&mut bgzf_bytes, &raw_bytes[pos..pos + 170]);
        pos += 170;
        // Block 2 & 3: 5-byte chunks guaranteeing a single line spans 3 blocks with NO '\n' in Block 2!
        append_bgzf_block(&mut bgzf_bytes, &raw_bytes[pos..pos + 5]);
        pos += 5;
        append_bgzf_block(&mut bgzf_bytes, &raw_bytes[pos..pos + 5]);
        pos += 5;
        // Embedded 0-byte BGZF EOF marker mid-stream (must be skipped, NOT stop reading!)
        append_bgzf_block(&mut bgzf_bytes, &[]);
        // Remaining bytes in odd-sized 397-byte blocks (> 250 blocks -> exercises multi-batch loop!)
        let mut blk_idx = 0usize;
        while pos < raw_bytes.len() {
            let end = (pos + 397).min(raw_bytes.len());
            append_bgzf_block(&mut bgzf_bytes, &raw_bytes[pos..end]);
            pos = end;
            blk_idx += 1;
            if blk_idx == 135 {
                // Second embedded 0-byte EOF marker inside batch 2!
                append_bgzf_block(&mut bgzf_bytes, &[]);
            }
        }
        // Standard trailing 28-byte BGZF EOF block
        append_bgzf_block(&mut bgzf_bytes, &[]);
        assert!(is_bgzf_header_prefix(&bgzf_bytes[..18]));
        std::fs::write(&pairs_bgzf, &bgzf_bytes).unwrap();

        // Corrupt CRC32 in the second block -> must return Err!
        let mut bad_bytes = bgzf_bytes.clone();
        let last_crc_idx = bad_bytes.len() - 28 - 8;
        bad_bytes[last_crc_idx] ^= 0xff;
        std::fs::write(&pairs_bad_crc, &bad_bytes).unwrap();

        let cfg = RefineConfig::default();
        let out_plain = refine_loops_from_pairs(&bedpe, &pairs_plain, &cfg).unwrap();
        let out_gz = refine_loops_from_pairs(&bedpe, &pairs_gz, &cfg).unwrap();
        let out_bgzf_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe, &pairs_bgzf, &cfg).unwrap());
        let out_bgzf_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| refine_loops_from_pairs(&bedpe, &pairs_bgzf, &cfg).unwrap());

        assert_eq!(out_plain.total_pairs_read, out_bgzf_4.total_pairs_read);
        assert_eq!(
            out_plain.cis_endpoints_matched_1d,
            out_bgzf_4.cis_endpoints_matched_1d
        );
        assert_eq!(
            out_plain.cis_pairs_matched_2d,
            out_bgzf_4.cis_pairs_matched_2d
        );

        let mut s_plain = Vec::new();
        let mut s_gz = Vec::new();
        let mut s_b1 = Vec::new();
        let mut s_b4 = Vec::new();
        write_refined_bedpe(&mut s_plain, &out_plain, &cfg).unwrap();
        write_refined_bedpe(&mut s_gz, &out_gz, &cfg).unwrap();
        write_refined_bedpe(&mut s_b1, &out_bgzf_1, &cfg).unwrap();
        write_refined_bedpe(&mut s_b4, &out_bgzf_4, &cfg).unwrap();
        assert_eq!(
            s_plain, s_gz,
            "non-BGZF .gz must match uncompressed .pairs byte-for-byte"
        );
        assert_eq!(
            s_plain, s_b1,
            "BGZF -t 1 must match uncompressed .pairs byte-for-byte"
        );
        assert_eq!(
            s_b1, s_b4,
            "BGZF -t 1 and -t 4 must be byte-for-byte identical"
        );

        // Corrupt CRC32 must fail cleanly.
        assert!(refine_loops_from_pairs(&bedpe, &pairs_bad_crc, &cfg).is_err());
    }

    #[test]
    fn low_reads_clean_calibration_excludes_artifacts_and_microc_div_z_uses_final_summit() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe_sparse = dir.path().join("sparse.bedpe");
        let bedpe_contam = dir.path().join("sparse_contam.bedpe");
        let pairs_sparse = dir.path().join("sparse.pairs");
        let pairs_contam = dir.path().join("sparse_contam.pairs");

        // 10 sparse-2D (`LOW_READS`, 0 2D pairs, >= 30 1D distal reads) euchromatic loops
        // + 15 high-coverage repeat artifact loops (`STRAND_AND_PILEUP`).
        // Treating `LOW_READS` as clean ensures calibration NEVER falls back to admitting artifacts!
        let mut b_sp = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..10u64 {
            let base = 100_000 + i * 300_000;
            b_sp.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tsp_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        let mut b_co = b_sp.clone();
        for i in 0..15u64 {
            let base = 5_000_000 + i * 300_000;
            b_co.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tart_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe_sparse, &b_sp).unwrap();
        std::fs::write(&bedpe_contam, &b_co).unwrap();

        let mut p_sp = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;
        for i in 0..10u64 {
            let base = 100_000 + i * 300_000;
            for &ctr in &[base + 2_500, base + 102_500] {
                for off in (-1800i64..=1800).step_by(90) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    p_sp.push_str(&format!(
                        "b{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 45_000
                    ));
                }
                for k in 0..35u64 {
                    let pl = (ctr as i64 - 45 + (k % 5) as i64 * 4) as u64;
                    let pr = (ctr as i64 + 25 + (k % 5) as i64 * 4) as u64;
                    rid += 1;
                    p_sp.push_str(&format!(
                        "w{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                        pl + 55_000
                    ));
                    rid += 1;
                    p_sp.push_str(&format!(
                        "w{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                        pr + 57_000
                    ));
                }
            }
        }
        std::fs::write(&pairs_sparse, &p_sp).unwrap();

        let mut p_co = p_sp;
        for i in 0..15u64 {
            let base = 5_000_000 + i * 300_000;
            let c1 = base + 2_500;
            let c2 = base + 102_500;
            for &ctr in &[c1, c2] {
                for off in (-1800i64..=1800).step_by(3) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    p_co.push_str(&format!(
                        "r{rid}\tchr1\t{pos}\tchr1\t{}\t+\t+\n",
                        pos + 45_000
                    ));
                }
            }
            for k in 0..50u64 {
                rid += 1;
                p_co.push_str(&format!(
                    "a{rid}\tchr1\t{}\tchr1\t{}\t+\t+\n",
                    c1 + (k % 10),
                    c2 + (k % 10)
                ));
            }
        }
        std::fs::write(&pairs_contam, &p_co).unwrap();

        let cfg = RefineConfig::default();
        let out_sp = refine_loops_from_pairs(&bedpe_sparse, &pairs_sparse, &cfg).unwrap();
        let out_co = refine_loops_from_pairs(&bedpe_contam, &pairs_contam, &cfg).unwrap();
        assert_eq!(out_sp.loops[0].1.qc_flag, "LOW_READS");
        assert!(
            (out_sp.lib_flank_med_bin - out_co.lib_flank_med_bin).abs() < 1e-12,
            "LOW_READS clean calibration was polluted by artifacts: {} vs {}",
            out_sp.lib_flank_med_bin,
            out_co.lib_flank_med_bin
        );

        // Also verify MicroC mode evaluates `footprint_div_z` at the finalized `summit_bp` (`c_fp`),
        // NOT at a stale `g_pk` 140 bp away: place an asymmetric ±1 nucleosome dipole centered at
        // 102_500 (so MicroC snaps summit_bp to ~102_500) and a sharp inner-wall doublet at 102_640
        // (smooth 1D peak `g_pk` pulled toward 102_640, 140 bp away). At 102_500 the inner ±40 bp is
        // depleted/neutral (div_z near 0), whereas at 102_640 div_z would be strongly positive (> 5).
        let mc_bedpe = dir.path().join("mc_divz.bedpe");
        let mc_pairs = dir.path().join("mc_divz.pairs");
        std::fs::write(
            &mc_bedpe,
            "chr1\t100000\t105000\tchr1\t200000\t205000\tmc_check\n",
        )
        .unwrap();
        let mut mp = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut mid = 0u64;
        // Strong ±1 nucleosome dipole at 102_500 PLUS a small inverted inner wall (`+` at -40, `-` at +40)
        // at 102_500 so `z_in_at(102_500) < -3.0`, whereas the smooth-peak-pulling positive doublet at
        // 102_640 has `z_in_at(102_640) > +8.0`. Opposite signs prove `div_z` is evaluated at `summit_bp`!
        for k in 0..45u64 {
            let j = (k % 3) as i64 * 5;
            for &(off, st) in &[
                (-210 + j, '+'),
                (-95 + j, '-'),
                (80 + j, '+'),
                (180 + j, '-'),
            ] {
                let p = (102_500i64 + off) as u64;
                mid += 1;
                mp.push_str(&format!(
                    "d{mid}\tchr1\t{p}\tchr1\t{}\t{st}\t-\n",
                    p + 60_000
                ));
            }
        }
        for k in 0..25u64 {
            let pl = 102_455 + (k % 3) * 5;
            let pr = 102_535 + (k % 3) * 5;
            mid += 1;
            mp.push_str(&format!(
                "inv{mid}\tchr1\t{pl}\tchr1\t{}\t+\t-\n",
                pl + 60_000
            ));
            mid += 1;
            mp.push_str(&format!(
                "inv{mid}\tchr1\t{pr}\tchr1\t{}\t-\t+\n",
                pr + 62_000
            ));
        }
        // Extra positive inner ±40 bp cut-wall cluster at 102_640 (pulls smooth g_pk near 102_640)
        for k in 0..40u64 {
            let pl = 102_600 + (k % 4) * 5;
            let pr = 102_680 + (k % 4) * 5;
            mid += 1;
            mp.push_str(&format!(
                "i{mid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                pl + 60_000
            ));
            mid += 1;
            mp.push_str(&format!(
                "i{mid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                pr + 62_000
            ));
        }
        std::fs::write(&mc_pairs, mp).unwrap();
        let out_mc = refine_loops_from_pairs(
            &mc_bedpe,
            &mc_pairs,
            &RefineConfig {
                protocol: RefineProtocol::MicroC,
                ..RefineConfig::default()
            },
        )
        .unwrap();
        let a1 = &out_mc.loops[0].1.anchor1;
        assert!(
            a1.summit_bp.abs_diff(102_500) <= 30,
            "MicroC summit {} did not snap to dipole center 102_500",
            a1.summit_bp
        );
        assert!(
            a1.div_z < -3.0,
            "MicroC div_z ({}) should be negative (< -3.0) at finalized summit_bp ({}), not stale g_pk (102_640)",
            a1.div_z,
            a1.summit_bp
        );
    }

    #[test]
    fn unstranded_sharp_ndr_suppressed_by_dipole_gate() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("ndr.bedpe");
        let pairs = dir.path().join("ndr.pairs");

        // 11 cis loops:
        //   0..10: 10 true CTCF-CTCF intact loops (sets Auto = Intact & realistic lib_fl_med)
        //   10   : sharp strand-balanced NDR mimic (10x peak enrichment over flanking background,
        //          exact 50/50 +/- balance everywhere -> z_in == 0.0, z_n1 == 0.0).
        //          Without the strand-dipole gate, high sh_core + pr_wide would exceed 1.55;
        //          with sig_zn(1.85, 0.30), both anchors stay strictly below 1.55 -> NON_STRUCTURAL!
        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..11u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tlp_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;
        for i in 0..10u64 {
            let base = 100_000 + i * 300_000;
            for &ctr in &[base + 2_500, base + 102_500] {
                for off in (-1800i64..=1800).step_by(90) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "b{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 45_000
                    ));
                }
                for k in 0..50u64 {
                    let pl = (ctr as i64 - 45 + (k % 5) as i64 * 4) as u64;
                    let pr = (ctr as i64 + 25 + (k % 5) as i64 * 4) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "w{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                        pl + 55_000
                    ));
                    rid += 1;
                    ptxt.push_str(&format!(
                        "w{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                        pr + 57_000
                    ));
                }
            }
        }
        // Loop 10: ultra-sharp strand-balanced promoter/YY1-like NDR mimic (equal + and - at every bin -> z_in = 0, z_n1 = 0)
        let b10 = 100_000 + 10 * 300_000;
        for &ctr in &[b10 + 2_500, b10 + 102_500] {
            for off in (-1800i64..=1800).step_by(90) {
                let pos = (ctr as i64 + off) as u64;
                rid += 1;
                ptxt.push_str(&format!(
                    "nb{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                    pos + 45_000
                ));
                rid += 1;
                ptxt.push_str(&format!(
                    "nb{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                    pos + 46_000
                ));
            }
            for off in (-80i64..=80).step_by(10) {
                let pos = (ctr as i64 + off) as u64;
                for rep in 0..8u64 {
                    rid += 1;
                    ptxt.push_str(&format!(
                        "np{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 50_000 + rep * 20
                    ));
                    rid += 1;
                    ptxt.push_str(&format!(
                        "nm{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                        pos + 50_010 + rep * 20
                    ));
                }
            }
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig::default();
        let out_intact = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();
        assert_eq!(out_intact.resolved_protocol, ResolvedProtocol::Intact);
        assert_eq!(out_intact.loops[0].1.loop_class, "STRUCTURAL");
        let ndr_in = &out_intact.loops[10].1;
        assert!(
            ndr_in.anchor1.sharp > 1.0,
            "synthetic NDR should still have sharp peak"
        );
        assert!(
            ndr_in.anchor1.div_z.abs() < 1e-9,
            "balanced NDR must have div_z == 0"
        );
        assert!(
            ndr_in.anchor1.ctcf_score < cfg.ctcf_score_threshold,
            "strand-balanced sharp NDR leaked past dipole gate under Intact: ctcf_score={}",
            ndr_in.anchor1.ctcf_score
        );
        assert_eq!(ndr_in.loop_class, "NON_STRUCTURAL");

        // Also verify under explicit MicroC protocol (`z_10lobe == 0`)!
        let out_mc = refine_loops_from_pairs(
            &bedpe,
            &pairs,
            &RefineConfig {
                protocol: RefineProtocol::MicroC,
                ..cfg
            },
        )
        .unwrap();
        let ndr_mc = &out_mc.loops[10].1;
        assert!(ndr_mc.anchor1.nuc_dipole_z.abs() < 1e-9);
        assert!(
            ndr_mc.anchor1.ctcf_score < cfg.ctcf_score_threshold,
            "strand-balanced sharp NDR leaked past dipole gate under MicroC: ctcf_score={}",
            ndr_mc.anchor1.ctcf_score
        );
        assert_eq!(ndr_mc.loop_class, "NON_STRUCTURAL");
    }

    #[test]
    fn microc_anti_linker_rejects_unmarked_nucleosome_pair() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("linker.bedpe");
        let pairs = dir.path().join("linker.pairs");

        // 13 loops:
        //   0..12: true 10-lobe Micro-C CTCF loops (sets Auto = MicroC & realistic lib_fl_med)
        //   12   : unmarked -1/+1 nucleosome linker pair (strong ±1 lobes -> z_n1 >> 0, z_10 > 0,
        //          but NO central 80 bp sub-nucleosomal particle z_sub == 0 and NO ±2 nucleosomes).
        //          The anti-linker term `0.5 * z_10 + 0.5 * min(z_sub, z_n1)` must keep this
        //          unmarked linker strictly below `ctcf_score_threshold = 1.55` (NON_STRUCTURAL),
        //          while true 10-lobe CTCF anchors score well above `1.55` (STRUCTURAL)!
        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..13u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tlp_{i}\n",
                base,
                base + 1_000,
                base + 100_000,
                base + 101_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;

        let add_bg = |ptxt: &mut String, rid: &mut u64, ctr: u64| {
            // Moderate mononucleosome background (~10 reads/10bp bin -> lib_fl_med ~ 10)
            for off in (-1800i64..=1800).step_by(10) {
                let pos = (ctr as i64 + off) as u64;
                for rep in 0..5u64 {
                    *rid += 1;
                    ptxt.push_str(&format!(
                        "bp{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 50_000 + rep * 20
                    ));
                    *rid += 1;
                    ptxt.push_str(&format!(
                        "bm{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                        pos + 50_010 + rep * 20
                    ));
                }
            }
        };

        // Loops 0..12: true 10-lobe Micro-C CTCF array
        let ctcf_lobes: &[(i64, char, u64)] = &[
            (-370, '+', 25),
            (-270, '-', 25),
            (-200, '+', 40),
            (-90, '-', 35),
            (-25, '+', 35),
            (25, '-', 35),
            (90, '+', 35),
            (200, '-', 40),
            (270, '+', 25),
            (370, '-', 25),
        ];
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            for &ctr in &[base + 500, base + 100_500] {
                add_bg(&mut ptxt, &mut rid, ctr);
                for &(off, st, reps) in ctcf_lobes {
                    for r in 0..reps {
                        let pos = (ctr as i64 + off + (r % 4) as i64 * 5) as u64;
                        rid += 1;
                        ptxt.push_str(&format!(
                            "c{rid}\tchr1\t{pos}\tchr1\t{}\t{st}\t-\n",
                            pos + 45_000 + r * 10
                        ));
                    }
                }
            }
        }

        // Loop 12: unmarked ±1 nucleosome linker pair ONLY (zero sub-nucleosomal particle, zero ±2)
        let b12 = 100_000 + 12 * 300_000;
        let linker_lobes: &[(i64, char, u64)] = &[
            (-200, '+', 40),
            (-90, '-', 35),
            (90, '+', 35),
            (200, '-', 40),
        ];
        for &ctr in &[b12 + 500, b12 + 100_500] {
            add_bg(&mut ptxt, &mut rid, ctr);
            for &(off, st, reps) in linker_lobes {
                for r in 0..reps {
                    let pos = (ctr as i64 + off + (r % 4) as i64 * 5) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "l{rid}\tchr1\t{pos}\tchr1\t{}\t{st}\t-\n",
                        pos + 45_000 + r * 10
                    ));
                }
            }
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig::default();
        let out = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();
        assert_eq!(out.resolved_protocol, ResolvedProtocol::MicroC);

        // True 10-lobe CTCF loop must score well above 1.55 -> STRUCTURAL
        let ctcf_lp = &out.loops[0].1;
        assert!(
            ctcf_lp.anchor1.ctcf_score > 2.0,
            "true 10-lobe CTCF anchor scored too low: {}",
            ctcf_lp.anchor1.ctcf_score
        );
        assert_eq!(ctcf_lp.loop_class, "STRUCTURAL");

        // Unmarked ±1 linker has positive z_10lobe, yet anti-linker gate keeps ctcf_score < 1.55!
        let lnk_lp = &out.loops[12].1;
        assert!(
            lnk_lp.anchor1.nuc_dipole_z > 3.0,
            "unmarked linker should still have positive z_10lobe from ±1 lobes, got {}",
            lnk_lp.anchor1.nuc_dipole_z
        );
        assert!(
            lnk_lp.anchor1.ctcf_score < cfg.ctcf_score_threshold,
            "unmarked ±1 nucleosome linker falsely crossed threshold: ctcf_score={}",
            lnk_lp.anchor1.ctcf_score
        );
        assert_eq!(lnk_lp.loop_class, "NON_STRUCTURAL");
    }

    #[test]
    fn intact_fwhm_and_core_sharp_suppress_broad_cre_mimics() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("broad_cre.bedpe");
        let pairs = dir.path().join("broad_cre.pairs");

        // 12 loops (24 anchors):
        //   0..11: sharp ±40 bp MNase-wall CTCF anchors (high sh_core, narrow fwhm ~160–200 bp)
        //   11   : broad open-chromatin CRE mimic (~400 bp wide plateau -> fwhm > 300 bp, modest
        //          core sharpness & weak residual dipole) that must stay < 1.55 (NON_STRUCTURAL).
        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tlp_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;
        // Loops 0..11: true sharp CTCF walls with realistic flanking background (~4 reads/10bp)
        for i in 0..11u64 {
            let base = 100_000 + i * 300_000;
            for &ctr in &[base + 2_500, base + 102_500] {
                for off in (-1800i64..=1800).step_by(10) {
                    let pos = (ctr as i64 + off) as u64;
                    for rep in 0..2u64 {
                        rid += 1;
                        ptxt.push_str(&format!(
                            "b{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                            pos + 45_000 + rep * 20
                        ));
                        rid += 1;
                        ptxt.push_str(&format!(
                            "b{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                            pos + 45_010 + rep * 20
                        ));
                    }
                }
                for k in 0..60u64 {
                    let pl = (ctr as i64 - 45 + (k % 5) as i64 * 4) as u64;
                    let pr = (ctr as i64 + 25 + (k % 5) as i64 * 4) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "w{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                        pl + 55_000
                    ));
                    rid += 1;
                    ptxt.push_str(&format!(
                        "w{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                        pr + 57_000
                    ));
                }
            }
        }
        // Loop 11: broad ~420 bp CRE plateau with weak incidental strand skew
        let b11 = 100_000 + 11 * 300_000;
        for &ctr in &[b11 + 2_500, b11 + 102_500] {
            for off in (-1800i64..=1800).step_by(10) {
                let pos = (ctr as i64 + off) as u64;
                for rep in 0..2u64 {
                    rid += 1;
                    ptxt.push_str(&format!(
                        "cb{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 45_000 + rep * 20
                    ));
                    rid += 1;
                    ptxt.push_str(&format!(
                        "cb{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                        pos + 45_010 + rep * 20
                    ));
                }
            }
            for off in (-220i64..=220).step_by(10) {
                let pos = (ctr as i64 + off) as u64;
                let (n_p, n_m) = if off < 0 { (5u64, 7u64) } else { (7u64, 5u64) };
                for rep in 0..n_p {
                    rid += 1;
                    ptxt.push_str(&format!(
                        "cp{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 50_000 + rep * 20
                    ));
                }
                for rep in 0..n_m {
                    rid += 1;
                    ptxt.push_str(&format!(
                        "cm{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                        pos + 50_010 + rep * 20
                    ));
                }
            }
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg = RefineConfig::default();
        let out = refine_loops_from_pairs(&bedpe, &pairs, &cfg).unwrap();
        assert_eq!(out.resolved_protocol, ResolvedProtocol::Intact);
        let ctcf = &out.loops[0].1;
        let cre = &out.loops[11].1;
        assert!(
            ctcf.anchor1.fwhm_bp <= 240,
            "CTCF fwhm should be narrow, got {}",
            ctcf.anchor1.fwhm_bp
        );
        assert!(
            cre.anchor1.fwhm_bp >= 320,
            "broad CRE fwhm should be wide, got {}",
            cre.anchor1.fwhm_bp
        );
        assert_eq!(ctcf.loop_class, "STRUCTURAL");
        assert!(
            cre.anchor1.ctcf_score < cfg.ctcf_score_threshold,
            "broad CRE mimic leaked above 1.55: ctcf_score={} (fwhm={}, div_z={})",
            cre.anchor1.ctcf_score,
            cre.anchor1.fwhm_bp,
            cre.anchor1.div_z
        );
        assert_eq!(cre.loop_class, "NON_STRUCTURAL");
    }

    #[test]
    fn intact_core_score_is_depth_invariant_across_4x_scaling() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("depth.bedpe");
        let p_1x = dir.path().join("depth_1x.pairs");
        let p_4x = dir.path().join("depth_4x.pairs");

        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tlp_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let build_pairs = |mult: u64| {
            let mut ptxt = String::from(
                "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
            );
            let mut rid = 0u64;
            for i in 0..11u64 {
                let base = 100_000 + i * 300_000;
                for &ctr in &[base + 2_500, base + 102_500] {
                    for off in (-1800i64..=1800).step_by(10) {
                        let pos = (ctr as i64 + off) as u64;
                        for rep in 0..mult {
                            rid += 1;
                            ptxt.push_str(&format!(
                                "b{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                                pos + 45_000 + rep * 10
                            ));
                            rid += 1;
                            ptxt.push_str(&format!(
                                "b{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                                pos + 45_005 + rep * 10
                            ));
                        }
                    }
                    for k in 0..(25 * mult) {
                        let pl = (ctr as i64 - 45 + (k % 5) as i64 * 4) as u64;
                        let pr = (ctr as i64 + 25 + (k % 5) as i64 * 4) as u64;
                        rid += 1;
                        ptxt.push_str(&format!(
                            "w{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                            pl + 55_000
                        ));
                        rid += 1;
                        ptxt.push_str(&format!(
                            "w{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                            pr + 57_000
                        ));
                    }
                }
            }
            // Loop 11: unstranded negative control
            let b11 = 100_000 + 11 * 300_000;
            for &ctr in &[b11 + 2_500, b11 + 102_500] {
                for off in (-1800i64..=1800).step_by(10) {
                    let pos = (ctr as i64 + off) as u64;
                    for rep in 0..mult {
                        rid += 1;
                        ptxt.push_str(&format!(
                            "nb{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                            pos + 45_000 + rep * 10
                        ));
                        rid += 1;
                        ptxt.push_str(&format!(
                            "nb{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                            pos + 45_005 + rep * 10
                        ));
                    }
                }
                for off in (-100i64..=100).step_by(10) {
                    let pos = (ctr as i64 + off) as u64;
                    for rep in 0..(4 * mult) {
                        rid += 1;
                        ptxt.push_str(&format!(
                            "np{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                            pos + 50_000 + rep * 10
                        ));
                        rid += 1;
                        ptxt.push_str(&format!(
                            "nm{rid}\tchr1\t{pos}\tchr1\t{}\t-\t+\n",
                            pos + 50_005 + rep * 10
                        ));
                    }
                }
            }
            ptxt
        };
        std::fs::write(&p_1x, build_pairs(1)).unwrap();
        std::fs::write(&p_4x, build_pairs(4)).unwrap();

        let cfg = RefineConfig::default();
        let o1 = refine_loops_from_pairs(&bedpe, &p_1x, &cfg).unwrap();
        let o4 = refine_loops_from_pairs(&bedpe, &p_4x, &cfg).unwrap();
        assert_eq!(o1.resolved_protocol, ResolvedProtocol::Intact);
        assert_eq!(o4.resolved_protocol, ResolvedProtocol::Intact);
        assert_eq!(o1.loops[0].1.loop_class, "STRUCTURAL");
        assert_eq!(o4.loops[0].1.loop_class, "STRUCTURAL");
        assert_eq!(o1.loops[11].1.loop_class, "NON_STRUCTURAL");
        assert_eq!(o4.loops[11].1.loop_class, "NON_STRUCTURAL");
        let delta_ctcf =
            (o4.loops[0].1.anchor1.ctcf_score - o1.loops[0].1.anchor1.ctcf_score).abs();
        assert!(
            delta_ctcf < 0.25,
            "4x depth shift caused excessive Intact ctcf_score drift: 1x={} vs 4x={} (delta={})",
            o1.loops[0].1.anchor1.ctcf_score,
            o4.loops[0].1.anchor1.ctcf_score,
            delta_ctcf
        );
    }

    #[test]
    fn auto_protocol_detects_non_mnase_and_respects_intact_override() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("dnase.bedpe");
        let pairs = dir.path().join("dnase.pairs");

        // 12 loops (24 anchors) mimicking DNase I intact Hi-C: sharp strand-balanced accessibility
        // peaks (div_z ≈ 0, z_10lobe ≈ 0) with strong inward functional extrusion polarity (`+` / `-`).
        let mut btxt = String::from("chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tlabel\n");
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            btxt.push_str(&format!(
                "chr1\t{}\t{}\tchr1\t{}\t{}\tlp_{i}\n",
                base,
                base + 5_000,
                base + 100_000,
                base + 105_000
            ));
        }
        std::fs::write(&bedpe, btxt).unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;
        for i in 0..12u64 {
            let base = 100_000 + i * 300_000;
            let c1 = base + 2_500;
            let c2 = base + 102_500;
            // Direction- and strand-balanced background around both anchors
            for &ctr in &[c1, c2] {
                for off in (-1800i64..=1800).step_by(20) {
                    let pos = (ctr as i64 + off) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "bg{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                        pos + 35_000
                    ));
                    rid += 1;
                    ptxt.push_str(&format!(
                        "bg{rid}\tchr1\t{}\tchr1\t{pos}\t-\t+\n",
                        pos - 35_010
                    ));
                }
            }
            // Convergent strand-balanced DNase I peaks at c1 -> c2 (right-going at c1, left-going at c2)
            for k in 0..40u64 {
                let p1 = (c1 as i64 - 200 + (k % 20) as i64 * 20) as u64;
                let p2 = (c2 as i64 - 200 + (k % 20) as i64 * 20) as u64;
                let (s1, s2) = match k % 4 {
                    0 => ('+', '+'),
                    1 => ('+', '-'),
                    2 => ('-', '+'),
                    _ => ('-', '-'),
                };
                rid += 1;
                ptxt.push_str(&format!("dn{rid}\tchr1\t{p1}\tchr1\t{p2}\t{s1}\t{s2}\n"));
            }
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let cfg_auto = RefineConfig::default();
        let out_auto = refine_loops_from_pairs(&bedpe, &pairs, &cfg_auto).unwrap();
        assert_eq!(out_auto.resolved_protocol, ResolvedProtocol::NonMnase);
        let lp0 = &out_auto.loops[0].1;
        assert_eq!(lp0.loop_class, "NON_MNASE_NA");
        assert_eq!(lp0.anchor1.ctcf_score, 0.0);
        assert_eq!(lp0.anchor2.ctcf_score, 0.0);
        // Hybrid summit_bp, extrusion polarity, and four-strand QC remain active!
        assert!(lp0.anchor1.summit_bp.abs_diff(102_500) <= 50);
        assert_eq!(lp0.anchor1.inferred_strand, "+");
        assert_eq!(lp0.anchor2.inferred_strand, "-");
        assert_eq!(lp0.qc_flag, "PASS");

        // Explicit --protocol intact overrides NonMnase guardrail cleanly
        let out_intact = refine_loops_from_pairs(
            &bedpe,
            &pairs,
            &RefineConfig {
                protocol: RefineProtocol::Intact,
                ..cfg_auto
            },
        )
        .unwrap();
        assert_eq!(out_intact.resolved_protocol, ResolvedProtocol::Intact);
        assert_eq!(out_intact.loops[0].1.loop_class, "NON_STRUCTURAL");
    }

    #[test]
    fn trans_only_bedpe_still_validates_missing_pairs_path() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("trans.bedpe");
        std::fs::write(
            &bedpe,
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\nchr1\t1000\t6000\tchr2\t1000\t6000\n",
        )
        .unwrap();
        let missing = dir.path().join("does_not_exist.pairs");
        let err = refine_loops_from_pairs(&bedpe, &missing, &RefineConfig::default()).unwrap_err();
        assert!(matches!(err, RefineError::Io(_)));
    }

    #[test]
    fn ragged_bedpe_rows_and_header_mismatch_return_error() {
        let dir = tempfile::tempdir().unwrap();
        let ragged = dir.path().join("ragged.bedpe");
        std::fs::write(
            &ragged,
            "chr1\t1000\t6000\tchr1\t50000\t55000\ta\tb\nchr1\t2000\t7000\tchr1\t60000\t65000\n",
        )
        .unwrap();
        assert!(matches!(
            read_loops_bedpe(&ragged),
            Err(RefineError::InvalidBedpe(_))
        ));

        let bad_hdr = dir.path().join("bad_hdr.bedpe");
        std::fs::write(
            &bad_hdr,
            "#chrom1\tstart1\tend1\tchrom2\tstart2\tend2\nchr1\t1000\t6000\tchr1\t50000\t55000\textra\n",
        )
        .unwrap();
        assert!(matches!(
            read_loops_bedpe(&bad_hdr),
            Err(RefineError::InvalidBedpe(_))
        ));
    }

    #[test]
    fn auto_dual_regime_handles_both_intact_and_microc_anchors_below_20_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let bedpe = dir.path().join("dual.bedpe");
        let pairs = dir.path().join("dual.pairs");
        // Only 2 cis loops (4 unique anchors < AUTO_PROTOCOL_MIN_ANCHORS=20) -> ResolvedProtocol::Dual.
        // Loop 0: intact cleavage walls; Loop 1: 10-lobe Micro-C nucleosome array.
        std::fs::write(
            &bedpe,
            "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\n\
             chr1\t100000\t105000\tchr1\t200000\t205000\n\
             chr1\t400000\t405000\tchr1\t500000\t505000\n",
        )
        .unwrap();

        let mut ptxt = String::from(
            "## pairs format v1.0\n#columns: readID chr1 pos1 chr2 pos2 strand1 strand2\n",
        );
        let mut rid = 0u64;
        for &ctr in &[102_500u64, 202_500, 402_500, 502_500] {
            for off in (-1800i64..=1800).step_by(40) {
                let pos = (ctr as i64 + off) as u64;
                rid += 1;
                ptxt.push_str(&format!(
                    "bg{rid}\tchr1\t{pos}\tchr1\t{}\t+\t-\n",
                    pos + 40_000
                ));
            }
        }
        // Intact cleavage walls on loop 0 (102_500 & 202_500)
        for &ctr in &[102_500u64, 202_500] {
            for k in 0..55u64 {
                let j = (k % 5) as i64 * 4;
                let pl = (ctr as i64 - 45 + j) as u64;
                let pr = (ctr as i64 + 25 + j) as u64;
                rid += 1;
                ptxt.push_str(&format!(
                    "iw{rid}\tchr1\t{pl}\tchr1\t{}\t-\t+\n",
                    pl + 50_000
                ));
                rid += 1;
                ptxt.push_str(&format!(
                    "iw{rid}\tchr1\t{pr}\tchr1\t{}\t+\t-\n",
                    pr + 50_000
                ));
            }
        }
        // 10-lobe Micro-C array on loop 1 (402_500 & 502_500)
        let lobes: &[(i64, char, u64)] = &[
            (-370, '+', 18),
            (-270, '-', 18),
            (-200, '+', 32),
            (-90, '-', 28),
            (-25, '+', 24),
            (25, '-', 24),
            (90, '+', 28),
            (200, '-', 32),
            (270, '+', 18),
            (370, '-', 18),
        ];
        for &ctr in &[402_500u64, 502_500] {
            for &(off, st, reps) in lobes {
                for r in 0..reps {
                    let pos = (ctr as i64 + off + (r % 5) as i64 * 4) as u64;
                    rid += 1;
                    ptxt.push_str(&format!(
                        "mc{rid}\tchr1\t{pos}\tchr1\t{}\t{st}\t-\n",
                        pos + 50_000
                    ));
                }
            }
        }
        std::fs::write(&pairs, ptxt).unwrap();

        let out = refine_loops_from_pairs(&bedpe, &pairs, &RefineConfig::default()).unwrap();
        assert_eq!(out.resolved_protocol, ResolvedProtocol::Dual);
        assert_eq!(out.loops[0].1.loop_class, "STRUCTURAL");
        assert_eq!(out.loops[1].1.loop_class, "STRUCTURAL");
        assert!(out.loops[1].1.anchor1.summit_bp.abs_diff(402_500) <= 25);
        assert!(out.loops[1].1.anchor1.nuc_dipole_z >= 3.0);
    }
}
