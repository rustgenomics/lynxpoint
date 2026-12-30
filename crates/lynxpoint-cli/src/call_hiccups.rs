//! `lynxpoint call` (HiCCUPS banded-CSR multi-resolution loop caller backend).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use lynxpoint_core::balance::BalancePreset;
use lynxpoint_core::blacklist::Blacklist;
use lynxpoint_core::caller::{
    GenomeLoopCaller, HiccupsConfig, scan_chrom, write_bedpe, write_consensus_bedpe,
    write_merged_bedpe,
};
use lynxpoint_core::cluster::{ClusterConfig, LoopCall};
use lynxpoint_core::deconv::deconvolve::{BiophysicalLoop, SvCandidate};
use lynxpoint_core::deconv::pipeline::{
    DeconvCallConfig, apply_global_bh_fdr, call_chrom_deconvolve, write_barriers_bed_header,
    write_chrom_barriers_bed, write_chrom_stripes_bed, write_deconv_loops_bedpe,
    write_stripes_bed_header, write_sv_bedpe,
};
use lynxpoint_core::expected::{BalanceMode, IceConfig, RobustConfig, balance_matrix};
use lynxpoint_core::io::{
    CoolerLoadOptions, CoolerReader, PairsMultiLoadOptions, load_pairs_file_multi_res_with_norm,
    load_pairs_pooled_multi_res_with_norm, read_chrom_sizes, read_pairs_header_chrom_sizes,
};
use lynxpoint_core::kernels::KernelSpec;
use lynxpoint_core::matrix::{ChromData, PooledChromMatrix};
use lynxpoint_core::merge::{
    ConsensusLoopCall, MergedLoopCall, MultiResMergeConfig, ReplicateConsensusConfig,
    merge_multi_resolution, merge_replicate_consensus,
};

/// Loop calling algorithm selector for `lynxpoint call`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CallMethod {
    /// Fast 4-background banded-CSR HiCCUPS caller (supports multi-res and replicate pool/consensus).
    Hiccups,
    /// High-resolution sparse OMP PSF deconvolution + NB-LRT + 2D local guard (with optional barriers/stripes).
    Deconvolve,
}

/// Threshold preset for HiCCUPS calling (`default`, `juicer`, or `cooltools`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CallPreset {
    /// Default: Juicer FDR (`0.1`) + `cooltools` HV-fold guard (`1.5`) + bounded centroid clustering (`2 * radius`).
    Default,
    /// Strict Rao et al. 2014 / Juicer HiCCUPS thresholds (`--fdr 0.1 --hv-fold 0.0`, uncapped centroid expansion).
    Juicer,
    /// `cooltools dots` CLI threshold defaults (`--fdr 0.02 --hv-fold 1.5`).
    Cooltools,
}

/// Strategy for combining multiple replicate input files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ReplicateMode {
    /// Sum raw cis counts across replicates per chromosome, balance once, and call on the deeper pooled map.
    Pool,
    /// Call each replicate independently and retain consensus loops supported in at least `--min-replicates` replicates.
    Consensus,
}

/// Matrix normalization / cis balancing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum NormMode {
    /// Default: use precomputed Cooler `bins/<--weight-name>` when present, else run built-in ICE.
    Auto,
    /// Force built-in cis ICE balancing on raw counts (ignoring precomputed Cooler weights).
    Ice,
    /// Run deterministic Huber-IRLS distance-conditioned robust cis balancing on raw counts.
    Robust,
}

/// Robust balancing parameter preset (`diploid`, `cancer`, or `ecdna`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CallNormPreset {
    Diploid,
    Cancer,
    Ecdna,
}

impl From<CallNormPreset> for BalancePreset {
    fn from(v: CallNormPreset) -> Self {
        match v {
            CallNormPreset::Diploid => Self::Diploid,
            CallNormPreset::Cancer => Self::Cancer,
            CallNormPreset::Ecdna => Self::Ecdna,
        }
    }
}

#[derive(Debug, Args)]
pub struct CallArgs {
    /// One or more input contact files: `.mcool`, `.mcool::resolutions/<bp>`, `.cool`, `.pairs`, or `.pairs.gz`
    #[arg(required = true, num_args = 1..)]
    pub inputs: Vec<String>,

    /// Output BEDPE file path (use `-` for stdout)
    #[arg(short = 'o', long = "output", default_value = "-")]
    pub output: String,

    /// Loop calling algorithm (`hiccups` or `deconvolve`; default: `hiccups`)
    #[arg(long = "method", value_enum, default_value_t = CallMethod::Hiccups)]
    pub method: CallMethod,

    /// Bin resolution(s) in base pairs (comma-separated for multi-res, e.g. `-r 1000,2000,5000,10000`;
    /// required for `.pairs`/`.pairs.gz` or `.mcool` without `::resolutions/<bp>`)
    #[arg(short = 'r', long = "resolution", value_delimiter = ',')]
    pub resolution: Vec<u64>,

    /// Chromosomes to process (comma-separated or repeated `-c` flag; default = all chromosomes in file)
    #[arg(short = 'c', long = "chroms", value_delimiter = ',')]
    pub chroms: Vec<String>,

    /// Peak half-width(s) `p` (paired with `--ww`)
    #[arg(long = "pw", value_delimiter = ',')]
    pub pw: Vec<usize>,

    /// Outer donut half-width(s) `w` (paired with `--pw`)
    #[arg(long = "ww", value_delimiter = ',')]
    pub ww: Vec<usize>,

    /// Maximum genomic interaction distance in base pairs (default: 2 Mb at <=2 kb, 10 Mb at >=5 kb)
    #[arg(long = "max-dist")]
    pub max_dist: Option<u64>,

    /// Minimum genomic interaction distance in base pairs (default: `(w + 1) * resolution`)
    #[arg(long = "min-dist")]
    pub min_dist: Option<u64>,

    /// HiCCUPS threshold preset (`default`, `juicer`, or `cooltools`); explicit flags override preset values
    #[arg(long = "preset", value_enum, default_value_t = CallPreset::Default)]
    pub preset: CallPreset,

    /// Per-background Benjamini–Hochberg FDR threshold (default: 0.1, or 0.02 under `--preset cooltools`)
    #[arg(long = "fdr")]
    pub fdr: Option<f64>,

    /// Minimum fold enrichment over BOTH Donut and Lower-Left backgrounds (default: 1.75)
    #[arg(long = "double-fold", default_value_t = 1.75)]
    pub double_fold: f64,

    /// Minimum fold enrichment over EITHER Donut or Lower-Left background (default: 2.0)
    #[arg(long = "single-fold", default_value_t = 2.0)]
    pub single_fold: f64,

    /// Minimum fold enrichment over Horizontal and Vertical backgrounds (default: 1.5, or 0.0 under `--preset juicer`)
    #[arg(long = "hv-fold")]
    pub hv_fold: Option<f64>,

    /// Maximum sum of the 4 q-values for singleton (unclustered) pixels (default: 0.02)
    #[arg(long = "sum-q", default_value_t = 0.02)]
    pub sum_q: f64,

    /// Centroid clustering radius in base pairs (default: 20000 at >=5 kb, 4 * resolution at <5 kb)
    #[arg(long = "cluster-radius")]
    pub cluster_radius: Option<u64>,

    /// Hard cap on cluster expansion radius from the summit in base pairs (default: `2 * cluster_radius`)
    #[arg(long = "max-cluster-radius")]
    pub max_cluster_radius: Option<u64>,

    /// Maximum masked/NaN pixels tolerated inside each kernel footprint (default: 1)
    #[arg(long = "max-nans-tolerated", default_value_t = 1)]
    pub max_nans_tolerated: u16,

    /// Optional strict gap-vicinity exclusion radius in bins
    #[arg(long = "gap-radius")]
    pub gap_radius: Option<usize>,

    /// Optional BED/BED.gz genomic blacklist to mask overlapping bins before balancing and scanning
    #[arg(long = "blacklist")]
    pub blacklist: Option<PathBuf>,

    /// Explicit multi-resolution Chebyshev merge radius in base pairs
    #[arg(long = "merge-radius")]
    pub merge_radius: Option<u64>,

    /// Optional HiCPeaks-style conservative coarse-support filter (bp)
    #[arg(long = "require-coarse-support")]
    pub require_coarse_support: Option<u64>,

    /// Override short-range exemption distance (bp) for `--require-coarse-support`
    #[arg(long = "coarse-support-min-dist")]
    pub coarse_support_min_dist: Option<u64>,

    /// How to combine multiple replicate inputs (`pool` or `consensus`)
    #[arg(long = "replicate-mode", value_enum)]
    pub replicate_mode: Option<ReplicateMode>,

    /// Minimum number of supporting replicates (for `consensus`, or `pool` with `--min-rep-count`)
    #[arg(long = "min-replicates")]
    pub min_replicates: Option<usize>,

    /// Cross-replicate Chebyshev matching radius in base pairs for `--replicate-mode consensus`
    #[arg(long = "rep-radius")]
    pub rep_radius: Option<u64>,

    /// Minimum raw contact count per replicate at the summit pixel for `--replicate-mode pool`
    #[arg(long = "min-rep-count")]
    pub min_rep_count: Option<f64>,

    /// Name of Cooler balancing weight column under `bins/` (default: `weight`)
    #[arg(long = "weight-name", default_value = "weight")]
    pub weight_name: String,

    /// Normalization / cis balancing mode (`auto`, `ice`, or `robust`; default: `auto`)
    #[arg(long = "norm", value_enum, default_value_t = NormMode::Auto)]
    pub norm: NormMode,

    /// Parameter preset for `--norm robust` (`diploid`, `cancer`, or `ecdna`); explicit flags override
    #[arg(long = "norm-preset", value_enum)]
    pub norm_preset: Option<CallNormPreset>,

    /// Huber tuning constant `delta` in standardized residual space for `--norm robust` (default: 1.345)
    #[arg(long = "huber-delta", default_value_t = 1.345)]
    pub huber_delta: f64,

    /// Maximum multiplicative bias fold-change (`b_i in [1/fold, fold]`) for `--norm robust` (default: 4.0)
    #[arg(long = "max-bias-fold")]
    pub max_bias_fold: Option<f64>,

    /// Scale-invariant MAP L2 Gaussian prior strength `lambda >= 0` on `u_i = ln(b_i)` for `--norm robust` (default: 1.0)
    #[arg(long = "bias-ridge")]
    pub bias_ridge: Option<f64>,

    /// Optional two-column `.chrom.sizes` file (for `.pairs`/`.pairs.gz` lacking `#chromsize:` headers)
    #[arg(long = "chrom-sizes")]
    pub chrom_sizes: Option<PathBuf>,

    /// Sort candidate summits by balanced contact frequency instead of raw counts during clustering
    #[arg(long = "sort-by-balanced")]
    pub sort_by_balanced: bool,

    /// Optional BED output for 1D insulation barriers (`--method deconvolve`)
    #[arg(long = "barriers-out")]
    pub barriers_out: Option<PathBuf>,

    /// Optional BED output for directional extrusion stripes (`--method deconvolve`)
    #[arg(long = "stripes-out")]
    pub stripes_out: Option<PathBuf>,

    /// Optional BEDPE output for quarantined SV blocks (`--method deconvolve`)
    #[arg(long = "sv-out")]
    pub sv_out: Option<PathBuf>,

    /// Number of worker threads (default: all available logical CPUs)
    #[arg(short = 't', long = "threads")]
    pub threads: Option<usize>,

    /// Increase log verbosity (`-v` for info, `-vv` for debug)
    #[arg(short = 'v', long = "verbose", action = clap::ArgAction::Count)]
    pub verbose: u8,
}

enum CallOutput {
    Single(Vec<LoopCall>),
    MultiRes(Vec<MergedLoopCall>),
    Consensus {
        loops: Vec<ConsensusLoopCall>,
        include_multires_cols: bool,
    },
}

impl CallOutput {
    fn len(&self) -> usize {
        match self {
            Self::Single(v) => v.len(),
            Self::MultiRes(v) => v.len(),
            Self::Consensus { loops, .. } => loops.len(),
        }
    }

    fn write_to<W: Write>(&self, writer: W) -> io::Result<()> {
        match self {
            Self::Single(v) => write_bedpe(writer, v),
            Self::MultiRes(v) => write_merged_bedpe(writer, v),
            Self::Consensus {
                loops,
                include_multires_cols,
            } => write_consensus_bedpe(writer, loops, *include_multires_cols),
        }
    }
}

pub fn run_call(args: &CallArgs) -> Result<()> {
    let default_level = match args.verbose {
        0 => "warn",
        1 => "info",
        _ => "debug",
    };
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .init();

    if let Some(n_threads) = args.threads {
        if n_threads == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build_global()
            .context("failed to configure Rayon thread pool")?;
    }

    let _ = run_call_core(args)?;
    Ok(())
}

/// Core loop-calling execution (without initializing logging or Rayon), reusable by `lynxpoint run`.
pub(crate) fn run_call_core(args: &CallArgs) -> Result<usize> {
    let t0 = Instant::now();
    if args.method == CallMethod::Deconvolve {
        let n_loops = execute_deconvolve(args)?;
        info!(
            method = "deconvolve",
            total_loops = n_loops,
            elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
            "Finished lynxpoint call"
        );
        return Ok(n_loops);
    }

    let output = execute_hiccups(args)?;

    if args.output == "-" {
        let stdout = io::stdout();
        let mut writer = BufWriter::new(stdout.lock());
        output.write_to(&mut writer)?;
        writer.flush()?;
    } else {
        let f = File::create(&args.output)
            .with_context(|| format!("failed to create output file '{}'", args.output))?;
        let mut writer = BufWriter::new(f);
        output.write_to(&mut writer)?;
        writer.flush()?;
    }

    let n_loops = output.len();
    info!(
        method = "hiccups",
        total_loops = n_loops,
        elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
        "Finished lynxpoint call"
    );
    Ok(n_loops)
}

fn is_pairs_input(input: &str) -> bool {
    let lower = input.to_ascii_lowercase();
    !lower.contains("::")
        && (lower.ends_with(".pairs")
            || lower.ends_with(".pairs.gz")
            || lower.ends_with(".pairs.bgz"))
}

fn resolve_robust_config(args: &CallArgs) -> RobustConfig {
    let mut cfg = match args.norm_preset {
        Some(p) => BalancePreset::from(p).robust_config(),
        None => RobustConfig::default(),
    };
    cfg.huber_delta = args.huber_delta;
    if let Some(f) = args.max_bias_fold {
        cfg.max_bias_fold = f;
    }
    if let Some(r) = args.bias_ridge {
        cfg.bias_ridge = r;
    }
    cfg
}

fn validate_args(args: &CallArgs) -> Result<(bool, Option<ReplicateMode>, usize)> {
    let n_inputs = args.inputs.len();
    let n_pairs = args.inputs.iter().filter(|s| is_pairs_input(s)).count();
    if n_pairs > 0 && n_pairs < n_inputs {
        bail!("Cannot mix .pairs/.pairs.gz and Cooler (.mcool/.cool) inputs in one invocation");
    }
    let is_pairs = n_pairs == n_inputs;

    let rc = resolve_robust_config(args);
    if !rc.huber_delta.is_finite() || rc.huber_delta <= 0.0 {
        bail!(
            "--huber-delta must be finite and > 0 (got {})",
            rc.huber_delta
        );
    }
    if !rc.max_bias_fold.is_finite() || rc.max_bias_fold < 1.0 {
        bail!(
            "--max-bias-fold must be finite and >= 1.0 (got {})",
            rc.max_bias_fold
        );
    }
    if !rc.bias_ridge.is_finite() || rc.bias_ridge < 0.0 {
        bail!(
            "--bias-ridge must be finite and >= 0.0 (got {})",
            rc.bias_ridge
        );
    }

    let mut seen_res = HashSet::new();
    for &r in &args.resolution {
        if r == 0 {
            bail!("--resolution values must be > 0");
        }
        if !seen_res.insert(r) {
            bail!("Duplicate resolution {r} in --resolution");
        }
    }
    let is_multi_res = args.resolution.len() > 1;
    if is_multi_res && args.inputs.iter().any(|s| s.contains("::")) {
        bail!("Cannot combine explicit Cooler URI '::group' with multiple --resolution values");
    }
    if args.pw.len() != args.ww.len() {
        bail!(
            "--pw (len {}) and --ww (len {}) must have the same number of entries",
            args.pw.len(),
            args.ww.len()
        );
    }
    for (&p, &w) in args.pw.iter().zip(args.ww.iter()) {
        if p == 0 || w <= p {
            bail!("Invalid kernel pair (p={p}, w={w}): require 1 <= p < w");
        }
    }
    if is_multi_res
        && !args.pw.is_empty()
        && args.pw.len() != 1
        && args.pw.len() != args.resolution.len()
    {
        bail!(
            "In multi-resolution mode ({} resolutions), --pw/--ww must be omitted, have length 1, or match the number of resolutions (got {})",
            args.resolution.len(),
            args.pw.len()
        );
    }

    if args.merge_radius.is_some() && !is_multi_res {
        bail!("--merge-radius requires multiple resolutions (e.g. -r 1000,2000,5000)");
    }
    if args.coarse_support_min_dist.is_some() && args.require_coarse_support.is_none() {
        bail!("--coarse-support-min-dist requires --require-coarse-support");
    }
    if let Some(req_bp) = args.require_coarse_support {
        if !is_multi_res {
            bail!(
                "--require-coarse-support requires multiple resolutions (e.g. -r 1000,2000,5000)"
            );
        }
        if req_bp == 0 {
            bail!("--require-coarse-support must be > 0");
        }
        if !args.resolution.iter().any(|&r| r >= req_bp) {
            bail!(
                "--require-coarse-support {req_bp} requires at least one requested resolution >= {req_bp} bp (got {:?})",
                args.resolution
            );
        }
    }

    if n_inputs == 1 {
        if args.replicate_mode.is_some() {
            bail!("--replicate-mode requires at least 2 input files");
        }
        if let Some(k) = args.min_replicates
            && k != 1
        {
            bail!("--min-replicates {k} requires at least 2 input files");
        }
        if args.rep_radius.is_some() {
            bail!("--rep-radius requires at least 2 input files in --replicate-mode consensus");
        }
        if args.min_rep_count.is_some() {
            bail!("--min-rep-count requires at least 2 input files in --replicate-mode pool");
        }
        return Ok((is_pairs, None, 1));
    }

    let rep_mode = args.replicate_mode.unwrap_or(if is_pairs {
        ReplicateMode::Pool
    } else {
        ReplicateMode::Consensus
    });
    let min_reps = args
        .min_replicates
        .unwrap_or_else(|| ReplicateConsensusConfig::default_min_replicates(n_inputs));
    if min_reps == 0 || min_reps > n_inputs {
        bail!("--min-replicates must be in 1..={n_inputs} (got {min_reps})");
    }
    if let Some(mrc) = args.min_rep_count {
        if rep_mode != ReplicateMode::Pool {
            bail!("--min-rep-count is only valid with --replicate-mode pool");
        }
        if !mrc.is_finite() || mrc <= 0.0 {
            bail!("--min-rep-count must be finite and > 0 (got {mrc})");
        }
    }
    if args.rep_radius.is_some() && rep_mode != ReplicateMode::Consensus {
        bail!("--rep-radius is only valid with --replicate-mode consensus");
    }

    Ok((is_pairs, Some(rep_mode), min_reps))
}

fn build_config(
    args: &CallArgs,
    resolution: u64,
    kernels_override: Option<Vec<KernelSpec>>,
) -> Result<HiccupsConfig> {
    let (preset_fdr, preset_hv_fold, uncapped_cluster) = match args.preset {
        CallPreset::Default => (0.1, 1.5, false),
        CallPreset::Juicer => (0.1, 0.0, true),
        CallPreset::Cooltools => (0.02, 1.5, false),
    };
    let fdr = args.fdr.unwrap_or(preset_fdr);
    let hv_fold = args.hv_fold.unwrap_or(preset_hv_fold);

    if !fdr.is_finite() || fdr <= 0.0 || fdr > 1.0 {
        bail!("--fdr must be finite and in (0, 1] (got {fdr})");
    }
    for (flag, val) in [
        ("--double-fold", args.double_fold),
        ("--single-fold", args.single_fold),
        ("--hv-fold", hv_fold),
        ("--sum-q", args.sum_q),
    ] {
        if !val.is_finite() || val < 0.0 {
            bail!("{flag} must be finite and >= 0 (got {val})");
        }
    }

    let mut cfg = HiccupsConfig::default_for_resolution(resolution);
    if let Some(kernels) = kernels_override {
        cfg.kernels = kernels;
    }

    if let Some(max_d) = args.max_dist {
        cfg.max_dist_bp = max_d;
    }
    cfg.min_dist_bp = args.min_dist;
    cfg.fdr = fdr;
    cfg.max_nans_tolerated = args.max_nans_tolerated;
    cfg.gap_radius_bins = args.gap_radius;

    let mut cluster = ClusterConfig::default_for_resolution(resolution);
    if let Some(rad) = args.cluster_radius {
        cluster.radius_bp = rad;
        cluster.max_radius_bp = rad.saturating_mul(2);
    }
    if uncapped_cluster {
        cluster.max_radius_bp = cfg.max_dist_bp.max(cluster.radius_bp);
    }
    if let Some(max_rad) = args.max_cluster_radius {
        cluster.max_radius_bp = max_rad.max(cluster.radius_bp);
    }
    cluster.sum_q_singleton = args.sum_q;
    cluster.double_fold = args.double_fold;
    cluster.single_fold = args.single_fold;
    cluster.hv_fold = hv_fold;
    cluster.sort_by_raw = !args.sort_by_balanced;
    cfg.cluster = cluster;

    Ok(cfg)
}

fn build_resolution_plan(args: &CallArgs) -> Result<Vec<(u64, HiccupsConfig)>> {
    let is_multi_res = args.resolution.len() > 1;
    let mut plan = Vec::with_capacity(args.resolution.len());

    for (idx, &res) in args.resolution.iter().enumerate() {
        let kernels_override = if args.pw.is_empty() {
            None
        } else if !is_multi_res {
            Some(
                args.pw
                    .iter()
                    .zip(args.ww.iter())
                    .map(|(&p, &w)| KernelSpec::new(p, w))
                    .collect(),
            )
        } else if args.pw.len() == 1 {
            Some(vec![KernelSpec::new(args.pw[0], args.ww[0])])
        } else {
            Some(vec![KernelSpec::new(args.pw[idx], args.ww[idx])])
        };
        plan.push((res, build_config(args, res, kernels_override)?));
    }

    plan.sort_unstable_by_key(|(res, _)| *res);
    Ok(plan)
}

fn build_multires_merge_config(
    args: &CallArgs,
    plan: &[(u64, HiccupsConfig)],
) -> MultiResMergeConfig {
    let coarse_support_min_dist_bp = args.require_coarse_support.map(|req_bp| {
        if let Some(explicit) = args.coarse_support_min_dist {
            explicit
        } else {
            plan.iter()
                .filter(|(r, _)| *r >= req_bp)
                .map(|(r_target, cfg)| {
                    let min_dist_bins = cfg
                        .min_dist_bp
                        .map(|bp| bp.div_ceil((*r_target).max(1)) as usize)
                        .unwrap_or(cfg.min_w() + 1)
                        .max(2);
                    (min_dist_bins as u64).saturating_mul(*r_target)
                })
                .min()
                .unwrap_or(0)
        }
    });

    MultiResMergeConfig {
        merge_radius_bp: args.merge_radius,
        require_coarse_support_bp: args.require_coarse_support,
        coarse_support_min_dist_bp,
    }
}

fn execute_hiccups(args: &CallArgs) -> Result<CallOutput> {
    let (is_pairs, rep_mode, min_reps) = validate_args(args)?;
    let blacklist = match &args.blacklist {
        Some(path) => {
            let bl = Blacklist::from_bed(path)
                .with_context(|| format!("failed to load blacklist BED '{}'", path.display()))?;
            info!(
                path = %path.display(),
                chroms = bl.num_chroms(),
                intervals = bl.total_intervals(),
                "Loaded genomic blacklist"
            );
            Some(bl)
        }
        None => None,
    };

    if is_pairs {
        run_pairs(args, rep_mode, min_reps, blacklist.as_ref())
    } else {
        run_cooler(args, rep_mode, min_reps, blacklist.as_ref())
    }
}

fn resolve_and_validate_cooler_chroms(
    readers: &[CoolerReader],
    requested_chroms: &[String],
) -> Result<Vec<String>> {
    let first = &readers[0];
    let res0 = first.resolution();

    for (idx, reader) in readers.iter().enumerate().skip(1) {
        if reader.resolution() != res0 {
            bail!(
                "Resolution mismatch across inputs: input 1 has {} bp, input {} has {} bp",
                res0,
                idx + 1,
                reader.resolution()
            );
        }
    }

    let target_chroms: Vec<String> = if requested_chroms.is_empty() {
        first.chroms().iter().map(|c| c.name.clone()).collect()
    } else {
        let available: HashSet<&str> = first.chroms().iter().map(|c| c.name.as_str()).collect();
        let missing: Vec<&str> = requested_chroms
            .iter()
            .map(String::as_str)
            .filter(|c| !available.contains(c))
            .collect();
        if !missing.is_empty() {
            let avail_list: Vec<&str> = first.chroms().iter().map(|c| c.name.as_str()).collect();
            bail!(
                "Chromosome(s) not found in Cooler: {} (available: {})",
                missing.join(", "),
                avail_list.join(", ")
            );
        }
        let mut seen = HashSet::new();
        requested_chroms
            .iter()
            .filter(|c| seen.insert(c.as_str()))
            .cloned()
            .collect()
    };

    if readers.len() > 1 {
        let ref_map: HashMap<&str, (u64, usize)> = first
            .chroms()
            .iter()
            .map(|c| (c.name.as_str(), (c.length, c.n_bins())))
            .collect();

        for (idx, reader) in readers.iter().enumerate().skip(1) {
            let other_map: HashMap<&str, (u64, usize)> = reader
                .chroms()
                .iter()
                .map(|c| (c.name.as_str(), (c.length, c.n_bins())))
                .collect();

            if requested_chroms.is_empty() && other_map.len() != ref_map.len() {
                let mut extra: Vec<&str> = other_map
                    .keys()
                    .copied()
                    .filter(|c| !ref_map.contains_key(c))
                    .collect();
                let mut missing: Vec<&str> = ref_map
                    .keys()
                    .copied()
                    .filter(|c| !other_map.contains_key(c))
                    .collect();
                extra.sort_unstable();
                missing.sort_unstable();
                if !extra.is_empty() || !missing.is_empty() {
                    bail!(
                        "Chromosome set mismatch between input 1 and input {} (missing: [{}], extra: [{}]); pass `-c` to specify shared chromosomes explicitly",
                        idx + 1,
                        missing.join(", "),
                        extra.join(", ")
                    );
                }
            }

            for chrom in &target_chroms {
                let (ref_len, ref_bins) = ref_map[chrom.as_str()];
                let Some(&(other_len, other_bins)) = other_map.get(chrom.as_str()) else {
                    bail!(
                        "Chromosome '{chrom}' present in input 1 is missing in input {}",
                        idx + 1
                    );
                };
                if other_len != ref_len || other_bins != ref_bins {
                    bail!(
                        "Chromosome '{chrom}' coordinate mismatch between input 1 ({ref_len} bp, {ref_bins} bins) and input {} ({other_len} bp, {other_bins} bins)",
                        idx + 1
                    );
                }
            }
        }
    }

    Ok(target_chroms)
}

fn resolve_balance_modes(args: &CallArgs) -> (Option<BalanceMode>, BalanceMode) {
    let robust = BalanceMode::Robust(resolve_robust_config(args));
    let ice = BalanceMode::Ice(IceConfig::default());
    match args.norm {
        NormMode::Auto => (None, ice),
        NormMode::Ice => (Some(ice), ice),
        NormMode::Robust => (Some(robust), robust),
    }
}

fn call_single_cooler_res(
    reader: &CoolerReader,
    target_chroms: &[String],
    cfg: &HiccupsConfig,
    weight_name: &str,
    blacklist: Option<&Blacklist>,
    forced_balance: Option<BalanceMode>,
) -> Result<Vec<LoopCall>> {
    let resolution = reader.resolution();
    let load_opts = CoolerLoadOptions {
        weight_name: weight_name.to_string(),
        max_dist_bins: cfg.required_load_dist_bins(resolution),
        default_ignore_diags: 2,
        balance_if_missing: true,
    };

    let mut caller = GenomeLoopCaller::new(cfg.clone());
    for chrom in target_chroms {
        let tc = Instant::now();
        let data = reader
            .load_chrom_with_norm(chrom, &load_opts, blacklist, forced_balance)
            .with_context(|| format!("failed to load chromosome '{chrom}'"))?;
        info!(
            chrom = %chrom,
            resolution,
            n_bins = data.matrix.n_bins,
            nnz = data.matrix.nnz(),
            csr_mb = format_args!("{:.1}", data.matrix.memory_bytes() as f64 / (1024.0 * 1024.0)),
            load_secs = format_args!("{:.3}", tc.elapsed().as_secs_f64()),
            "Loaded chromosome banded CSR"
        );
        caller.add_chrom(&data);
    }

    let mut all_loops = Vec::new();
    for res in caller.finalize() {
        all_loops.extend(res.loops);
    }
    Ok(all_loops)
}

type SurvivorSupportMap = HashMap<String, HashMap<(u32, u32), u16>>;

#[allow(clippy::too_many_arguments)]
fn call_pooled_cooler_res(
    readers: &[CoolerReader],
    target_chroms: &[String],
    cfg: &HiccupsConfig,
    weight_name: &str,
    blacklist: Option<&Blacklist>,
    raw_balance_mode: BalanceMode,
    min_rep_count: Option<f64>,
    min_reps: usize,
) -> Result<Vec<LoopCall>> {
    let resolution = readers[0].resolution();
    let load_opts = CoolerLoadOptions {
        weight_name: weight_name.to_string(),
        max_dist_bins: cfg.required_load_dist_bins(resolution),
        default_ignore_diags: 2,
        balance_if_missing: false,
    };

    let mut caller = GenomeLoopCaller::new(cfg.clone());
    let mut survivor_support: Option<SurvivorSupportMap> = min_rep_count.map(|_| HashMap::new());

    for chrom in target_chroms {
        let tc = Instant::now();
        let (first_mat, mut ignore_diags) = readers[0]
            .load_chrom_raw(chrom, &load_opts)
            .with_context(|| format!("failed to load chromosome '{chrom}' from input 1"))?;
        let mut pooled = PooledChromMatrix::from_first(first_mat, min_rep_count);

        for (r_idx, reader) in readers.iter().enumerate().skip(1) {
            let (mat, other_ignore_diags) =
                reader.load_chrom_raw(chrom, &load_opts).with_context(|| {
                    format!(
                        "failed to load chromosome '{chrom}' from input {}",
                        r_idx + 1
                    )
                })?;
            if other_ignore_diags != ignore_diags {
                warn!(
                    chrom = %chrom,
                    rep1_ignore_diags = ignore_diags,
                    rep_idx = r_idx + 1,
                    rep_ignore_diags = other_ignore_diags,
                    "Replicates disagree on ignore_diags; using conservative max"
                );
                ignore_diags = ignore_diags.max(other_ignore_diags);
            }
            pooled.add_replicate(&mat).map_err(|e| anyhow::anyhow!(e))?;
        }

        let bl_mask = blacklist.map(|bl| {
            bl.mask_for_chrom(
                chrom,
                pooled.matrix.n_bins,
                resolution,
                pooled.matrix.chrom_len_bp,
            )
        });
        let bins = balance_matrix(
            &pooled.matrix,
            raw_balance_mode.with_ignore_diags(ignore_diags),
            bl_mask.as_deref(),
        );

        info!(
            chrom = %chrom,
            resolution,
            n_reps = readers.len(),
            n_bins = pooled.matrix.n_bins,
            nnz = pooled.matrix.nnz(),
            csr_mb = format_args!("{:.1}", pooled.matrix.memory_bytes() as f64 / (1024.0 * 1024.0)),
            load_secs = format_args!("{:.3}", tc.elapsed().as_secs_f64()),
            "Pooled & balanced chromosome across replicates"
        );

        let data = ChromData {
            matrix: pooled.matrix,
            bins,
        };
        let scan = scan_chrom(&data, cfg);

        if let (Some(sup_by_chrom), Some(rep_sup)) = (&mut survivor_support, &pooled.rep_support) {
            let mut map = HashMap::new();
            for scale in &scan.scales {
                for cand in &scale.survivors {
                    map.entry((cand.i, cand.j)).or_insert_with(|| {
                        let i = cand.i as usize;
                        let start = data.matrix.row_ptr[i];
                        let end = data.matrix.row_ptr[i + 1];
                        match data.matrix.col_idx[start..end].binary_search(&cand.j) {
                            Ok(pos) => rep_sup[start + pos],
                            Err(_) => 0,
                        }
                    });
                }
            }
            sup_by_chrom.insert(chrom.clone(), map);
        }

        caller.add_scan(scan);
    }

    let mut all_loops = Vec::new();
    let results = if let Some(ref sup_by_chrom) = survivor_support {
        caller.finalize_with_seed_filter(|chrom, i, j| {
            let sup = sup_by_chrom
                .get(chrom)
                .and_then(|m| m.get(&(i, j)).copied())
                .unwrap_or(0) as usize;
            sup >= min_reps
        })
    } else {
        caller.finalize()
    };
    for res in results {
        all_loops.extend(res.loops);
    }
    Ok(all_loops)
}

fn run_cooler(
    args: &CallArgs,
    rep_mode: Option<ReplicateMode>,
    min_reps: usize,
    blacklist: Option<&Blacklist>,
) -> Result<CallOutput> {
    let is_multi_res = args.resolution.len() > 1;
    let is_multi_input = args.inputs.len() > 1;
    let (forced_balance, raw_balance_mode) = resolve_balance_modes(args);

    let mut probed_reader: Option<CoolerReader> = None;
    let plan: Vec<(u64, HiccupsConfig)> = if args.resolution.is_empty() {
        let probe = CoolerReader::open(&args.inputs[0], None)
            .with_context(|| format!("failed to open Cooler '{}'", args.inputs[0]))?;
        let res = probe.resolution();
        probed_reader = Some(probe);
        let kernels_override = if args.pw.is_empty() {
            None
        } else {
            Some(
                args.pw
                    .iter()
                    .zip(args.ww.iter())
                    .map(|(&p, &w)| KernelSpec::new(p, w))
                    .collect(),
            )
        };
        vec![(res, build_config(args, res, kernels_override)?)]
    } else {
        build_resolution_plan(args)?
    };

    if !is_multi_input && !is_multi_res {
        let (res, cfg) = &plan[0];
        let reader = match probed_reader.take() {
            Some(r) => r,
            None => CoolerReader::open(&args.inputs[0], Some(*res))
                .with_context(|| format!("failed to open Cooler '{}'", args.inputs[0]))?,
        };
        let target_chroms =
            resolve_and_validate_cooler_chroms(std::slice::from_ref(&reader), &args.chroms)?;
        let loops = call_single_cooler_res(
            &reader,
            &target_chroms,
            cfg,
            &args.weight_name,
            blacklist,
            forced_balance,
        )?;
        return Ok(CallOutput::Single(loops));
    }
    drop(probed_reader);

    let mut chrom_order: Vec<String> = Vec::new();
    for (res, _) in &plan {
        let req_res = if args.resolution.is_empty() {
            None
        } else {
            Some(*res)
        };
        let mut readers = Vec::with_capacity(args.inputs.len());
        for inp in &args.inputs {
            let r = CoolerReader::open(inp, req_res)
                .with_context(|| format!("failed to open Cooler '{inp}' at {res} bp"))?;
            readers.push(r);
        }
        let target_chroms = resolve_and_validate_cooler_chroms(&readers, &args.chroms)?;
        if chrom_order.is_empty() {
            chrom_order = target_chroms;
        }
    }

    if !is_multi_input {
        let mut per_res_calls = Vec::with_capacity(plan.len());
        for (res, cfg) in &plan {
            let reader = CoolerReader::open(&args.inputs[0], Some(*res)).with_context(|| {
                format!("failed to open Cooler '{}' at {res} bp", args.inputs[0])
            })?;
            let target_chroms =
                resolve_and_validate_cooler_chroms(std::slice::from_ref(&reader), &args.chroms)?;
            let loops = call_single_cooler_res(
                &reader,
                &target_chroms,
                cfg,
                &args.weight_name,
                blacklist,
                forced_balance,
            )?;
            per_res_calls.push((*res, loops));
        }
        let merge_cfg = build_multires_merge_config(args, &plan);
        let merged = merge_multi_resolution(per_res_calls, &chrom_order, merge_cfg);
        return Ok(CallOutput::MultiRes(merged));
    }

    match rep_mode.expect("multi-input must have resolved replicate mode") {
        ReplicateMode::Pool => {
            let mut per_res_calls = Vec::with_capacity(plan.len());
            for (res, cfg) in &plan {
                let req_res = if args.resolution.is_empty() {
                    None
                } else {
                    Some(*res)
                };
                let mut readers = Vec::with_capacity(args.inputs.len());
                for inp in &args.inputs {
                    readers.push(
                        CoolerReader::open(inp, req_res).with_context(|| {
                            format!("failed to open Cooler '{inp}' at {res} bp")
                        })?,
                    );
                }
                let target_chroms = resolve_and_validate_cooler_chroms(&readers, &args.chroms)?;
                let loops = call_pooled_cooler_res(
                    &readers,
                    &target_chroms,
                    cfg,
                    &args.weight_name,
                    blacklist,
                    raw_balance_mode,
                    args.min_rep_count,
                    min_reps,
                )?;
                per_res_calls.push((*res, loops));
            }

            if !is_multi_res {
                let (_, loops) = per_res_calls.pop().unwrap_or((0, Vec::new()));
                Ok(CallOutput::Single(loops))
            } else {
                let merge_cfg = build_multires_merge_config(args, &plan);
                let merged = merge_multi_resolution(per_res_calls, &chrom_order, merge_cfg);
                Ok(CallOutput::MultiRes(merged))
            }
        }
        ReplicateMode::Consensus => {
            let merge_cfg = build_multires_merge_config(args, &plan);
            let mut per_rep_merged: Vec<Vec<MergedLoopCall>> =
                Vec::with_capacity(args.inputs.len());

            for (rep_idx, inp) in args.inputs.iter().enumerate() {
                info!(
                    replicate = rep_idx + 1,
                    total_replicates = args.inputs.len(),
                    input = %inp,
                    "Calling replicate independently for consensus mode"
                );
                let mut per_res_calls = Vec::with_capacity(plan.len());
                for (res, cfg) in &plan {
                    let req_res = if args.resolution.is_empty() {
                        None
                    } else {
                        Some(*res)
                    };
                    let reader = CoolerReader::open(inp, req_res)
                        .with_context(|| format!("failed to open Cooler '{inp}' at {res} bp"))?;
                    let target_chroms = resolve_and_validate_cooler_chroms(
                        std::slice::from_ref(&reader),
                        &args.chroms,
                    )?;
                    let loops = call_single_cooler_res(
                        &reader,
                        &target_chroms,
                        cfg,
                        &args.weight_name,
                        blacklist,
                        forced_balance,
                    )?;
                    per_res_calls.push((*res, loops));
                }

                let rep_merged = if is_multi_res {
                    merge_multi_resolution(per_res_calls, &chrom_order, merge_cfg)
                } else {
                    let (res, loops) = per_res_calls.pop().unwrap_or((plan[0].0, Vec::new()));
                    loops
                        .into_iter()
                        .map(|call| MergedLoopCall {
                            call,
                            resolution_bp: res,
                            supporting_resolutions: vec![res],
                        })
                        .collect()
                };
                per_rep_merged.push(rep_merged);
            }

            let rep_cfg = ReplicateConsensusConfig {
                min_replicates: min_reps,
                rep_radius_bp: args.rep_radius,
            };
            let consensus = merge_replicate_consensus(per_rep_merged, &chrom_order, rep_cfg);
            Ok(CallOutput::Consensus {
                loops: consensus,
                include_multires_cols: is_multi_res,
            })
        }
    }
}

fn validate_pairs_header_consistency(
    paths: &[PathBuf],
    requested_chroms: &[String],
) -> Result<Vec<String>> {
    let mut seen_sizes: HashMap<String, u64> = HashMap::new();
    let mut header_order: Vec<String> = Vec::new();
    let mut per_file_sets: Vec<(usize, HashSet<String>)> = Vec::new();

    for (idx, path) in paths.iter().enumerate() {
        let entries = read_pairs_header_chrom_sizes(path)
            .with_context(|| format!("failed to read header from '{}'", path.display()))?;
        let mut set = HashSet::with_capacity(entries.len());
        for (chr, len) in entries {
            if let Some(&prev) = seen_sizes.get(&chr)
                && prev != len
            {
                bail!(
                    "Conflicting #chromsize for '{chr}' across .pairs inputs: {prev} vs {len} (in {})",
                    path.display()
                );
            }
            if seen_sizes.insert(chr.clone(), len).is_none() {
                header_order.push(chr.clone());
            }
            set.insert(chr);
        }
        if !set.is_empty() {
            per_file_sets.push((idx + 1, set));
        }
    }

    if per_file_sets.len() > 1 {
        let (ref_rep, ref_set) = &per_file_sets[0];
        for (rep_num, other_set) in per_file_sets.iter().skip(1) {
            if requested_chroms.is_empty() && other_set != ref_set {
                let mut missing: Vec<&str> = ref_set
                    .iter()
                    .filter(|c| !other_set.contains(*c))
                    .map(String::as_str)
                    .collect();
                let mut extra: Vec<&str> = other_set
                    .iter()
                    .filter(|c| !ref_set.contains(*c))
                    .map(String::as_str)
                    .collect();
                missing.sort_unstable();
                extra.sort_unstable();
                bail!(
                    "Chromosome set mismatch in #chromsize headers between input {ref_rep} and input {rep_num} (missing: [{}], extra: [{}]); pass `-c` to specify shared chromosomes explicitly",
                    missing.join(", "),
                    extra.join(", ")
                );
            }
            for chrom in requested_chroms {
                if !other_set.contains(chrom) {
                    bail!(
                        "Requested chromosome '{chrom}' missing from #chromsize header in input {rep_num}"
                    );
                }
            }
        }
    }

    Ok(header_order)
}

fn run_pairs(
    args: &CallArgs,
    rep_mode: Option<ReplicateMode>,
    min_reps: usize,
    blacklist: Option<&Blacklist>,
) -> Result<CallOutput> {
    if args.resolution.is_empty() {
        bail!("--resolution <bp> is required for .pairs / .pairs.gz inputs");
    }
    let is_multi_res = args.resolution.len() > 1;
    let is_multi_input = args.inputs.len() > 1;
    let (_, raw_balance_mode) = resolve_balance_modes(args);
    let plan = build_resolution_plan(args)?;

    let chrom_sizes = match &args.chrom_sizes {
        Some(p) => read_chrom_sizes(p)
            .with_context(|| format!("failed to read chrom sizes '{}'", p.display()))?,
        None => HashMap::new(),
    };

    let multi_opts = PairsMultiLoadOptions {
        resolutions: plan
            .iter()
            .map(|(res, cfg)| (*res, cfg.required_load_dist_bins(*res)))
            .collect(),
        chrom_filter: args.chroms.clone(),
        chrom_sizes,
        ice: IceConfig::default(),
    };

    let paths: Vec<PathBuf> = args.inputs.iter().map(PathBuf::from).collect();
    let mut chrom_order = validate_pairs_header_consistency(&paths, &args.chroms)?;

    if !is_multi_input {
        let by_res = load_pairs_file_multi_res_with_norm(
            &paths[0],
            &multi_opts,
            blacklist,
            raw_balance_mode,
        )
        .with_context(|| format!("failed to load pairs file '{}'", paths[0].display()))?;

        let mut per_res_calls = Vec::with_capacity(plan.len());
        for ((res, cfg), chrom_data) in plan.iter().zip(by_res) {
            let mut caller = GenomeLoopCaller::new(cfg.clone());
            for data in chrom_data {
                if !chrom_order.iter().any(|c| c == &data.matrix.chrom) {
                    chrom_order.push(data.matrix.chrom.clone());
                }
                caller.add_chrom(&data);
            }
            let mut loops = Vec::new();
            for r in caller.finalize() {
                loops.extend(r.loops);
            }
            per_res_calls.push((*res, loops));
        }

        if !is_multi_res {
            let (_, loops) = per_res_calls.pop().unwrap_or((0, Vec::new()));
            return Ok(CallOutput::Single(loops));
        }
        let merge_cfg = build_multires_merge_config(args, &plan);
        let merged = merge_multi_resolution(per_res_calls, &chrom_order, merge_cfg);
        return Ok(CallOutput::MultiRes(merged));
    }

    match rep_mode.expect("multi-input must have resolved replicate mode") {
        ReplicateMode::Pool => {
            let by_res = load_pairs_pooled_multi_res_with_norm(
                &paths,
                &multi_opts,
                blacklist,
                args.min_rep_count,
                raw_balance_mode,
            )
            .context("failed to load & pool .pairs replicate inputs")?;

            let mut per_res_calls = Vec::with_capacity(plan.len());
            for ((res, cfg), chrom_items) in plan.iter().zip(by_res) {
                let mut caller = GenomeLoopCaller::new(cfg.clone());
                let mut survivor_support: Option<SurvivorSupportMap> =
                    args.min_rep_count.map(|_| HashMap::new());

                for item in chrom_items {
                    let chrom = item.pooled.matrix.chrom.clone();
                    if !chrom_order.iter().any(|c| c == &chrom) {
                        chrom_order.push(chrom.clone());
                    }
                    let data = ChromData {
                        matrix: item.pooled.matrix,
                        bins: item.bins,
                    };
                    let scan = scan_chrom(&data, cfg);
                    if let (Some(sup_by_chrom), Some(rep_sup)) =
                        (&mut survivor_support, &item.pooled.rep_support)
                    {
                        let mut map = HashMap::new();
                        for scale in &scan.scales {
                            for cand in &scale.survivors {
                                map.entry((cand.i, cand.j)).or_insert_with(|| {
                                    let i = cand.i as usize;
                                    let start = data.matrix.row_ptr[i];
                                    let end = data.matrix.row_ptr[i + 1];
                                    match data.matrix.col_idx[start..end].binary_search(&cand.j) {
                                        Ok(pos) => rep_sup[start + pos],
                                        Err(_) => 0,
                                    }
                                });
                            }
                        }
                        sup_by_chrom.insert(chrom, map);
                    }
                    caller.add_scan(scan);
                }

                let mut loops = Vec::new();
                let results = if let Some(ref sup_by_chrom) = survivor_support {
                    caller.finalize_with_seed_filter(|chrom, i, j| {
                        let sup = sup_by_chrom
                            .get(chrom)
                            .and_then(|m| m.get(&(i, j)).copied())
                            .unwrap_or(0) as usize;
                        sup >= min_reps
                    })
                } else {
                    caller.finalize()
                };
                for r in results {
                    loops.extend(r.loops);
                }
                per_res_calls.push((*res, loops));
            }

            if !is_multi_res {
                let (_, loops) = per_res_calls.pop().unwrap_or((0, Vec::new()));
                Ok(CallOutput::Single(loops))
            } else {
                let merge_cfg = build_multires_merge_config(args, &plan);
                let merged = merge_multi_resolution(per_res_calls, &chrom_order, merge_cfg);
                Ok(CallOutput::MultiRes(merged))
            }
        }
        ReplicateMode::Consensus => {
            let merge_cfg = build_multires_merge_config(args, &plan);
            let mut per_rep_merged: Vec<Vec<MergedLoopCall>> = Vec::with_capacity(paths.len());

            for (rep_idx, path) in paths.iter().enumerate() {
                info!(
                    replicate = rep_idx + 1,
                    total_replicates = paths.len(),
                    input = %path.display(),
                    "Calling .pairs replicate independently for consensus mode"
                );
                let by_res = load_pairs_file_multi_res_with_norm(
                    path,
                    &multi_opts,
                    blacklist,
                    raw_balance_mode,
                )
                .with_context(|| format!("failed to load pairs file '{}'", path.display()))?;

                let mut per_res_calls = Vec::with_capacity(plan.len());
                for ((res, cfg), chrom_data) in plan.iter().zip(by_res) {
                    let mut caller = GenomeLoopCaller::new(cfg.clone());
                    for data in chrom_data {
                        if !chrom_order.iter().any(|c| c == &data.matrix.chrom) {
                            chrom_order.push(data.matrix.chrom.clone());
                        }
                        caller.add_chrom(&data);
                    }
                    let mut loops = Vec::new();
                    for r in caller.finalize() {
                        loops.extend(r.loops);
                    }
                    per_res_calls.push((*res, loops));
                }

                let rep_merged = if is_multi_res {
                    merge_multi_resolution(per_res_calls, &chrom_order, merge_cfg)
                } else {
                    let (res, loops) = per_res_calls.pop().unwrap_or((plan[0].0, Vec::new()));
                    loops
                        .into_iter()
                        .map(|call| MergedLoopCall {
                            call,
                            resolution_bp: res,
                            supporting_resolutions: vec![res],
                        })
                        .collect()
                };
                per_rep_merged.push(rep_merged);
            }

            let rep_cfg = ReplicateConsensusConfig {
                min_replicates: min_reps,
                rep_radius_bp: args.rep_radius,
            };
            let consensus = merge_replicate_consensus(per_rep_merged, &chrom_order, rep_cfg);
            Ok(CallOutput::Consensus {
                loops: consensus,
                include_multires_cols: is_multi_res,
            })
        }
    }
}

fn execute_deconvolve(args: &CallArgs) -> Result<usize> {
    if args.inputs.len() != 1 {
        bail!(
            "`--method deconvolve` currently expects a single input (.cool/.mcool or .pairs/.pairs.gz)"
        );
    }
    if args.resolution.len() > 1 {
        bail!(
            "`--method deconvolve` expects a single resolution (use `--method hiccups` for multi-resolution merging)"
        );
    }

    let is_pairs = is_pairs_input(&args.inputs[0]);
    let req_res = args.resolution.first().copied();
    if is_pairs && req_res.is_none() {
        bail!("--resolution <bp> is required for .pairs / .pairs.gz inputs");
    }

    let (forced_balance, raw_balance_mode) = resolve_balance_modes(args);
    let blacklist = match &args.blacklist {
        Some(path) => Some(
            Blacklist::from_bed(path)
                .with_context(|| format!("failed to load blacklist BED '{}'", path.display()))?,
        ),
        None => None,
    };

    let mut dcfg = DeconvCallConfig::default();
    if let Some(fdr) = args.fdr {
        if !fdr.is_finite() || fdr <= 0.0 || fdr > 1.0 {
            bail!("--fdr must be finite and in (0, 1] (got {fdr})");
        }
        dcfg.deconvolve.fdr = fdr;
    }

    // Open optional streamed writers for barriers and stripes so Model1D never stays in RAM.
    let mut barriers_writer: Option<BufWriter<File>> = match &args.barriers_out {
        Some(p) => {
            let mut w = BufWriter::new(
                File::create(p)
                    .with_context(|| format!("failed to create barriers BED '{}'", p.display()))?,
            );
            write_barriers_bed_header(&mut w)?;
            Some(w)
        }
        None => None,
    };
    let mut stripes_writer: Option<BufWriter<File>> = match &args.stripes_out {
        Some(p) => {
            let mut w = BufWriter::new(
                File::create(p)
                    .with_context(|| format!("failed to create stripes BED '{}'", p.display()))?,
            );
            write_stripes_bed_header(&mut w)?;
            Some(w)
        }
        None => None,
    };

    let mut all_loops: Vec<BiophysicalLoop> = Vec::new();
    let mut all_svs: Vec<SvCandidate> = Vec::new();
    let mut total_m_eff = 0usize;
    let mut barrier_id = 0usize;
    let mut stripe_id = 0usize;

    let mut process_chrom = |data: &ChromData| -> Result<()> {
        let res = call_chrom_deconvolve(data, &dcfg);
        if let Some(ref mut bw) = barriers_writer {
            write_chrom_barriers_bed(bw, &res.barriers, &mut barrier_id)?;
        }
        if let Some(ref mut sw) = stripes_writer {
            write_chrom_stripes_bed(sw, &res.chrom, res.chrom_len_bp, &res.model, &mut stripe_id)?;
        }
        total_m_eff += res.output.m_eff;
        all_loops.extend(res.output.loops);
        all_svs.extend(res.output.sv_candidates);
        Ok(())
    };

    if is_pairs {
        let res_bp = req_res.expect("checked above");
        let max_dist_bp = args.max_dist.unwrap_or(if res_bp <= 2_000 {
            2_000_000
        } else {
            10_000_000
        });
        let max_dist_bins = (max_dist_bp / res_bp).max(20) as usize;
        let chrom_sizes = match &args.chrom_sizes {
            Some(p) => read_chrom_sizes(p)
                .with_context(|| format!("failed to read chrom sizes '{}'", p.display()))?,
            None => HashMap::new(),
        };
        let multi_opts = PairsMultiLoadOptions {
            resolutions: vec![(res_bp, max_dist_bins)],
            chrom_filter: args.chroms.clone(),
            chrom_sizes,
            ice: IceConfig::default(),
        };
        let path = PathBuf::from(&args.inputs[0]);
        let mut by_res = load_pairs_file_multi_res_with_norm(
            &path,
            &multi_opts,
            blacklist.as_ref(),
            raw_balance_mode,
        )
        .with_context(|| format!("failed to load pairs file '{}'", path.display()))?;
        if let Some(chroms) = by_res.pop() {
            for data in chroms {
                process_chrom(&data)?;
            }
        }
    } else {
        let reader = CoolerReader::open(&args.inputs[0], req_res)
            .with_context(|| format!("failed to open Cooler '{}'", args.inputs[0]))?;
        let res_bp = reader.resolution();
        let max_dist_bp = args.max_dist.unwrap_or(if res_bp <= 2_000 {
            2_000_000
        } else {
            10_000_000
        });
        let max_dist_bins = (max_dist_bp / res_bp).max(20) as usize;
        let target_chroms =
            resolve_and_validate_cooler_chroms(std::slice::from_ref(&reader), &args.chroms)?;
        let load_opts = CoolerLoadOptions {
            weight_name: args.weight_name.clone(),
            max_dist_bins,
            default_ignore_diags: 2,
            balance_if_missing: true,
        };
        for chrom in &target_chroms {
            let data = reader
                .load_chrom_with_norm(chrom, &load_opts, blacklist.as_ref(), forced_balance)
                .with_context(|| format!("failed to load chromosome '{chrom}'"))?;
            process_chrom(&data)?;
        }
    }

    if let Some(mut bw) = barriers_writer {
        bw.flush()?;
    }
    if let Some(mut sw) = stripes_writer {
        sw.flush()?;
    }

    apply_global_bh_fdr(&mut all_loops, total_m_eff, dcfg.deconvolve.fdr);

    if let Some(ref sv_path) = args.sv_out {
        let mut w = BufWriter::new(
            File::create(sv_path)
                .with_context(|| format!("failed to create SV BEDPE '{}'", sv_path.display()))?,
        );
        write_sv_bedpe(&mut w, &all_svs)?;
    }

    if args.output == "-" {
        let stdout = io::stdout();
        let mut writer = BufWriter::new(stdout.lock());
        write_deconv_loops_bedpe(&mut writer, &all_loops)?;
    } else {
        let f = File::create(&args.output)
            .with_context(|| format!("failed to create output file '{}'", args.output))?;
        let mut writer = BufWriter::new(f);
        write_deconv_loops_bedpe(&mut writer, &all_loops)?;
    }

    Ok(all_loops.len())
}
