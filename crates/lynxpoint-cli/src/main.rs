#![forbid(unsafe_code)]

mod call_hiccups;
mod run_pipeline;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::call_hiccups::{CallArgs, run_call};
use crate::run_pipeline::{RunArgs, run_pipeline};
use lynxpoint_core::balance::{
    BalancePreset, CoolerBalanceConfig, balance_cooler, cooler_has_weight_column,
    write_cooler_weights, write_weights_tsv,
};
use lynxpoint_core::bin_cool::{BinBalanceMode, BinCoolConfig, bin_pairs_to_cooler};
use lynxpoint_core::blacklist::Blacklist;
use lynxpoint_core::expected::{BalanceMode, IceConfig};
use lynxpoint_core::io::CoolerUri;
use lynxpoint_core::refine::{
    DEFAULT_CTCF_SCORE_THRESHOLD, DEFAULT_DIR_Z_THRESHOLD, DEFAULT_MIN_R250_READS, MAX_LOOP_PAD_BP,
    PairPosConvention, RefineConfig, RefineProtocol, refine_loops_from_pairs, write_refined_bedpe,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliBalanceNorm {
    Robust,
    Ice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliBinBalance {
    None,
    Robust,
    Ice,
    Both,
}

impl From<CliBinBalance> for BinBalanceMode {
    fn from(v: CliBinBalance) -> Self {
        match v {
            CliBinBalance::None => Self::None,
            CliBinBalance::Robust => Self::Robust,
            CliBinBalance::Ice => Self::Ice,
            CliBinBalance::Both => Self::Both,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliBalancePreset {
    Diploid,
    Cancer,
    Ecdna,
}

impl From<CliBalancePreset> for BalancePreset {
    fn from(v: CliBalancePreset) -> Self {
        match v {
            CliBalancePreset::Diploid => Self::Diploid,
            CliBalancePreset::Cancer => Self::Cancer,
            CliBalancePreset::Ecdna => Self::Ecdna,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliRefineProtocol {
    Auto,
    Intact,
    Microc,
}

impl From<CliRefineProtocol> for RefineProtocol {
    fn from(v: CliRefineProtocol) -> Self {
        match v {
            CliRefineProtocol::Auto => Self::Auto,
            CliRefineProtocol::Intact => Self::Intact,
            CliRefineProtocol::Microc => Self::MicroC,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliPairPos {
    #[value(name = "5prime")]
    FivePrime,
    Junction,
}

impl From<CliPairPos> for PairPosConvention {
    fn from(v: CliPairPos) -> Self {
        match v {
            CliPairPos::FivePrime => Self::FivePrime,
            CliPairPos::Junction => Self::Junction,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "lynxpoint",
    version,
    about = "Single-pass base-pair decoding of chromatin loop anchors, CTCF footprints, and extrusion polarity from raw 3D genome reads"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Bin 4DN `.pairs` / `.pairs.gz` / `.pairs.bgz` contacts into a Cooler v3 `.cool` or
    /// multi-resolution `.mcool` HDF5 file in pure Rust, with optional single-pass balancing.
    Bin(BinArgs),

    /// Compute Cooler-compatible cis balancing weights (`--norm robust` Huber-IRLS or `--norm ice`)
    /// directly in pure Rust and write `bins/<name>` in-place into `.cool`/`.mcool` (and/or TSV).
    Balance(BalanceArgs),

    /// Call chromatin loops directly from `.mcool`, `.cool`, or `.pairs`/`.pairs.gz`
    /// (`--method hiccups` multi-res banded-CSR or `--method deconvolve` OMP PSF deconvolution).
    Call(Box<CallArgs>),

    /// Single-command end-to-end 3D-genome pipeline: `.pairs`/`.pairs.gz` -> optional `.cool`/`.mcool`
    /// -> balance + loop calling (`hiccups` or `deconvolve`) -> base-pair `refine` & QC.
    Run(Box<RunArgs>),

    /// Super-resolve loop anchors to base-pair summits, classify structural vs. non-structural
    /// loops via protocol-adaptive MNase footprints, score functional extrusion polarity, and
    /// run four-strand / sub-bin dispersion artifact QC directly from `.pairs` / `.pairs.gz`.
    Refine(RefineArgs),
}

#[derive(Debug, Args)]
struct BinArgs {
    /// One or more input 4DN `.pairs` / `.pairs.gz` / `.pairs.bgz` files (summed if multiple)
    #[arg(required = true)]
    inputs: Vec<PathBuf>,

    /// Output `.cool` or `.mcool` file path (multiple resolutions or `.mcool` extension emits MCOOL v2)
    #[arg(short = 'o', long = "output")]
    output: PathBuf,

    /// Resolution(s) in bp (comma-separated, e.g. `-r 1000,5000,10000,25000`; default: 5000)
    #[arg(short = 'r', long = "resolution", value_delimiter = ',', default_values_t = [5000])]
    resolutions: Vec<u64>,

    /// Optional two-column `.chrom.sizes` file (overrides/supplements `#chromsize:` headers)
    #[arg(long = "chrom-sizes")]
    chrom_sizes: Option<PathBuf>,

    /// Chromosomes to include (comma-separated or repeated; default: all chromosomes)
    #[arg(short = 'c', long = "chroms", value_delimiter = ',')]
    chroms: Vec<String>,

    /// Genome assembly label stored in Cooler metadata (default: parsed from `#genome_assembly:` or `"unknown"`)
    #[arg(long = "assembly")]
    assembly: Option<String>,

    /// Exclude inter-chromosomal (trans) contacts
    #[arg(long = "cis-only")]
    cis_only: bool,

    /// Optional maximum cis contact separation (bp) to store
    #[arg(long = "max-dist")]
    max_dist: Option<u64>,

    /// Force `.mcool` container format even for a single resolution
    #[arg(long = "mcool")]
    mcool: bool,

    /// Compute and embed balancing weight column(s) in the same pass (`none`, `robust`, `ice`, or `both`)
    #[arg(long = "balance", value_enum, default_value_t = CliBinBalance::None)]
    balance: CliBinBalance,

    /// Parameter preset for embedded `--balance robust|both` (`diploid`, `cancer`, or `ecdna`)
    #[arg(long = "preset", value_enum, default_value_t = CliBalancePreset::Diploid)]
    preset: CliBalancePreset,

    /// Optional BED/BED.gz blacklist masked before embedded balancing
    #[arg(long = "blacklist")]
    blacklist: Option<PathBuf>,

    /// Number of near diagonals excluded from embedded balancing (default: 2)
    #[arg(long = "ignore-diags", default_value_t = 2)]
    ignore_diags: usize,

    /// Maximum cis distance (bp) used during embedded balancing (`0` = full chromosome; default: 2 Mb / 10 Mb)
    #[arg(long = "balance-max-dist")]
    balance_max_dist: Option<u64>,

    /// Maximum multiplicative bias fold-change for embedded robust balancing (overrides `--preset`)
    #[arg(long = "max-bias-fold")]
    max_bias_fold: Option<f64>,

    /// Scale-invariant MAP L2 ridge prior strength on `ln(b_i)` for embedded robust balancing (overrides `--preset`)
    #[arg(long = "bias-ridge")]
    bias_ridge: Option<f64>,

    /// Keep geometric-mean-1 raw-count scale for robust weights instead of Cooler's mean-marginal = 1.0 scale
    #[arg(long = "raw-scale")]
    raw_scale: bool,

    /// Overwrite existing output file
    #[arg(short = 'f', long = "force")]
    force: bool,

    /// Number of Rayon worker threads (default: all logical cores)
    #[arg(short = 't', long = "threads")]
    threads: Option<usize>,

    /// Verbose progress logging
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,
}

#[derive(Debug, Args)]
struct BalanceArgs {
    /// Input Cooler URI: `.cool`, `.mcool`, or `.mcool::resolutions/<bp>`
    cool_uri: String,

    /// Resolution(s) in bp when passing `.mcool` without `::resolutions/<bp>` (comma-separated, e.g. `-r 1000,5000`)
    #[arg(short = 'r', long = "resolution", value_delimiter = ',')]
    resolutions: Vec<u64>,

    /// Chromosomes to balance (comma-separated or repeated; default: all chromosomes)
    #[arg(short = 'c', long = "chroms", value_delimiter = ',')]
    chroms: Vec<String>,

    /// Cis balancing algorithm (`robust` Huber-IRLS or `ice` Sinkhorn-Knopp)
    #[arg(long = "norm", value_enum, default_value_t = CliBalanceNorm::Robust)]
    norm: CliBalanceNorm,

    /// Parameter preset for `--norm robust` (`diploid`, `cancer`, or `ecdna`); explicit flags override preset values
    #[arg(long = "preset", value_enum, default_value_t = CliBalancePreset::Diploid)]
    preset: CliBalancePreset,

    /// Weight column name to store under `bins/` (default: `robust_weight` for robust, `weight` for ice)
    #[arg(short = 'n', long = "name")]
    name: Option<String>,

    /// Overwrite existing `bins/<name>` dataset in-place if already present
    #[arg(short = 'f', long = "force")]
    force: bool,

    /// Keep geometric-mean-1 raw-count scale for `--norm robust` instead of Cooler's mean-marginal = 1.0 scale
    #[arg(long = "raw-scale")]
    raw_scale: bool,

    /// Also (or only, with `--no-write-cooler`) write a 4-column TSV (`chrom\tstart\tend\t<name>`); `-` writes to stdout
    #[arg(long = "tsv")]
    tsv: Option<PathBuf>,

    /// Skip modifying the input `.cool`/`.mcool` file in-place (requires `--tsv`)
    #[arg(long = "no-write-cooler", requires = "tsv")]
    no_write_cooler: bool,

    /// Optional BED/BED.gz blacklist to mask overlapping bins before fitting
    #[arg(long = "blacklist")]
    blacklist: Option<PathBuf>,

    /// Number of near diagonals to exclude from balancing (default: 2)
    #[arg(long = "ignore-diags", default_value_t = 2)]
    ignore_diags: usize,

    /// Maximum cis interaction distance in bp (`0` = full chromosome; default: 2 Mb at <=2 kb, 10 Mb at >=5 kb)
    #[arg(long = "max-dist")]
    max_dist: Option<u64>,

    /// Minimum nonzero cis pixels per bin (default: 10)
    #[arg(long = "min-nnz", default_value_t = 10)]
    min_nnz: usize,

    /// Minimum cis marginal count per bin (default: 0.0)
    #[arg(long = "min-count", default_value_t = 0.0)]
    min_count: f64,

    /// Lower-tail MAD cutoff on log-marginals (default: 5.0; 0 disables)
    #[arg(long = "mad-max", default_value_t = 5.0)]
    mad_max: f64,

    /// Huber tuning constant `delta` in standardized residual space for `--norm robust` (default: 1.345)
    #[arg(long = "huber-delta", default_value_t = 1.345)]
    huber_delta: f64,

    /// Maximum multiplicative bias fold-change (`b_i in [1/fold, fold]`) for `--norm robust` (overrides `--preset`)
    #[arg(long = "max-bias-fold")]
    max_bias_fold: Option<f64>,

    /// Scale-invariant MAP L2 Gaussian prior strength on `u_i = ln(b_i)` for `--norm robust` (overrides `--preset`)
    #[arg(long = "bias-ridge")]
    bias_ridge: Option<f64>,

    /// Maximum balancing iterations (default: 50 for robust, 200 for ice)
    #[arg(long = "max-iters")]
    max_iters: Option<usize>,

    /// Convergence tolerance (default: 1e-4 for robust, 1e-5 for ice)
    #[arg(long = "tol")]
    tol: Option<f64>,

    /// Number of Rayon worker threads (default: all logical cores; output is bit-deterministic)
    #[arg(short = 't', long = "threads")]
    threads: Option<usize>,

    /// Verbose progress logging
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,
}

#[derive(Debug, Args)]
struct RefineArgs {
    /// Input loop calls BEDPE/TSV (6+ columns from cooltools, Mustache, Peakachu, HiCCUPS, or 4DN catalogs)
    bedpe: PathBuf,

    /// Input 4DN `.pairs` / `.pairs.gz` / `.pairs.bgz` contact file
    pairs: PathBuf,

    /// Output refined BEDPE path (`-` writes to stdout)
    #[arg(short = 'o', long = "output", default_value = "-")]
    output: PathBuf,

    /// Protocol regime for CTCF footprinting and dipole summit centering (`auto`, `intact`, `microc`; overridden by `--restriction`, while `dual` and `non_mnase` are auto-resolved only)
    #[arg(long = "protocol", value_enum, default_value_t = CliRefineProtocol::Auto)]
    protocol: CliRefineProtocol,

    /// Coordinate convention in `.pairs` (`5prime` standard 4DN/pairtools or `junction` 3' ligation junction)
    #[arg(long = "pair-pos", value_enum, default_value_t = CliPairPos::FivePrime)]
    pair_pos: CliPairPos,

    /// Restriction-enzyme Hi-C/HiChIP/PCHi-C mode: preserves 4-strand QC and extrusion polarity,
    /// disables cut-site `PILEUP_ARTIFACT` flags, and sets `loop_class=RESTRICTION_NA`
    #[arg(long = "restriction")]
    restriction: bool,

    /// Per-anchor CTCF footprint score threshold for STRUCTURAL/HYBRID/NON_STRUCTURAL classification
    #[arg(long = "ctcf-threshold", default_value_t = DEFAULT_CTCF_SCORE_THRESHOLD)]
    ctcf_threshold: f64,

    /// Minimum `|dist_dir_z|` (> 0) threshold for assigning `+`/`-` inferred CTCF strand (`.` below)
    #[arg(long = "dir-z-threshold", default_value_t = DEFAULT_DIR_Z_THRESHOLD)]
    dir_z_threshold: f64,

    /// Minimum distal reads in `±250 bp` around the footprint center (gates both `LOW_COV` and calibration/auto-protocol anchor selection)
    #[arg(long = "min-r250", default_value_t = DEFAULT_MIN_R250_READS)]
    min_r250: f64,

    /// Replace `start1/end1` and `start2/end2` with `[summit - half_width, summit + half_width]`
    #[arg(long = "replace-coords")]
    replace_coords: bool,

    /// Half-width (bp) used when `--replace-coords` is enabled (default: 100 -> 200 bp anchors)
    #[arg(
        long = "footprint-half-width",
        default_value_t = 100,
        requires = "replace_coords"
    )]
    footprint_half_width: u64,

    /// Minimum cis separation (bp) for 1D distal tracks, extrusion polarity, and short- vs. long-range summit estimation (default: 10000)
    #[arg(long = "min-dist-1d", default_value_t = 10_000)]
    min_dist_1d: u64,

    /// Explicit padding (bp, <= 20000) around each anchor for per-loop 2D pair collection (default: 0 for >=4 kb, 1000 for <4 kb)
    #[arg(long = "loop-pad")]
    loop_pad: Option<u64>,

    /// Gaussian smoothing width σ (bp) for summit localization (default: 150)
    #[arg(long = "smooth-sigma-bp", default_value_t = 150.0)]
    smooth_sigma_bp: f64,

    /// Number of Rayon worker threads (default: all logical cores; output is bit-deterministic)
    #[arg(short = 't', long = "threads")]
    threads: Option<usize>,

    /// Verbose progress logging
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,
}

fn canonicalize_target_path(path: &Path) -> Option<PathBuf> {
    if let Ok(c) = std::fs::canonicalize(path) {
        return Some(c);
    }
    let fname = path.file_name()?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let c_parent = std::fs::canonicalize(parent).ok()?;
    Some(c_parent.join(fname))
}

fn validate_refine_output_path(output: &Path, inputs: &[&Path]) -> Result<()> {
    if output.as_os_str() == "-" {
        return Ok(());
    }
    if output.is_dir() {
        bail!(
            "Output path '{}' is a directory, not a file",
            output.display()
        );
    }
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        bail!(
            "Output parent directory '{}' does not exist",
            parent.display()
        );
    }
    if let Some(out_canon) = canonicalize_target_path(output) {
        for inp in inputs {
            if let Ok(inp_canon) = std::fs::canonicalize(inp)
                && out_canon == inp_canon
            {
                bail!(
                    "Output path '{}' resolves to the same file as input '{}'; refusing to overwrite input in place",
                    output.display(),
                    inp.display()
                );
            }
        }
    }
    Ok(())
}

fn run_refine(args: &RefineArgs) -> Result<()> {
    let level = if args.verbose { "info" } else { "warn" };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)),
        )
        .with_target(true)
        .init();

    if let Some(t) = args.threads {
        if t == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .context("Failed to initialize Rayon thread pool")?;
    }
    if !args.smooth_sigma_bp.is_finite()
        || args.smooth_sigma_bp <= 0.0
        || args.smooth_sigma_bp > 5_000.0
    {
        bail!(
            "--smooth-sigma-bp must be finite and in (0, 5000], got {}",
            args.smooth_sigma_bp
        );
    }
    if !args.ctcf_threshold.is_finite() {
        bail!(
            "--ctcf-threshold must be finite, got {}",
            args.ctcf_threshold
        );
    }
    if !args.dir_z_threshold.is_finite() || args.dir_z_threshold <= 0.0 {
        bail!(
            "--dir-z-threshold must be finite and > 0, got {}",
            args.dir_z_threshold
        );
    }
    if !args.min_r250.is_finite() || args.min_r250 < 0.0 {
        bail!("--min-r250 must be finite and >= 0, got {}", args.min_r250);
    }
    if args.replace_coords && args.footprint_half_width == 0 {
        bail!("--footprint-half-width must be >= 1 when --replace-coords is set");
    }
    if let Some(pad) = args.loop_pad
        && pad > MAX_LOOP_PAD_BP
    {
        bail!("--loop-pad ({pad}) must be <= {MAX_LOOP_PAD_BP} bp");
    }

    validate_refine_output_path(&args.output, &[&args.bedpe, &args.pairs])?;

    let t0 = Instant::now();
    let cfg = RefineConfig {
        min_dist_1d_bp: args.min_dist_1d,
        loop_pad_bp: args.loop_pad,
        smooth_sigma_bp: args.smooth_sigma_bp,
        protocol: args.protocol.into(),
        pair_pos: args.pair_pos.into(),
        restriction: args.restriction,
        ctcf_score_threshold: args.ctcf_threshold,
        dir_z_threshold: args.dir_z_threshold,
        min_r250_reads: args.min_r250,
        replace_coords: args.replace_coords,
        footprint_half_width_bp: args.footprint_half_width,
        ..RefineConfig::default()
    };

    let out = refine_loops_from_pairs(&args.bedpe, &args.pairs, &cfg)?;
    if args.output.as_os_str() != "-" {
        let f = File::create(&args.output)
            .with_context(|| format!("Failed to create output '{}'", args.output.display()))?;
        let mut w = BufWriter::new(f);
        write_refined_bedpe(&mut w, &out, &cfg)?;
        w.flush()?;
    } else {
        let stdout = std::io::stdout();
        let mut w = BufWriter::new(stdout.lock());
        write_refined_bedpe(&mut w, &out, &cfg)?;
        w.flush()?;
    }

    info!(
        total_loops = out.loops.len(),
        total_pairs_read = out.total_pairs_read,
        cis_pairs_matched_2d = out.cis_pairs_matched_2d,
        resolved_protocol = out.resolved_protocol.as_str(),
        lib_flank_med_bin = format_args!("{:.3}", out.lib_flank_med_bin),
        elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
        "Finished lynxpoint refine"
    );
    Ok(())
}

fn run_balance(args: &BalanceArgs) -> Result<()> {
    let level = if args.verbose { "info" } else { "warn" };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)),
        )
        .with_target(true)
        .init();

    if let Some(t) = args.threads {
        if t == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .context("Failed to initialize Rayon thread pool")?;
    }

    if !args.min_count.is_finite() || args.min_count < 0.0 {
        bail!("--min-count must be finite and >= 0");
    }
    if !args.mad_max.is_finite() || args.mad_max < 0.0 {
        bail!("--mad-max must be finite and >= 0");
    }
    if !args.huber_delta.is_finite() || args.huber_delta <= 0.0 {
        bail!("--huber-delta must be finite and > 0");
    }
    if let Some(f) = args.max_bias_fold
        && (!f.is_finite() || f < 1.0)
    {
        bail!("--max-bias-fold must be finite and >= 1.0");
    }
    if let Some(r) = args.bias_ridge
        && (!r.is_finite() || r < 0.0)
    {
        bail!("--bias-ridge must be finite and >= 0.0");
    }
    if let Some(tol) = args.tol
        && (!tol.is_finite() || tol <= 0.0)
    {
        bail!("--tol must be finite and > 0");
    }

    let weight_name = args.name.clone().unwrap_or_else(|| match args.norm {
        CliBalanceNorm::Robust => "robust_weight".to_string(),
        CliBalanceNorm::Ice => "weight".to_string(),
    });

    let mode = match args.norm {
        CliBalanceNorm::Robust => {
            let preset: BalancePreset = args.preset.into();
            let mut rc = preset.robust_config();
            rc.ignore_diags = args.ignore_diags;
            rc.min_nnz = args.min_nnz;
            rc.min_count = args.min_count;
            rc.mad_max = args.mad_max;
            rc.huber_delta = args.huber_delta;
            if let Some(f) = args.max_bias_fold {
                rc.max_bias_fold = f;
            }
            if let Some(r) = args.bias_ridge {
                rc.bias_ridge = r;
            }
            if let Some(it) = args.max_iters {
                rc.max_iters = it;
            }
            if let Some(tol) = args.tol {
                rc.tol = tol;
            }
            BalanceMode::Robust(rc)
        }
        CliBalanceNorm::Ice => {
            let mut ic = IceConfig {
                ignore_diags: args.ignore_diags,
                min_nnz: args.min_nnz,
                min_count: args.min_count,
                mad_max: args.mad_max,
                ..IceConfig::default()
            };
            if let Some(it) = args.max_iters {
                ic.max_iters = it;
            }
            if let Some(tol) = args.tol {
                ic.tol = tol;
            }
            BalanceMode::Ice(ic)
        }
    };

    let blacklist = match args.blacklist {
        Some(ref path) => Some(
            Blacklist::from_bed(path)
                .with_context(|| format!("Failed to load blacklist '{}'", path.display()))?,
        ),
        None => None,
    };

    let resolutions: Vec<Option<u64>> = if args.resolutions.is_empty() {
        vec![None]
    } else {
        if args.cool_uri.contains("::") {
            bail!(
                "Cannot combine --resolution with an explicit Cooler group URI '{}'",
                args.cool_uri
            );
        }
        if args.resolutions.len() > 1 && args.tsv.is_some() {
            bail!("--tsv cannot be combined with multiple --resolution values");
        }
        args.resolutions.iter().copied().map(Some).collect()
    };

    let chroms_opt = if args.chroms.is_empty() {
        None
    } else {
        Some(args.chroms.clone())
    };

    let cfg = CoolerBalanceConfig {
        mode,
        max_dist_bp: args.max_dist,
        weight_name: weight_name.clone(),
        force: args.force,
        raw_scale: args.raw_scale,
        chroms: chroms_opt,
    };

    for res_opt in resolutions {
        let parsed_uri = CoolerUri::parse(&args.cool_uri, res_opt)?;
        if !args.no_write_cooler
            && !args.force
            && cooler_has_weight_column(&parsed_uri, &weight_name)?
        {
            let grp = if parsed_uri.group.is_empty() {
                "bins".to_string()
            } else {
                format!("{}/bins", parsed_uri.group)
            };
            bail!(
                "Weight column '{grp}/{weight_name}' already exists in '{}' (pass --force to overwrite or --name <col>)",
                parsed_uri.path.display()
            );
        }

        let result = balance_cooler(&args.cool_uri, res_opt, &cfg, blacklist.as_ref())?;

        if !args.no_write_cooler {
            write_cooler_weights(&result.uri, &result.weights, &cfg)?;
        }

        if let Some(ref tsv_path) = args.tsv {
            if tsv_path.as_os_str() != "-" {
                let f = File::create(tsv_path).with_context(|| {
                    format!("Failed to create TSV output '{}'", tsv_path.display())
                })?;
                let mut w = BufWriter::new(f);
                write_weights_tsv(&mut w, &result, &weight_name)?;
                w.flush()?;
            } else {
                let stdout = std::io::stdout();
                let mut w = BufWriter::new(stdout.lock());
                write_weights_tsv(&mut w, &result, &weight_name)?;
                w.flush()?;
            }
        }

        info!(
            resolution = result.resolution,
            weight_name = %weight_name,
            chroms_balanced = result.n_chroms_balanced,
            valid_bins = result.n_bins_valid,
            masked_bins = result.n_bins_masked,
            wrote_cooler = !args.no_write_cooler,
            elapsed_secs = format_args!("{:.3}", result.elapsed_secs),
            "Finished lynxpoint balance"
        );
    }

    Ok(())
}

fn run_bin(args: &BinArgs) -> Result<()> {
    let level = if args.verbose { "info" } else { "warn" };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level)),
        )
        .with_target(true)
        .init();

    if let Some(t) = args.threads {
        if t == 0 {
            bail!("--threads must be >= 1");
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .context("Failed to initialize Rayon thread pool")?;
    }

    if args.output.exists() && !args.force {
        bail!(
            "Output '{}' already exists (pass --force to overwrite)",
            args.output.display()
        );
    }
    if let Some(f) = args.max_bias_fold
        && (!f.is_finite() || f < 1.0)
    {
        bail!("--max-bias-fold must be finite and >= 1.0");
    }
    if let Some(r) = args.bias_ridge
        && (!r.is_finite() || r < 0.0)
    {
        bail!("--bias-ridge must be finite and >= 0.0");
    }

    let preset: BalancePreset = args.preset.into();
    let mut robust_cfg = preset.robust_config();
    robust_cfg.ignore_diags = args.ignore_diags;
    if let Some(f) = args.max_bias_fold {
        robust_cfg.max_bias_fold = f;
    }
    if let Some(r) = args.bias_ridge {
        robust_cfg.bias_ridge = r;
    }

    let ice_cfg = IceConfig {
        ignore_diags: args.ignore_diags,
        ..IceConfig::default()
    };

    let blacklist = match args.blacklist {
        Some(ref path) => Some(
            Blacklist::from_bed(path)
                .with_context(|| format!("Failed to load blacklist '{}'", path.display()))?,
        ),
        None => None,
    };

    let cfg = BinCoolConfig {
        resolutions: args.resolutions.clone(),
        chrom_sizes_path: args.chrom_sizes.clone(),
        chroms: if args.chroms.is_empty() {
            None
        } else {
            Some(args.chroms.clone())
        },
        assembly: args.assembly.clone(),
        cis_only: args.cis_only,
        max_dist_bp: args.max_dist,
        force_mcool: args.mcool,
        balance: args.balance.into(),
        robust_cfg,
        ice_cfg,
        balance_max_dist_bp: args.balance_max_dist,
        raw_scale: args.raw_scale,
        ..BinCoolConfig::default()
    };

    let res = bin_pairs_to_cooler(&args.inputs, &args.output, &cfg, blacklist.as_ref())?;
    info!(
        output = %res.output_path.display(),
        format = if res.is_mcool { "mcool" } else { "cool" },
        n_chroms = res.n_chroms,
        pairs_read = res.total_pairs_read,
        pairs_binned = res.total_pairs_binned,
        resolutions = res.resolutions.len(),
        elapsed_secs = format_args!("{:.3}", res.elapsed_secs),
        "Finished lynxpoint bin"
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Bin(ref args) => run_bin(args),
        Commands::Balance(ref args) => run_balance(args),
        Commands::Call(ref args) => run_call(args),
        Commands::Run(ref args) => run_pipeline(args),
        Commands::Refine(ref args) => run_refine(args),
    }
}
