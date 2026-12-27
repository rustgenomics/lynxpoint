#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use tracing::info;
use tracing_subscriber::EnvFilter;

use lynxpoint_core::refine::{
    DEFAULT_CTCF_SCORE_THRESHOLD, DEFAULT_DIR_Z_THRESHOLD, DEFAULT_MIN_R250_READS, MAX_LOOP_PAD_BP,
    PairPosConvention, RefineConfig, RefineProtocol, refine_loops_from_pairs, write_refined_bedpe,
};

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
    /// Super-resolve loop anchors to base-pair summits, classify structural vs. non-structural
    /// loops via protocol-adaptive MNase footprints, score functional extrusion polarity, and
    /// run four-strand / sub-bin dispersion artifact QC directly from `.pairs` / `.pairs.gz`.
    Refine(RefineArgs),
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Refine(ref args) => run_refine(args),
    }
}
