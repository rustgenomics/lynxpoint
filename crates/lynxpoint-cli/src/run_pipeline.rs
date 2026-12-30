//! End-to-end single-command 3D-genome pipeline (`lynxpoint run`):
//! `.pairs` / `.pairs.gz` -> optional `.cool`/`.mcool` (`bin`) -> balance + loop calling (`call`)
//! -> base-pair summit refinement, CTCF footprinting, extrusion polarity & 4-strand QC (`refine`).

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use tracing::info;
use tracing_subscriber::EnvFilter;

use lynxpoint_core::balance::BalancePreset;
use lynxpoint_core::bin_cool::{BinBalanceMode, BinCoolConfig, bin_pairs_to_cooler};
use lynxpoint_core::blacklist::Blacklist;
use lynxpoint_core::expected::IceConfig;
use lynxpoint_core::refine::{
    DEFAULT_CTCF_SCORE_THRESHOLD, DEFAULT_DIR_Z_THRESHOLD, DEFAULT_MIN_R250_READS,
    PairPosConvention, RefineConfig, RefineProtocol, refine_loops_from_pairs, write_refined_bedpe,
};

use crate::call_hiccups::{
    CallArgs, CallMethod, CallNormPreset, CallPreset, NormMode, run_call_core,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RunCallMethod {
    /// Automatically choose `deconvolve` for single-resolution <=2 kb, `hiccups` for >=5 kb or multi-res.
    Auto,
    /// Multi-resolution banded-CSR HiCCUPS caller.
    Hiccups,
    /// Sparse OMP PSF deconvolution + NB-LRT + 2D local guard + 1D barriers/stripes/SV quarantine.
    Deconvolve,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RunRefineProtocol {
    Auto,
    Intact,
    Microc,
}

impl From<RunRefineProtocol> for RefineProtocol {
    fn from(v: RunRefineProtocol) -> Self {
        match v {
            RunRefineProtocol::Auto => Self::Auto,
            RunRefineProtocol::Intact => Self::Intact,
            RunRefineProtocol::Microc => Self::MicroC,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RunPairPos {
    #[value(name = "5prime")]
    FivePrime,
    Junction,
}

impl From<RunPairPos> for PairPosConvention {
    fn from(v: RunPairPos) -> Self {
        match v {
            RunPairPos::FivePrime => Self::FivePrime,
            RunPairPos::Junction => Self::Junction,
        }
    }
}

#[derive(Debug, Args)]
pub struct RunArgs {
    /// Input 4DN `.pairs` / `.pairs.gz` / `.pairs.bgz` contact file
    pub pairs: PathBuf,

    /// Output path prefix (creates `<prefix>.loops.bedpe`, `<prefix>.refined.bedpe`,
    /// plus optional `<prefix>.barriers.bed`, `<prefix>.stripes.bed`, `<prefix>.sv.bedpe`,
    /// and `<prefix>.cool`/`.mcool` when `--write-cooler` is enabled)
    #[arg(short = 'o', long = "output-prefix")]
    pub output_prefix: PathBuf,

    /// Optional pre-existing `.cool`/`.mcool` URI for loop calling (skips re-binning `.pairs` for calling;
    /// `refine` still reads base-pair coordinates directly from `<PAIRS>`)
    #[arg(long = "cool")]
    pub cool: Option<String>,

    /// Bin resolution(s) in bp (comma-separated, e.g. `-r 5000` or `-r 1000,5000`; default: 5000)
    #[arg(short = 'r', long = "resolution", value_delimiter = ',', default_values_t = [5000])]
    pub resolution: Vec<u64>,

    /// Chromosomes to process (comma-separated or repeated; default: all)
    #[arg(short = 'c', long = "chroms", value_delimiter = ',')]
    pub chroms: Vec<String>,

    /// Optional two-column `.chrom.sizes` file (for `.pairs` lacking `#chromsize:` headers)
    #[arg(long = "chrom-sizes")]
    pub chrom_sizes: Option<PathBuf>,

    /// Optional BED/BED.gz genomic blacklist masked before balancing and loop calling
    #[arg(long = "blacklist")]
    pub blacklist: Option<PathBuf>,

    /// Loop calling method (`auto`, `hiccups`, or `deconvolve`; default: `auto`)
    #[arg(long = "method", value_enum, default_value_t = RunCallMethod::Auto)]
    pub method: RunCallMethod,

    /// Normalization / cis balancing mode (`robust`, `ice`, or `auto`; default: `robust`)
    #[arg(long = "norm", value_enum, default_value_t = NormMode::Robust)]
    pub norm: NormMode,

    /// Parameter preset for `--norm robust` (`diploid`, `cancer`, or `ecdna`; default: `diploid`)
    #[arg(long = "norm-preset", value_enum, default_value_t = CallNormPreset::Diploid)]
    pub norm_preset: CallNormPreset,

    /// Huber tuning constant `delta` for `--norm robust` (default: 1.345)
    #[arg(long = "huber-delta", default_value_t = 1.345)]
    pub huber_delta: f64,

    /// Override maximum multiplicative bias fold-change for `--norm robust`
    #[arg(long = "max-bias-fold")]
    pub max_bias_fold: Option<f64>,

    /// Override scale-invariant MAP L2 ridge prior on `ln(b_i)` for `--norm robust`
    #[arg(long = "bias-ridge")]
    pub bias_ridge: Option<f64>,

    /// Cooler weight column name when `--cool` + `--norm auto` is used (default: `weight`)
    #[arg(long = "weight-name", default_value = "weight")]
    pub weight_name: String,

    /// HiCCUPS threshold preset (`default`, `juicer`, or `cooltools`)
    #[arg(long = "caller-preset", value_enum, default_value_t = CallPreset::Default)]
    pub caller_preset: CallPreset,

    /// Override Benjamini–Hochberg FDR threshold
    #[arg(long = "fdr")]
    pub fdr: Option<f64>,

    /// Override maximum cis interaction distance in bp (default: 2 Mb at <=2 kb, 10 Mb at >=5 kb)
    #[arg(long = "max-dist")]
    pub max_dist: Option<u64>,

    /// Also emit a pure-Rust Cooler (`<prefix>.cool` or `<prefix>.mcool` for multi-res) with embedded balancing weights
    #[arg(long = "write-cooler")]
    pub write_cooler: bool,

    /// Exclude trans contacts when `--write-cooler` is set
    #[arg(long = "cis-only", requires = "write_cooler")]
    pub cis_only: bool,

    /// Refine footprinting protocol (`auto`, `intact`, `microc`)
    #[arg(long = "protocol", value_enum, default_value_t = RunRefineProtocol::Auto)]
    pub protocol: RunRefineProtocol,

    /// `.pairs` coordinate convention (`5prime` or `junction`)
    #[arg(long = "pair-pos", value_enum, default_value_t = RunPairPos::FivePrime)]
    pub pair_pos: RunPairPos,

    /// Restriction-enzyme Hi-C/HiChIP mode for `refine`
    #[arg(long = "restriction")]
    pub restriction: bool,

    /// Replace BEDPE anchor coordinates in `<prefix>.refined.bedpe` with `[summit - half_width, summit + half_width]`
    #[arg(long = "replace-coords")]
    pub replace_coords: bool,

    /// Half-width (bp) used when `--replace-coords` is enabled (default: 100)
    #[arg(
        long = "footprint-half-width",
        default_value_t = 100,
        requires = "replace_coords"
    )]
    pub footprint_half_width: u64,

    /// Minimum cis separation (bp) for 1D distal tracks and extrusion polarity (default: 10000)
    #[arg(long = "min-dist-1d", default_value_t = 10_000)]
    pub min_dist_1d: u64,

    /// Overwrite existing output files
    #[arg(short = 'f', long = "force")]
    pub force: bool,

    /// Number of Rayon worker threads (default: all logical cores; bit-deterministic)
    #[arg(short = 't', long = "threads")]
    pub threads: Option<usize>,

    /// Increase log verbosity (`-v` for info, `-vv` for debug)
    #[arg(short = 'v', long = "verbose", action = clap::ArgAction::Count)]
    pub verbose: u8,
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut os = prefix.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn resolve_method(args: &RunArgs) -> Result<CallMethod> {
    match args.method {
        RunCallMethod::Hiccups => Ok(CallMethod::Hiccups),
        RunCallMethod::Deconvolve => {
            if args.resolution.len() > 1 {
                bail!(
                    "`--method deconvolve` supports a single resolution; pass one `-r` or use `--method hiccups`"
                );
            }
            Ok(CallMethod::Deconvolve)
        }
        RunCallMethod::Auto => {
            if args.resolution.len() == 1 && args.resolution[0] <= 2_000 {
                Ok(CallMethod::Deconvolve)
            } else {
                Ok(CallMethod::Hiccups)
            }
        }
    }
}

pub fn run_pipeline(args: &RunArgs) -> Result<()> {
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

    if !args.pairs.exists() {
        bail!("Input pairs file '{}' does not exist", args.pairs.display());
    }
    if let Some(parent) = args.output_prefix.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        bail!(
            "Output parent directory '{}' does not exist",
            parent.display()
        );
    }

    let method = resolve_method(args)?;
    let loops_path = with_suffix(&args.output_prefix, ".loops.bedpe");
    let refined_path = with_suffix(&args.output_prefix, ".refined.bedpe");
    let barriers_path = (method == CallMethod::Deconvolve)
        .then(|| with_suffix(&args.output_prefix, ".barriers.bed"));
    let stripes_path = (method == CallMethod::Deconvolve)
        .then(|| with_suffix(&args.output_prefix, ".stripes.bed"));
    let sv_path =
        (method == CallMethod::Deconvolve).then(|| with_suffix(&args.output_prefix, ".sv.bedpe"));
    let cooler_path = if args.write_cooler {
        let ext = if args.resolution.len() > 1 {
            ".mcool"
        } else {
            ".cool"
        };
        Some(with_suffix(&args.output_prefix, ext))
    } else {
        None
    };

    if !args.force {
        for p in [&loops_path, &refined_path] {
            if p.exists() {
                bail!(
                    "Output '{}' already exists (pass --force to overwrite)",
                    p.display()
                );
            }
        }
        for p in [&barriers_path, &stripes_path, &sv_path, &cooler_path]
            .into_iter()
            .flatten()
        {
            if p.exists() {
                bail!(
                    "Output '{}' already exists (pass --force to overwrite)",
                    p.display()
                );
            }
        }
    }

    let t0 = Instant::now();
    let blacklist = match &args.blacklist {
        Some(p) => Some(
            Blacklist::from_bed(p)
                .with_context(|| format!("failed to load blacklist BED '{}'", p.display()))?,
        ),
        None => None,
    };

    // Stage 1 (optional): pure-Rust `.pairs -> .cool/.mcool` with embedded balancing
    let mut generated_cooler: Option<String> = None;
    if let Some(ref cpath) = cooler_path {
        let preset: BalancePreset = args.norm_preset.into();
        let mut robust_cfg = preset.robust_config();
        robust_cfg.huber_delta = args.huber_delta;
        if let Some(f) = args.max_bias_fold {
            robust_cfg.max_bias_fold = f;
        }
        if let Some(r) = args.bias_ridge {
            robust_cfg.bias_ridge = r;
        }
        let bin_balance = match args.norm {
            NormMode::Robust => BinBalanceMode::Robust,
            NormMode::Ice | NormMode::Auto => BinBalanceMode::Ice,
        };
        let bcfg = BinCoolConfig {
            resolutions: args.resolution.clone(),
            chrom_sizes_path: args.chrom_sizes.clone(),
            chroms: if args.chroms.is_empty() {
                None
            } else {
                Some(args.chroms.clone())
            },
            cis_only: args.cis_only,
            balance: bin_balance,
            robust_cfg,
            ice_cfg: IceConfig::default(),
            ..BinCoolConfig::default()
        };
        info!(output = %cpath.display(), "Stage 1: binning .pairs into Cooler");
        let bres = bin_pairs_to_cooler(
            std::slice::from_ref(&args.pairs),
            cpath,
            &bcfg,
            blacklist.as_ref(),
        )?;
        info!(
            output = %bres.output_path.display(),
            pairs_binned = bres.total_pairs_binned,
            elapsed_secs = format_args!("{:.3}", bres.elapsed_secs),
            "Completed Stage 1 (bin + balance)"
        );
        generated_cooler = Some(cpath.to_string_lossy().into_owned());
    }

    // Stage 2: loop calling (`hiccups` or `deconvolve`)
    let call_input = args
        .cool
        .clone()
        .or(generated_cooler.clone())
        .unwrap_or_else(|| args.pairs.to_string_lossy().into_owned());

    // When we just generated a balanced Cooler in Stage 1, reuse its embedded weights cleanly!
    let (call_norm, call_weight_name) = if generated_cooler.is_some() {
        let wname = match args.norm {
            NormMode::Robust => "robust_weight".to_string(),
            NormMode::Ice | NormMode::Auto => "weight".to_string(),
        };
        (NormMode::Auto, wname)
    } else {
        (args.norm, args.weight_name.clone())
    };

    let call_resolutions = if call_input.contains("::") {
        Vec::new()
    } else {
        args.resolution.clone()
    };

    let call_args = CallArgs {
        inputs: vec![call_input],
        output: loops_path.to_string_lossy().into_owned(),
        method,
        resolution: call_resolutions,
        chroms: args.chroms.clone(),
        pw: Vec::new(),
        ww: Vec::new(),
        max_dist: args.max_dist,
        min_dist: None,
        preset: args.caller_preset,
        fdr: args.fdr,
        double_fold: 1.75,
        single_fold: 2.0,
        hv_fold: None,
        sum_q: 0.02,
        cluster_radius: None,
        max_cluster_radius: None,
        max_nans_tolerated: 1,
        gap_radius: None,
        blacklist: args.blacklist.clone(),
        merge_radius: None,
        require_coarse_support: None,
        coarse_support_min_dist: None,
        replicate_mode: None,
        min_replicates: None,
        rep_radius: None,
        min_rep_count: None,
        weight_name: call_weight_name,
        norm: call_norm,
        norm_preset: Some(args.norm_preset),
        huber_delta: args.huber_delta,
        max_bias_fold: args.max_bias_fold,
        bias_ridge: args.bias_ridge,
        chrom_sizes: args.chrom_sizes.clone(),
        sort_by_balanced: false,
        barriers_out: barriers_path.clone(),
        stripes_out: stripes_path.clone(),
        sv_out: sv_path.clone(),
        threads: args.threads,
        verbose: args.verbose,
    };

    info!(
        method = match method {
            CallMethod::Hiccups => "hiccups",
            CallMethod::Deconvolve => "deconvolve",
        },
        output = %loops_path.display(),
        "Stage 2: calling chromatin loops"
    );
    let n_called = run_call_core(&call_args)?;

    // Stage 3: base-pair summit refinement, CTCF footprinting, extrusion polarity & 4-strand QC
    info!(
        n_loops = n_called,
        output = %refined_path.display(),
        "Stage 3: refining loops directly from .pairs"
    );
    let rcfg = RefineConfig {
        min_dist_1d_bp: args.min_dist_1d,
        protocol: args.protocol.into(),
        pair_pos: args.pair_pos.into(),
        restriction: args.restriction,
        ctcf_score_threshold: DEFAULT_CTCF_SCORE_THRESHOLD,
        dir_z_threshold: DEFAULT_DIR_Z_THRESHOLD,
        min_r250_reads: DEFAULT_MIN_R250_READS,
        replace_coords: args.replace_coords,
        footprint_half_width_bp: args.footprint_half_width,
        ..RefineConfig::default()
    };
    let refined = refine_loops_from_pairs(&loops_path, &args.pairs, &rcfg)?;
    {
        let f = File::create(&refined_path)
            .with_context(|| format!("failed to create '{}'", refined_path.display()))?;
        let mut w = BufWriter::new(f);
        write_refined_bedpe(&mut w, &refined, &rcfg)?;
        w.flush()?;
    }

    info!(
        called_loops = n_called,
        refined_loops = refined.loops.len(),
        resolved_protocol = refined.resolved_protocol.as_str(),
        pairs_read = refined.total_pairs_read,
        elapsed_secs = format_args!("{:.3}", t0.elapsed().as_secs_f64()),
        "Finished lynxpoint run"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        run: RunArgs,
    }

    #[test]
    fn auto_method_selects_deconvolve_for_fine_single_res_and_hiccups_for_coarse_or_multires() {
        let fine = TestCli::parse_from(["run", "in.pairs.gz", "-o", "out", "-r", "1000"]);
        assert_eq!(resolve_method(&fine.run).unwrap(), CallMethod::Deconvolve);

        let two_kb = TestCli::parse_from(["run", "in.pairs.gz", "-o", "out", "-r", "2000"]);
        assert_eq!(resolve_method(&two_kb.run).unwrap(), CallMethod::Deconvolve);

        let coarse = TestCli::parse_from(["run", "in.pairs.gz", "-o", "out", "-r", "5000"]);
        assert_eq!(resolve_method(&coarse.run).unwrap(), CallMethod::Hiccups);

        let multires = TestCli::parse_from(["run", "in.pairs.gz", "-o", "out", "-r", "1000,5000"]);
        assert_eq!(resolve_method(&multires.run).unwrap(), CallMethod::Hiccups);

        let bad = TestCli::parse_from([
            "run",
            "in.pairs.gz",
            "-o",
            "out",
            "-r",
            "1000,5000",
            "--method",
            "deconvolve",
        ]);
        assert!(resolve_method(&bad.run).is_err());
    }
}
