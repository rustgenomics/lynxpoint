# Lynxpoint

[![CI](https://github.com/rustgenomics/lynxpoint/actions/workflows/ci.yml/badge.svg)](https://github.com/rustgenomics/lynxpoint/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25722257.svg)](https://doi.org/10.5281/zenodo.25722257)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure-Rust (`#![forbid(unsafe_code)]`, zero C/HDF5 dependencies), CPU-only, bit-deterministic 3D-genome toolkit—taking raw 4DN contact pairs (`.pairs` / `.pairs.gz` / BGZF) or Coolers (`.cool` / `.mcool`) straight to balanced contact maps, chromatin loops, TAD barriers, directional extrusion stripes, and base-pair-resolved CTCF footprints, cohesin extrusion polarity, and four-strand quality control.

## Subcommands

| Subcommand | Purpose | Inputs | Primary Outputs |
|---|---|---|---|
| **`lynxpoint run`** | End-to-end pipeline (`[bin] -> balance -> call -> refine`) | `.pairs` / `.pairs.gz` (+ optional `--cool`) | `<prefix>.loops.bedpe`, `<prefix>.refined.bedpe` (+ optional `.cool`/`.mcool`, `.barriers.bed`, `.stripes.bed`, `.sv.bedpe`) |
| **`lynxpoint bin`** | Pure-Rust `.pairs` → `.cool` / multi-res `.mcool` + optional single-pass balancing | `.pairs` / `.pairs.gz` (1 or more) | Cooler v3 `.cool` or MCOOL v2 `.mcool` (gzip-6, Python `cooler`/`h5py` compatible) |
| **`lynxpoint balance`** | Pure-Rust in-place `.cool`/`.mcool` balancing (`--norm robust` Huber-IRLS or `--norm ice`) | `.cool` / `.mcool` | In-place `bins/<name>` dataset (`robust_weight` / `weight`) and/or 4-column TSV |
| **`lynxpoint call`** | Hybrid loop caller (`--method hiccups` multi-res banded-CSR or `--method deconvolve` OMP PSF + NB-LRT) | `.mcool`, `.cool`, or `.pairs`/`.pairs.gz` | BEDPE loop calls (+ optional `--barriers-out`, `--stripes-out`, `--sv-out`) |
| **`lynxpoint refine`** | Caller-agnostic base-pair anchor summits, protocol-adaptive CTCF footprints, extrusion polarity & 4-strand QC | Any 6+ col BEDPE + `.pairs`/`.pairs.gz` | Refined BEDPE (+27 columns; optional `--replace-coords`) |

---

## Installation

### Prebuilt Binaries (Linux `x86_64`/`aarch64` & macOS Apple Silicon/Intel)

Download the latest tarball from [GitHub Releases](https://github.com/rustgenomics/lynxpoint/releases):

```bash
# Example (macOS Apple Silicon):
curl -fsSL https://github.com/rustgenomics/lynxpoint/releases/latest/download/lynxpoint-v0.2.0-aarch64-apple-darwin.tar.gz \
  | tar -xz --strip-components=1 -C ~/.local/bin
```

### Cargo (Rust ≥ 1.88)

```bash
cargo install --locked lynxpoint
```

### From Source

```bash
git clone https://github.com/rustgenomics/lynxpoint.git
cd lynxpoint
cargo build --release --bin lynxpoint
./target/release/lynxpoint --help
```

*(Note: The archived `v0.1.1` tag preserves the standalone `refine`-only release cited in the Lynxpoint manuscript.)*

---

## Quick Start

### 1. End-to-End Single-Command Pipeline (`lynxpoint run`)

```bash
# Zero-Cooler 5 kb workflow (auto -> hiccups + robust cancer balancing + base-pair refine)
lynxpoint run sample.pairs.gz -o results/sample \
  -r 5000 --norm robust --norm-preset cancer --blacklist hg38-blacklist.v3.bed -t 8 -v

# High-resolution 1 kb workflow (auto -> OMP deconvolve + barriers/stripes/SV + refine)
# with optional pure-Rust .cool output containing embedded robust_weight
lynxpoint run sample.pairs.gz -o results/sample_1kb \
  -r 1000 --norm robust --norm-preset diploid --write-cooler -t 8 -v

# Multi-resolution 1 kb + 5 kb call (auto -> hiccups) + refine
lynxpoint run sample.pairs.gz -o results/sample_mr \
  -r 1000,5000 --norm robust --norm-preset cancer -t 8 -v

# Reuse an existing .mcool for calling while refining base-pair summits from .pairs.gz
lynxpoint run sample.pairs.gz --cool sample.mcool::resolutions/5000 -o results/sample \
  --norm auto --weight-name robust_weight -t 8 -v
```

### 2. Pure-Rust Cooler Binning & Zoomify (`lynxpoint bin`)

```bash
# Build a multi-resolution .mcool with embedded Huber-IRLS robust + cis ICE weights in one pass
lynxpoint bin rep1.pairs.gz rep2.pairs.gz -o sample.mcool \
  -r 1000,5000,10000,25000 --balance both --preset cancer \
  --blacklist hg38-blacklist.v3.bed -t 8 -v

# Cis-only single-resolution .cool
lynxpoint bin sample.pairs.gz -o sample_5kb.cool -r 5000 --cis-only --balance robust -t 8
```

### 3. Pure-Rust In-Place Cooler Balancing (`lynxpoint balance`)

Writes Cooler-standard chunked shuffle + deflate-6 `float64` datasets (`NaN` for masked bins, Cooler unit-marginal probability scale by default, `--raw-scale` for geometric-mean-1 raw-count scale) directly into `.cool`/`.mcool` via pure-Rust `hdf5-pure`—readable directly by Python `cooler`, `cooltools`, `Mustache`, `Peakachu`, and `h5py`.

```bash
# Robust Huber-IRLS balancing across multiple resolutions of an .mcool
lynxpoint balance sample.mcool -r 1000,5000 --preset cancer \
  --blacklist hg38-blacklist.v3.bed -n robust_weight -f -t 8 -v

# Standard damped cis Sinkhorn-Knopp ICE
lynxpoint balance sample.mcool -r 5000 --norm ice -n weight -f -t 8 -v

# Export 4-column TSV without modifying the Cooler
lynxpoint balance sample.cool --preset diploid --no-write-cooler --tsv weights.tsv -t 8
```

**Robust balancing presets (`--preset` / `--norm-preset`):**

| Preset | `--bias-ridge` | `--max-bias-fold` | Recommended Use |
|---|---:|---:|---|
| `diploid` *(default)* | `0.5` | `4.0` | Diploid Micro-C / Hi-C; strong enhancer-promoter hub protection & 1 kb denoising |
| `cancer` | `0.25` | `16.0` | Cancer / rearranged genomes with CNVs and ectopic SV blocks while preserving E-P hubs |
| `ecdna` | `0.0` | `50.0` | Extreme focal amplicons / ecDNA (≥50× local amplification) |

### 4. Hybrid Loop Calling (`lynxpoint call`)

```bash
# Fast multi-resolution banded-CSR HiCCUPS directly from .pairs.gz (or .mcool)
lynxpoint call sample.pairs.gz -r 1000,2000,5000,10000 --norm robust --norm-preset cancer \
  --blacklist hg38-blacklist.v3.bed -o loops_mr.bedpe -t 8 -v

# Replicate consensus or pooled calling across multiple inputs
lynxpoint call rep1.mcool rep2.mcool -r 5000 --replicate-mode consensus --norm robust -o consensus.bedpe -t 8
lynxpoint call rep1.pairs.gz rep2.pairs.gz -r 5000 --replicate-mode pool --min-rep-count 3 -o pooled.bedpe -t 8

# High-resolution sparse OMP PSF deconvolution + NB-LRT + 2D local guard (<=2 kb Micro-C / RCMC / E-P hubs)
# with optional standalone 1D insulation barriers, directional stripes, and 50 kb SV quarantine
lynxpoint call sample.mcool::resolutions/1000 --method deconvolve --norm robust \
  -o loops_1kb.bedpe \
  --barriers-out barriers_1kb.bed \
  --stripes-out stripes_1kb.bed \
  --sv-out sv_blocks.bedpe -t 8 -v
```

### 5. Caller-Agnostic Base-Pair Refinement & QC (`lynxpoint refine`)

Works downstream of any binned loop caller (`lynxpoint call`, `cooltools dots`, `Mustache`, `Peakachu`, `HiCCUPS`, or published 4DN/ENCODE catalogs) without ChIP-seq, motifs, or blacklists:

```bash
# Default auto-protocol refinement (intact Hi-C, Micro-C, or non-MNase guardrail)
lynxpoint refine loops.bedpe contacts.pairs.gz -o loops.refined.bedpe -t 8 -v

# Explicit protocol override (recommended for untreated vs. acute CTCF-depleted comparisons)
lynxpoint refine loops.bedpe ctcf_aid.pairs.gz --protocol intact -o ctcf_aid.refined.bedpe -t 8
lynxpoint refine loops.bedpe ctcf_aid.pairs.gz --protocol microc -o ctcf_aid.refined.bedpe -t 8

# Restriction-enzyme Hi-C (e.g., MboI / DpnII)
lynxpoint refine loops.bedpe gm12878_mboi.pairs.gz --restriction -o gm12878.refined.bedpe -t 8

# Emit 200 bp footprint-centered BEDPE coordinates directly
lynxpoint refine loops.bedpe contacts.pairs.gz --replace-coords --footprint-half-width 100 -o loops.200bp.bedpe
```

---

## Key Features & Output Formats

### `lynxpoint balance` & `lynxpoint bin`
- **Whole-chromosome Huber-IRLS (`--norm robust`):** Negative-Binomial variance-stabilized Huber-IRLS ($\sigma_{ij} = \sqrt{\mu_{ij} + 0.25\mu_{ij}^2 + 0.25}$, $\delta = 1.345$) that includes all valid zero pixels exactly via $O(n \log n)$ FFT convolution, jointly updates distance decay $E_0(d)$ and bias $b_i$, and supports scale-invariant MAP $L_2$ ridge regularization (`--bias-ridge`) plus multiplicative fold clamping (`--max-bias-fold`).
- **Damped cis ICE (`--norm ice`):** Symmetric damped Sinkhorn–Knopp (`bias /= sqrt(norm)`), preventing the 2-cycle non-convergence oscillations seen in undamped updates on sparse 1 kb maps.
- **Pure-Rust Cooler v3 / MCOOL v2 writer:** Supports `#columns:` auto-detection (6- or 7-column `.pairs`), `#chromsize:` / `--chrom-sizes`, exact integer coarsening (`zoomify`), and Cooler-compatible UTF-8 metadata attributes (`format="HDF5::Cooler"`, `HDF5::MCOOL`).

### `lynxpoint call`
- **`--method hiccups`:** Banded-CSR 4-background Juicer/`cooltools` kernel scanning with exact Poisson upper-tail BH-FDR, bounded centroid clustering, `--preset default|juicer|cooltools`, multi-resolution merging (`--require-coarse-support`), and `--replicate-mode pool|consensus`.
- **`--method deconvolve`:** Sparse OMP Rouse Brownian-bridge PSF deconvolution + NB overdispersion $\phi(d)$ + distance-stratified `TauProfile` + post-OMP 2D local guard (resolving co-localized peaks inside dense enhancer-promoter hubs and microcompartments), plus standalone `poly_rate`-normalized sliding-diamond TAD barriers (`--barriers-out`), directional extrusion stripes (`--stripes-out`), and 50 kb SV quarantine (`--sv-out`).

### `lynxpoint refine`
Appends **27 columns** to any 6+ column input BEDPE (preserving all input columns verbatim):
1. `summit1_bp`, `summit2_bp` — refined 0-based base-pair summit coordinates
2. `footprint_sharp1`, `footprint_sharp2`, `footprint_peak_ratio1`, `footprint_peak_ratio2`, `footprint_div_z1`, `footprint_div_z2`, `footprint_fwhm1_bp`, `footprint_fwhm2_bp` — strand-resolved MNase footprint diagnostics
3. `n_pairs`, `strand_chi2_p`, `same_strand_frac`, `min_iqr_bp`, `pileup_50bp_frac`, `qc_flag` — blacklist-free four-strand uniformity and 50 bp spatial pileup QC (`PASS`, `LOW_READS`, `PILEUP_ARTIFACT`, `STRAND_SKEW`, `STRAND_AND_PILEUP`, `TRANS_SKIPPED`)
4. `nuc_dipole_z1`, `nuc_dipole_z2`, `ctcf_score1`, `ctcf_score2` — protocol-adaptive CTCF footprint scores (`intact`, `microc`, `non_mnase`, `dual`)
5. `dist_dir_frac1`, `dist_dir_frac2`, `dist_dir_z1`, `dist_dir_z2`, `inferred_strand1`, `inferred_strand2` — distal ($\ge 10\text{ kb}$) functional cohesin extrusion polarity
6. `loop_class` — `STRUCTURAL`, `HYBRID`, `NON_STRUCTURAL`, `LOW_COV`, `NON_MNASE_NA`, `RESTRICTION_NA`, or `TRANS_SKIPPED`

## License

MIT License. See [LICENSE](https://github.com/rustgenomics/lynxpoint/blob/main/LICENSE).
