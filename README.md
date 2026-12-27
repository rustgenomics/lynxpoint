# Lynxpoint

Single-pass, memory-bounded Rust framework for base-pair decoding of chromatin loop anchors, protocol-adaptive CTCF footprints, cohesin extrusion polarity, and four-strand quality control directly from raw 3D genome contact pairs (`.pairs` / `.pairs.gz` / BGZF).

Lynxpoint operates downstream of any binned loop caller (`cooltools dots`, `Mustache`, `Peakachu`, `HiCCUPS`, or published 4DN/ENCODE loop catalogs) without ChIP-seq, sequence motifs, or blacklists.

## Features (`lynxpoint refine`)

- **Base-pair anchor summit refinement:** Hybrid 1D distal ($\ge 10\text{ kb}$) $\times$ per-loop 2D KDE ($\sigma = 150\text{ bp}$) summit localization at 10 bp resolution, plus 10-lobe nucleosome-array fine-centering in Micro-C.
- **Protocol auto-detection (`auto`):** Automatically calibrates flanking background and resolves:
  - `intact` — ENCODE4 intact Hi-C and lighter-digested Micro-C (inner cleavage walls at $\pm[15, 75)\text{ bp}$ gated by depth-invariant sharpness and FWHM).
  - `microc` — deep mononucleosome Micro-C (zero-shape 10-lobe matched filter combining the central 80 bp sub-nucleosomal CTCF particle with phased $\pm 1$ and $\pm 2$ nucleosomes).
  - `non_mnase` — automatic guardrail for DNase I Hi-C, restriction Hi-C, degraded solid tissues, or global CTCF depletion (suppresses footprint calls while retaining summits, polarity, and four-strand QC).
  - `dual` — per-anchor fallback when fewer than 20 covered calibration anchors are available.
- **Functional cohesin extrusion polarity:** Measures distal ($\ge 10\text{ kb}$) rightward-versus-leftward mate asymmetry within $\pm 150\text{ bp}$ of each refined summit (`dist_dir_frac`, `dist_dir_z`, and $|z| \ge 2.0$-gated `inferred_strand`).
- **Blacklist-free pre-calibration QC:** Evaluates per-loop four-strand uniformity ($\chi^2_3$ + same-strand deviation) and 50 bp spatial pileup dispersion (`--restriction` disables cut-site pileup flags for restriction-enzyme Hi-C/HiChIP/PCHi-C).
- **Fast, memory-bounded, thread-deterministic:** Pure Rust (`#![forbid(unsafe_code)]`), parallel BGZF inflation via `zlib-rs`, memory proportional to padded anchor territory (observed peak <1.6 GB RSS on 3.2 billion pairs / 141k loops), and bit-identical output across `--threads` on a given platform.

## Installation

### From crates.io

```bash
cargo install --locked lynxpoint
```

### Prebuilt binaries

Download portable `x86_64` / `aarch64` Linux (`glibc >= 2.34`) and macOS tarballs from [GitHub Releases](https://github.com/rustgenomics/lynxpoint/releases).

### From source (Rust ≥ 1.88)

```bash
git clone https://github.com/rustgenomics/lynxpoint.git
cd lynxpoint
cargo build --release --bin lynxpoint
./target/release/lynxpoint --version
```

## Quick Start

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

## CLI Options (`lynxpoint refine`)

| Flag | Default | Description |
|---|---|---|
| `<BEDPE>` | required | Input 6+ column loop BEDPE/TSV (original columns preserved verbatim) |
| `<PAIRS>` | required | Input 4DN `.pairs`, `.pairs.gz`, or BGZF contact file |
| `-o, --output <PATH>` | `-` (stdout) | Output refined BEDPE path |
| `--protocol <MODE>` | `auto` | Protocol regime: `auto`, `intact`, or `microc` |
| `--pair-pos <CONV>` | `5prime` | Read-end coordinate convention: `5prime` (standard 4DN/pairtools) or `junction` |
| `--restriction` | `false` | Restriction-enzyme Hi-C mode (disables cut-site pileup flags, sets `RESTRICTION_NA`) |
| `--ctcf-threshold <F>` | `1.55` | Per-anchor `ctcf_score` cutoff for `STRUCTURAL` / `HYBRID` / `NON_STRUCTURAL` |
| `--dir-z-threshold <F>` | `2.0` | Minimum `\|dist_dir_z\|` required to assign `+`/`-` `inferred_strand` |
| `--min-r250 <F>` | `30.0` | Minimum distal reads in `±250 bp` before classifying as `LOW_COV` |
| `--min-dist-1d <BP>` | `10000` | Minimum cis separation for 1D distal anchor tracks |
| `--loop-pad <BP>` | auto | Padding around anchors for 2D pair collection (`0` for ≥4 kb, `1000` for <4 kb) |
| `--smooth-sigma-bp <F>` | `150.0` | Gaussian smoothing $\sigma$ (bp) for summit localization |
| `--replace-coords` | `false` | Replace input anchor intervals with `[summit - half_width, summit + half_width]` |
| `--footprint-half-width <BP>` | `100` | Half-width (bp) used with `--replace-coords` |
| `-t, --threads <N>` | all cores | Rayon worker thread count (output is bit-identical across thread counts) |
| `-v, --verbose` | `false` | Emit calibration and runtime diagnostics to stderr |

## Input & Output Conventions

- **Input BEDPE:** Standard 0-based half-open intervals with at least 6 tab-separated columns and uniform column count across all data rows. Comment lines (`#...`) are dropped except the first `#`-prefixed row with ≥6 columns, which is used as the output header (leading `#` stripped); if no header is present, one is synthesized (`chrom1..end2`, `col7..`).
- **Input `.pairs`:** Standard 4DN `.pairs` / `.pairs.gz` / BGZF format with 1-based positions and `#columns:` header recommended (chromosome names must match the BEDPE exactly, e.g., `chr1` vs `1`; `+`/`-` strand columns are required for CTCF footprinting and four-strand QC).
- **Output:** Always begins with an un-prefixed header row preserving all original BEDPE columns verbatim followed by 27 appended columns:

1. `summit1_bp`, `summit2_bp` — refined 0-based base-pair summit coordinates
2. `footprint_sharp1`, `footprint_sharp2` — local 1D footprint sharpness
3. `footprint_peak_ratio1`, `footprint_peak_ratio2` — narrow-to-wide ($\sigma = 60/150\text{ bp}$) local peak ratio
4. `footprint_div_z1`, `footprint_div_z2` — intact inner $\pm 40\text{ bp}$ cleavage-wall strand dipole ($z_{\text{in}}$)
5. `footprint_fwhm1_bp`, `footprint_fwhm2_bp` — scale-invariant footprint FWHM (bp)
6. `n_pairs` — 2D read pairs inside the padded loop box
7. `strand_chi2_p` — four-strand ligation uniformity $\chi^2_3$ upper-tail $p$-value
8. `same_strand_frac` — fraction of stranded pairs in `++` or `--` orientations
9. `min_iqr_bp` — minimum 2D anchor interquartile range across both loop ends (bp)
10. `pileup_50bp_frac` — maximum fraction of loop pairs in any contiguous 50 bp window
11. `qc_flag` — `PASS`, `LOW_READS`, `PILEUP_ARTIFACT`, `STRAND_SKEW`, `STRAND_AND_PILEUP`, or `TRANS_SKIPPED`
12. `nuc_dipole_z1`, `nuc_dipole_z2` — 10-lobe Micro-C nucleosome + sub-nucleosomal dipole ($z_{10}$)
13. `ctcf_score1`, `ctcf_score2` — depth-normalized, protocol-adaptive CTCF footprint score
14. `dist_dir_frac1`, `dist_dir_frac2` — Laplace-smoothed rightward distal mate fraction
15. `dist_dir_z1`, `dist_dir_z2` — signed distal extrusion polarity $z$-score
16. `inferred_strand1`, `inferred_strand2` — gated *de novo* CTCF orientation (`+`, `-`, or `.`)
17. `loop_class` — `STRUCTURAL`, `HYBRID`, `NON_STRUCTURAL`, `LOW_COV`, `NON_MNASE_NA`, `RESTRICTION_NA`, or `TRANS_SKIPPED`

## License

MIT License. See [LICENSE](https://github.com/rustgenomics/lynxpoint/blob/main/LICENSE).
