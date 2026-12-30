//! Clean end-to-end chromosome deconvolution pipeline bridging `ChromData` -> `ChromBundle`
//! (OMP PSF deconvolution, NB-LRT, 2D local guard, 1D insulation barriers, directional stripes,
//! and 50 kb SV quarantine) plus BEDPE/BED writers.

use std::io::{self, Write};

use tracing::info;

use crate::matrix::ChromData;

use super::band::{BandMatrix, BinMask, ChromBundle};
use super::deconvolve::{
    BiophysicalLoop, DeconvolveConfig, DeconvolveOutput, SvCandidate,
    deconvolve_chrom_with_insulation,
};
use super::model1d::{
    DiamondInsulation, Model1D, Model1DConfig, compute_diamond_insulation, fit_model_1d,
};
use super::psf::benjamini_hochberg_meff;

/// Top-level configuration for `lynxpoint call --method deconvolve`.
#[derive(Debug, Clone, Default)]
pub struct DeconvCallConfig {
    pub model1d: Model1DConfig,
    pub deconvolve: DeconvolveConfig,
}

/// Canonical TAD barrier call ranked by `poly_rate`-normalized sliding-diamond insulation prominence
/// while inheriting directional polarity `(tau_left, tau_right)` from `Model1D`.
#[derive(Debug, Clone)]
pub struct BarrierCall {
    pub chrom: String,
    pub start: u64,
    pub end: u64,
    pub insulation_prominence: f64,
    pub polarity: char,
    pub tau_left: f64,
    pub tau_right: f64,
    pub tau_total: f64,
    pub log2_insulation: f64,
}

/// Complete per-chromosome deconvolution result.
#[derive(Debug, Clone)]
pub struct ChromDeconvResult {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub model: Model1D,
    pub barriers: Vec<BarrierCall>,
    pub output: DeconvolveOutput,
}

/// Convert a [`ChromData`] (already loaded & balanced via `--norm robust|ice|auto` + `--blacklist`)
/// into a [`ChromBundle`] for high-resolution OMP deconvolution.
pub fn chrom_data_to_bundle(data: &ChromData) -> ChromBundle {
    let m = &data.matrix;
    let counts_f32: Vec<f32> = m.counts.iter().map(|&c| c as f32).collect();
    let matrix = BandMatrix {
        chrom: m.chrom.clone(),
        chrom_len_bp: m.chrom_len_bp,
        resolution: m.resolution,
        n_bins: m.n_bins,
        max_dist_bins: m.max_dist_bins,
        row_ptr: m.row_ptr.clone(),
        col_idx: m.col_idx.clone(),
        counts: counts_f32,
    };

    let cooler_weight: Vec<f64> = data
        .bins
        .weights
        .iter()
        .zip(data.bins.valid.iter())
        .map(|(&w, &ok)| {
            if ok && w > 0.0 && w.is_finite() {
                w
            } else {
                f64::NAN
            }
        })
        .collect();

    let mask = BinMask {
        valid: data.bins.valid.clone(),
        cooler_weight: Some(cooler_weight),
        ignore_diags: data
            .bins
            .ignore_diags
            .max(BinMask::default_ignore_diags(m.resolution)),
    };

    ChromBundle {
        matrix,
        mask,
        coarse_cis: None,
    }
}

/// Exact Li minimum-cross-entropy threshold on positive boundary prominences.
fn li_threshold(vals: &[f64]) -> f64 {
    let pos: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 1e-9)
        .collect();
    if pos.len() < 4 {
        return 0.15;
    }
    let mut t = pos.iter().sum::<f64>() / (pos.len() as f64);
    for _ in 0..50 {
        let mut s_lo = 0.0;
        let mut n_lo = 0usize;
        let mut s_hi = 0.0;
        let mut n_hi = 0usize;
        for &v in &pos {
            if v <= t {
                s_lo += v;
                n_lo += 1;
            } else {
                s_hi += v;
                n_hi += 1;
            }
        }
        if n_lo == 0 || n_hi == 0 {
            break;
        }
        let m_lo = (s_lo / (n_lo as f64)).max(1e-9);
        let m_hi = (s_hi / (n_hi as f64)).max(1e-9);
        if (m_hi - m_lo).abs() < 1e-12 {
            break;
        }
        let t_next = (m_hi - m_lo) / (m_hi.ln() - m_lo.ln());
        if !t_next.is_finite() {
            break;
        }
        let converged = (t_next - t).abs() < 1e-6;
        t = t_next;
        if converged {
            break;
        }
    }
    t.max(0.15)
}

fn detect_insulation_barriers_from(
    mat: &BandMatrix,
    m: &Model1D,
    ins: Option<&DiamondInsulation>,
) -> Vec<BarrierCall> {
    let n = mat.n_bins;
    let bp = m.resolution.max(1);
    let n_edges = n.saturating_sub(1);
    let fallback_from_tau = || -> Vec<BarrierCall> {
        let mut out = Vec::new();
        for k in 0..m.tau_left.len() {
            let tl = m.tau_left[k];
            let tr = m.tau_right[k];
            let tot = tl + tr;
            if tot <= 1e-4 {
                continue;
            }
            let pos = ((k + 1) as u64) * bp;
            let pol = if tl > tr * 1.15 {
                '+'
            } else if tr > tl * 1.15 {
                '-'
            } else {
                '.'
            };
            out.push(BarrierCall {
                chrom: mat.chrom.clone(),
                start: pos.saturating_sub(bp / 2).min(mat.chrom_len_bp),
                end: (pos + bp / 2).min(mat.chrom_len_bp),
                insulation_prominence: tot,
                polarity: pol,
                tau_left: tl,
                tau_right: tr,
                tau_total: tot,
                log2_insulation: 0.0,
            });
        }
        out
    };

    let Some(ins) = ins else {
        return fallback_from_tau();
    };
    let w_bins = ins.w_bins;
    let obs_d = &ins.obs_d;
    let exp_d = &ins.exp_d;
    let area_d = &ins.area_d;
    let max_area = ins.max_area;

    let mut log2_ins = vec![f64::NAN; n_edges];
    for k in w_bins..n_edges.saturating_sub(w_bins) {
        if area_d[k] * 2 >= max_area && exp_d[k] >= 5.0 {
            let oe = (obs_d[k] + 1.0) / (exp_d[k] + 1.0);
            log2_ins[k] = oe.ln() / std::f64::consts::LN_2;
        }
    }

    let search_r = (2 * w_bins).max(4);
    let min_flank_valid = (w_bins / 2).max(2);
    let mut cands: Vec<(usize, f64, f64)> = Vec::new();
    for k in w_bins..n_edges.saturating_sub(w_bins) {
        let sk = log2_ins[k];
        if !sk.is_finite() {
            continue;
        }
        let sl = log2_ins[k - 1];
        let sr = log2_ins[k + 1];
        if !sl.is_finite() || !sr.is_finite() || sk > sl || sk >= sr {
            continue;
        }
        let n_l_val = (k.saturating_sub(w_bins)..k)
            .filter(|&x| log2_ins[x].is_finite())
            .count();
        let n_r_val = ((k + 1)..=(k + w_bins).min(n_edges - 1))
            .filter(|&x| log2_ins[x].is_finite())
            .count();
        if n_l_val < min_flank_valid || n_r_val < min_flank_valid {
            continue;
        }
        let mut max_left = sk;
        let l_lo = k.saturating_sub(search_r);
        for l in (l_lo..k).rev() {
            let v = log2_ins[l];
            if !v.is_finite() || v < sk {
                break;
            }
            if v > max_left {
                max_left = v;
            }
        }
        let mut max_right = sk;
        let r_hi = (k + search_r).min(n_edges - 1);
        for &v in &log2_ins[(k + 1)..=r_hi] {
            if !v.is_finite() || v < sk {
                break;
            }
            if v > max_right {
                max_right = v;
            }
        }
        let left_rise = (max_left - sk).max(0.0);
        let right_rise = (max_right - sk).max(0.0);
        let prom = left_rise + right_rise;
        if prom > 0.0 && left_rise.min(right_rise) >= 0.15 * prom {
            cands.push((k, prom, sk));
        }
    }

    if cands.is_empty() {
        return fallback_from_tau();
    }

    let proms: Vec<f64> = cands.iter().map(|c| c.1).collect();
    let thr = li_threshold(&proms);
    let mut filtered: Vec<(usize, f64, f64)> = cands.into_iter().filter(|c| c.1 >= thr).collect();
    filtered.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let nms_r = ((20_000u64 / bp) as usize).clamp(2, (w_bins / 2).max(2));
    let mut taken = vec![false; n_edges];
    let mut kept: Vec<(usize, f64, f64)> = Vec::new();
    for (k, prom, sk) in filtered {
        let lo = k.saturating_sub(nms_r);
        let hi = (k + nms_r).min(n_edges - 1);
        if taken[lo..=hi].iter().any(|&t| t) {
            continue;
        }
        taken[k] = true;
        kept.push((k, prom, sk));
    }
    kept.sort_unstable_by_key(|c| c.0);

    let r_tau = ((10_000u64 / bp) as usize).clamp(1, 20);
    kept.into_iter()
        .map(|(k, prom, sk)| {
            let t_lo = k.saturating_sub(r_tau);
            let t_hi = (k + r_tau + 1).min(m.tau_left.len());
            let tl: f64 = m.tau_left[t_lo..t_hi].iter().sum();
            let tr: f64 = m.tau_right[t_lo..t_hi].iter().sum();
            let tot = tl + tr;
            let pol = if tl > tr * 1.15 {
                '+'
            } else if tr > tl * 1.15 {
                '-'
            } else {
                '.'
            };
            let pos = ((k + 1) as u64) * bp;
            BarrierCall {
                chrom: mat.chrom.clone(),
                start: pos.saturating_sub(bp / 2).min(mat.chrom_len_bp),
                end: (pos + bp / 2).min(mat.chrom_len_bp),
                insulation_prominence: prom,
                polarity: pol,
                tau_left: tl,
                tau_right: tr,
                tau_total: tot,
                log2_insulation: sk,
            }
        })
        .collect()
}

/// Run the full 1D + sparse OMP PSF deconvolution + 2D local guard pipeline on one chromosome.
pub fn call_chrom_deconvolve(data: &ChromData, cfg: &DeconvCallConfig) -> ChromDeconvResult {
    let bundle = chrom_data_to_bundle(data);
    let model = fit_model_1d(&bundle, &cfg.model1d);
    let ins = compute_diamond_insulation(&bundle.matrix, &bundle.mask, &model);
    let barriers = detect_insulation_barriers_from(&bundle.matrix, &model, ins.as_ref());
    let output = deconvolve_chrom_with_insulation(
        &bundle.matrix,
        &bundle.mask,
        &model,
        &cfg.deconvolve,
        ins.as_ref(),
    );

    let n_stripes = model.active_right_stripes.len() + model.active_left_stripes.len();
    info!(
        chrom = %bundle.matrix.chrom,
        n_bins = bundle.matrix.n_bins,
        nnz = bundle.matrix.nnz(),
        barriers = barriers.len(),
        stripes = n_stripes,
        loops = output.loops.len(),
        spikes_rejected = output.n_spikes_rejected,
        sv_blocks = output.sv_candidates.len(),
        "Completed chromosome OMP deconvolution"
    );

    ChromDeconvResult {
        chrom: bundle.matrix.chrom,
        chrom_len_bp: bundle.matrix.chrom_len_bp,
        model,
        barriers,
        output,
    }
}

/// Apply second-stage genome-wide Benjamini–Hochberg FDR across per-chromosome surviving loops.
pub fn apply_global_bh_fdr(loops: &mut Vec<BiophysicalLoop>, total_m_eff: usize, fdr: f64) {
    if loops.is_empty() {
        return;
    }
    let p_vals: Vec<f64> = loops.iter().map(|l| l.p_value).collect();
    let q_vals = benjamini_hochberg_meff(&p_vals, total_m_eff);
    let mut keep = Vec::with_capacity(loops.len());
    for (mut l, q) in loops.drain(..).zip(q_vals) {
        if q <= fdr {
            l.q_value = q;
            keep.push(l);
        }
    }
    *loops = keep;
}

/// Write deconvolved chromatin loops in clean BEDPE format (compatible with `lynxpoint refine`).
pub fn write_deconv_loops_bedpe<W: Write>(mut w: W, loops: &[BiophysicalLoop]) -> io::Result<()> {
    writeln!(
        w,
        "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\tscore\tstrand1\tstrand2\t\
         summit_obs\tsummit_mu0\tsupport_obs\tsupport_mu_null\trel_occupancy\t\
         lrt\tp_value\tq_value\thalo_deviance_frac\tcomponent_tethers"
    )?;
    for (idx, l) in loops.iter().enumerate() {
        let neg_log_q = if l.q_value > 0.0 && l.q_value.is_finite() {
            (-l.q_value.log10()).max(0.0)
        } else {
            300.0
        };
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\tloop_{}\t{:.4}\t.\t.\t\
             {:.0}\t{:.6}\t{:.0}\t{:.6}\t{:.6}\t\
             {:.4}\t{:.6e}\t{:.6e}\t{:.4}\t{}",
            l.chrom,
            l.start1,
            l.end1,
            l.chrom,
            l.start2,
            l.end2,
            idx + 1,
            neg_log_q,
            l.summit_obs,
            l.summit_mu0,
            l.support_obs,
            l.support_mu_null,
            l.rel_occupancy,
            l.lrt,
            l.p_value,
            l.q_value,
            l.halo_deviance_frac,
            l.component_tethers,
        )?;
    }
    w.flush()
}

/// Write header line for canonical TAD barriers BED output.
pub fn write_barriers_bed_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(
        w,
        "chrom\tstart\tend\tname\tinsulation_prominence\tpolarity\ttau_left\ttau_right\ttau_total\tlog2_insulation"
    )
}

/// Stream one chromosome's canonical TAD barriers in BED format.
pub fn write_chrom_barriers_bed<W: Write>(
    w: &mut W,
    barriers: &[BarrierCall],
    next_id: &mut usize,
) -> io::Result<()> {
    for b in barriers {
        *next_id += 1;
        writeln!(
            w,
            "{}\t{}\t{}\tbarrier_{}\t{:.4}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
            b.chrom,
            b.start,
            b.end,
            *next_id,
            b.insulation_prominence,
            b.polarity,
            b.tau_left,
            b.tau_right,
            b.tau_total,
            b.log2_insulation
        )?;
    }
    Ok(())
}

/// Write header line for directional 1D extrusion stripes BED output.
pub fn write_stripes_bed_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(w, "chrom\tstart\tend\tname\tgamma\tdirection\tlambda_bp")
}

/// Stream one chromosome's directional 1D extrusion stripes in coordinate-sorted BED format.
pub fn write_chrom_stripes_bed<W: Write>(
    w: &mut W,
    chrom: &str,
    chrom_len_bp: u64,
    m: &Model1D,
    next_id: &mut usize,
) -> io::Result<()> {
    let bp = m.resolution;
    let lam_bp = m.lambda_bins * (bp as f64);
    let mut entries: Vec<(u64, u64, f64, char)> =
        Vec::with_capacity(m.active_right_stripes.len() + m.active_left_stripes.len());
    for &i in &m.active_right_stripes {
        let s = ((i as u64) * bp).min(chrom_len_bp);
        let e = (s + bp).min(chrom_len_bp);
        entries.push((s, e, m.gamma_right[i], '+'));
    }
    for &j in &m.active_left_stripes {
        let s = ((j as u64) * bp).min(chrom_len_bp);
        let e = (s + bp).min(chrom_len_bp);
        entries.push((s, e, m.gamma_left[j], '-'));
    }
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.3.cmp(&b.3)));
    for (s, e, g, dir) in entries {
        *next_id += 1;
        writeln!(
            w,
            "{}\t{}\t{}\tstripe_{}\t{:.4}\t{}\t{:.0}",
            chrom, s, e, *next_id, g, dir, lam_bp
        )?;
    }
    Ok(())
}

/// Write quarantined off-diagonal SV candidate blocks in BEDPE format.
pub fn write_sv_bedpe<W: Write>(mut w: W, svs: &[SvCandidate]) -> io::Result<()> {
    writeln!(
        w,
        "chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tname\tfold\tstrand1\tstrand2\tobserved\texpected\treason"
    )?;
    for (idx, s) in svs.iter().enumerate() {
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\tsv_{}\t{:.3}\t.\t.\t{:.0}\t{:.2}\t{}",
            s.chrom,
            s.start1,
            s.end1,
            s.chrom,
            s.start2,
            s.end2,
            idx + 1,
            s.fold,
            s.observed,
            s.expected,
            s.reason
        )?;
    }
    w.flush()
}
