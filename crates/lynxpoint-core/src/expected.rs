//! Distance-dependent cis expected contact curve, ICE matrix balancing,
//! and deterministic Huber-IRLS robust cis balancing.

use rayon::prelude::*;

use crate::matrix::{BinMetadata, ChromMatrix};

/// 1D cis-diagonal expected balanced contact frequency `E(d)` for `0 <= d <= max_d`.
#[derive(Debug, Clone)]
pub struct ExpectedCurve {
    /// Expected balanced contact frequency at distance `d` bins.
    /// Diagonals `< ignore_diags` have value `0.0`; diagonals `>= ignore_diags`
    /// with zero valid pairs (`valid_pairs[d] == 0`) have value `f64::NAN`.
    pub values: Vec<f64>,
    /// Number of valid `(i, i + d)` bin pairs on diagonal `d`.
    pub valid_pairs: Vec<u64>,
    /// Sum of balanced contacts on diagonal `d` across valid bin pairs.
    pub balanced_sums: Vec<f64>,
    /// Ignored near-diagonal count (e.g. `2` means `d = 0, 1` are zeroed/masked).
    pub ignore_diags: usize,
}

impl ExpectedCurve {
    /// Compute exact cis-diagonal expected values up to `max_d` bins.
    ///
    /// Uses bitset-accelerated popcount (`O(max_d * n_bins / 64)`) to count exact
    /// valid `(i, i + d)` bin pairs, matching Cooler / `cooltools.expected_cis`
    /// (`balanced.sum / n_valid`).
    pub fn compute(matrix: &ChromMatrix, bins: &BinMetadata, max_d: usize) -> Self {
        let n = matrix.n_bins;
        let max_d = max_d.min(matrix.max_dist_bins).min(n.saturating_sub(1));
        let ignore_diags = bins.ignore_diags;

        let mut balanced_sums = vec![0.0f64; max_d + 1];
        for i in 0..n {
            if !bins.valid[i] {
                continue;
            }
            let wi = bins.weights[i];
            let (cols, counts) = matrix.row(i);
            for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                let j = j_u32 as usize;
                let d = j - i;
                if d > max_d {
                    break;
                }
                if d >= ignore_diags && bins.valid[j] {
                    balanced_sums[d] += c * wi * bins.weights[j];
                }
            }
        }

        let valid_pairs = count_valid_pairs_bitset(&bins.valid, max_d);
        let mut values = vec![0.0f64; max_d + 1];
        for d in ignore_diags..=max_d {
            if valid_pairs[d] > 0 {
                values[d] = balanced_sums[d] / (valid_pairs[d] as f64);
            } else {
                values[d] = f64::NAN;
            }
        }

        Self {
            values,
            valid_pairs,
            balanced_sums,
            ignore_diags,
        }
    }

    /// Maximum distance (in bins) covered by this expected curve.
    #[inline]
    pub fn max_dist(&self) -> usize {
        self.values.len().saturating_sub(1)
    }

    /// Expected balanced frequency at distance `d` (`0.0` if `< ignore_diags` or out of range).
    #[inline]
    pub fn get(&self, d: usize) -> f64 {
        if d < self.ignore_diags || d >= self.values.len() {
            0.0
        } else {
            self.values[d]
        }
    }
}

/// Exact count of pairs `(i, i + d)` with `0 <= i < n - d` where both `valid[i]`
/// and `valid[i + d]` are true, computed via 64-bit word shifts and `count_ones`.
fn count_valid_pairs_bitset(valid: &[bool], max_d: usize) -> Vec<u64> {
    let n = valid.len();
    let mut out = vec![0u64; max_d + 1];
    if n == 0 {
        return out;
    }

    let n_words = n.div_ceil(64);
    let mut bits = vec![0u64; n_words];
    for (i, &v) in valid.iter().enumerate() {
        if v {
            bits[i >> 6] |= 1u64 << (i & 63);
        }
    }

    out[0] = bits.iter().map(|w| w.count_ones() as u64).sum();

    for (d, slot) in out.iter_mut().enumerate().skip(1) {
        if d >= n {
            break;
        }
        let word_shift = d >> 6;
        let bit_shift = d & 63;
        let mut count = 0u64;

        if bit_shift == 0 {
            for w in 0..(n_words - word_shift) {
                count += (bits[w] & bits[w + word_shift]).count_ones() as u64;
            }
        } else {
            let inv_shift = 64 - bit_shift;
            let limit = n_words - word_shift;
            for w in 0..limit {
                let lo = bits[w + word_shift] >> bit_shift;
                let hi = if w + word_shift + 1 < n_words {
                    bits[w + word_shift + 1] << inv_shift
                } else {
                    0
                };
                count += (bits[w] & (lo | hi)).count_ones() as u64;
            }
        }
        *slot = count;
    }

    out
}

/// Parameters for Cooler-compatible iterative ICE (Sinkhorn-Knopp) balancing.
///
/// Used when loading `.pairs.gz` or an unbalanced `.cool` file.
#[derive(Debug, Clone, Copy)]
pub struct IceConfig {
    pub ignore_diags: usize,
    pub min_nnz: usize,
    pub min_count: f64,
    pub mad_max: f64,
    pub max_iters: usize,
    pub tol: f64,
}

impl Default for IceConfig {
    fn default() -> Self {
        Self {
            ignore_diags: 2,
            min_nnz: 10,
            min_count: 0.0,
            mad_max: 5.0,
            max_iters: 200,
            tol: 1e-5,
        }
    }
}

/// Perform cis iterative correction (ICE / Sinkhorn-Knopp balancing) on a banded `ChromMatrix`,
/// returning Cooler-convention multiplicative weights (`balanced = raw * w_i * w_j`).
pub fn balance_ice(matrix: &ChromMatrix, cfg: IceConfig) -> BinMetadata {
    balance_ice_masked(matrix, cfg, None)
}

/// Perform cis iterative correction (ICE / Sinkhorn-Knopp balancing) on a banded `ChromMatrix`,
/// masking out any bin where `blacklisted[i]` is `true` *before* marginal summation, MAD
/// outlier filtering, and Sinkhorn-Knopp iterations.
pub fn balance_ice_masked(
    matrix: &ChromMatrix,
    cfg: IceConfig,
    blacklisted: Option<&[bool]>,
) -> BinMetadata {
    let n = matrix.n_bins;
    if n == 0 {
        return BinMetadata::from_weights(Vec::new(), false, cfg.ignore_diags);
    }

    let is_masked = |idx: usize| -> bool { blacklisted.is_some_and(|m| idx < m.len() && m[idx]) };

    // Step 1: initial marginal counts and nnz per bin (symmetric cis within band, d >= ignore_diags),
    // strictly excluding blacklisted bins so repeat hotspots cannot distort marginals or MAD cutoffs.
    let mut nnz = vec![0usize; n];
    let mut marg = vec![0.0f64; n];
    for i in 0..n {
        if is_masked(i) {
            continue;
        }
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            if j - i >= cfg.ignore_diags && c > 0.0 && !is_masked(j) {
                nnz[i] += 1;
                nnz[j] += 1;
                marg[i] += c;
                marg[j] += c;
            }
        }
    }

    // Step 2: filter low-coverage and MAD-outlier bins (matching Cooler's mad_max filter).
    let mut active = vec![false; n];
    let mut log_margs = Vec::with_capacity(n);
    for i in 0..n {
        if !is_masked(i) && nnz[i] >= cfg.min_nnz && marg[i] > cfg.min_count {
            active[i] = true;
            log_margs.push(marg[i].ln());
        }
    }

    if cfg.mad_max > 0.0 && log_margs.len() >= 4 {
        let med = median_in_place(&mut log_margs);
        let mut devs: Vec<f64> = log_margs.iter().map(|&v| (v - med).abs()).collect();
        let mad = median_in_place(&mut devs);
        if mad > 0.0 {
            let cutoff = med - cfg.mad_max * mad;
            for i in 0..n {
                if active[i] && marg[i].ln() < cutoff {
                    active[i] = false;
                }
            }
        }
    }

    // Step 3: Sinkhorn-Knopp iterations.
    let mut bias: Vec<f64> = active
        .iter()
        .map(|&ok| if ok { 1.0 } else { 0.0 })
        .collect();
    let mut s = vec![0.0f64; n];

    for _iter in 0..cfg.max_iters {
        s.fill(0.0);
        for i in 0..n {
            let bi = bias[i];
            if bi == 0.0 {
                continue;
            }
            let (cols, counts) = matrix.row(i);
            for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                let j = j_u32 as usize;
                if j - i >= cfg.ignore_diags {
                    let bj = bias[j];
                    if bj > 0.0 {
                        let v = c * bi * bj;
                        s[i] += v;
                        s[j] += v;
                    }
                }
            }
        }

        // Compute mean marginal over active bins with positive marginal.
        let mut sum_s = 0.0;
        let mut cnt_s = 0usize;
        for i in 0..n {
            if bias[i] > 0.0 {
                if s[i] <= 0.0 {
                    bias[i] = 0.0;
                } else {
                    sum_s += s[i];
                    cnt_s += 1;
                }
            }
        }
        if cnt_s == 0 {
            break;
        }
        let mean_s = sum_s / (cnt_s as f64);

        let mut var_num = 0.0;
        for i in 0..n {
            if bias[i] > 0.0 {
                let norm = s[i] / mean_s;
                let diff = norm - 1.0;
                var_num += diff * diff;
                bias[i] /= norm.sqrt();
            }
        }
        let var = var_num / (cnt_s as f64);
        if var < cfg.tol {
            break;
        }
    }

    // Rescale weights so mean balanced marginal equals 1.0 (Cooler convention).
    s.fill(0.0);
    for i in 0..n {
        let bi = bias[i];
        if bi == 0.0 {
            continue;
        }
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            if j - i >= cfg.ignore_diags {
                let bj = bias[j];
                if bj > 0.0 {
                    let v = c * bi * bj;
                    s[i] += v;
                    s[j] += v;
                }
            }
        }
    }
    let mut sum_s = 0.0;
    let mut cnt_s = 0usize;
    for i in 0..n {
        if bias[i] > 0.0 {
            if s[i] > 0.0 {
                sum_s += s[i];
                cnt_s += 1;
            } else {
                bias[i] = 0.0;
            }
        }
    }
    if cnt_s > 0 {
        let scale = (sum_s / (cnt_s as f64)).sqrt();
        if scale > 0.0 && scale.is_finite() {
            for b in &mut bias {
                if *b > 0.0 {
                    *b /= scale;
                }
            }
        }
    }

    BinMetadata::from_weights(bias, false, cfg.ignore_diags)
}

/// Parameters for deterministic Huber-IRLS distance-conditioned robust cis balancing.
///
/// Models cis contacts `C_ij` (`ignore_diags <= j - i <= max_dist_bins`) via
/// `mu_ij = b_i * b_j * E_0(j - i)` with `b_i = exp(u_i)`, gauge-fixed to geometric
/// mean `1.0` on valid bins and clamped to `b_i in [1/max_bias_fold, max_bias_fold]`.
/// Huber weights on standardized residuals `(C_ij - mu_ij) / sqrt(mu_ij + 1)` downweight
/// focal loops and dense active enhancer-promoter hubs so biological contact enrichment
/// does not inflate `b_i` while 1D technical biases shared across distances are cleanly removed.
#[derive(Debug, Clone, Copy)]
pub struct RobustConfig {
    pub ignore_diags: usize,
    pub min_nnz: usize,
    pub min_count: f64,
    pub mad_max: f64,
    /// Huber tuning constant `delta` in standardized residual space (default `1.345`).
    pub huber_delta: f64,
    /// Maximum multiplicative bias fold-change (`b_i in [1/fold, fold]`, default `4.0`).
    pub max_bias_fold: f64,
    /// Scale-invariant MAP L2 Gaussian prior strength `lambda >= 0` on `u_i = ln(b_i)`
    /// (default `1.0`; adds `lambda * median(H_ii)` to the diagonal Hessian and
    /// `-lambda * median(H_ii) * u_i` to the gradient; `0.0` = unregularized Huber-IRLS,
    /// `0.5` = more conservative on diploid maps, `2.0` = maximum E-P recall).
    pub bias_ridge: f64,
    pub max_iters: usize,
    pub tol: f64,
}

impl Default for RobustConfig {
    fn default() -> Self {
        Self {
            ignore_diags: 2,
            min_nnz: 10,
            min_count: 0.0,
            mad_max: 5.0,
            huber_delta: 1.345,
            max_bias_fold: 4.0,
            bias_ridge: 1.0,
            max_iters: 50,
            tol: 1e-4,
        }
    }
}

/// Built-in cis balancing algorithm selector.
#[derive(Debug, Clone, Copy)]
pub enum BalanceMode {
    Ice(IceConfig),
    Robust(RobustConfig),
}

impl BalanceMode {
    /// Update `ignore_diags` on whichever balancer configuration is active.
    pub fn with_ignore_diags(self, ignore_diags: usize) -> Self {
        match self {
            Self::Ice(mut cfg) => {
                cfg.ignore_diags = ignore_diags;
                Self::Ice(cfg)
            }
            Self::Robust(mut cfg) => {
                cfg.ignore_diags = ignore_diags;
                Self::Robust(cfg)
            }
        }
    }
}

/// Run the selected built-in cis balancer with an optional pre-fit blacklist mask.
pub fn balance_matrix(
    matrix: &ChromMatrix,
    mode: BalanceMode,
    blacklisted: Option<&[bool]>,
) -> BinMetadata {
    match mode {
        BalanceMode::Ice(cfg) => balance_ice_masked(matrix, cfg, blacklisted),
        BalanceMode::Robust(cfg) => balance_robust_masked(matrix, cfg, blacklisted),
    }
}

/// Perform deterministic Huber-IRLS robust cis balancing on a banded `ChromMatrix`,
/// returning multiplicative Cooler weights `w_i = 1 / b_i` (`balanced = raw * w_i * w_j`).
pub fn balance_robust(matrix: &ChromMatrix, cfg: RobustConfig) -> BinMetadata {
    balance_robust_masked(matrix, cfg, None)
}

/// Perform deterministic Huber-IRLS robust cis balancing on a banded `ChromMatrix`,
/// masking out any bin where `blacklisted[i]` is `true` *before* coverage/MAD filtering,
/// distance expected curve estimation, and IRLS fitting.
///
/// Uses Negative-Binomial variance stabilization `sigma_ij = sqrt(mu_ij + phi * mu_ij^2 + c0)`
/// (`phi = 0.25`, `c0 = 0.25`) so normal near-diagonal overdispersion is not over-clipped
/// while focal distal loops and dense enhancer-promoter hubs are cleanly Huber-downweighted
/// across both high-resolution (`1 kb`) and coarser (`5–25 kb`) maps.
///
/// 100% bit-deterministic across Rayon thread counts (`-t 1` vs `-t N`).
pub fn balance_robust_masked(
    matrix: &ChromMatrix,
    cfg: RobustConfig,
    blacklisted: Option<&[bool]>,
) -> BinMetadata {
    let n = matrix.n_bins;
    let min_d = cfg.ignore_diags.max(1);
    let max_d = matrix.max_dist_bins.min(n.saturating_sub(1));
    if n == 0 || max_d < min_d {
        return BinMetadata::from_weights(vec![0.0; n], false, cfg.ignore_diags);
    }

    let is_masked = |idx: usize| -> bool { blacklisted.is_some_and(|m| idx < m.len() && m[idx]) };

    // Step 1: initial marginal counts and nnz per bin strictly excluding blacklisted bins.
    let mut nnz = vec![0usize; n];
    let mut marg = vec![0.0f64; n];
    for i in 0..n {
        if is_masked(i) {
            continue;
        }
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            let d = j - i;
            if d > max_d {
                break;
            }
            if d >= min_d && c > 0.0 && !is_masked(j) {
                nnz[i] += 1;
                nnz[j] += 1;
                marg[i] += c;
                marg[j] += c;
            }
        }
    }

    // Step 2: filter low-coverage and lower-tail MAD-outlier bins.
    let mut active = vec![false; n];
    let mut log_margs = Vec::with_capacity(n);
    for i in 0..n {
        if !is_masked(i) && nnz[i] >= cfg.min_nnz && marg[i] > cfg.min_count {
            active[i] = true;
            log_margs.push(marg[i].ln());
        }
    }

    if cfg.mad_max > 0.0 && log_margs.len() >= 4 {
        let med = median_in_place(&mut log_margs);
        let mut devs: Vec<f64> = log_margs.iter().map(|&v| (v - med).abs()).collect();
        let mad = median_in_place(&mut devs);
        if mad > 0.0 {
            let cutoff = med - cfg.mad_max * mad;
            for i in 0..n {
                if active[i] && marg[i].ln() < cutoff {
                    active[i] = false;
                }
            }
        }
    }

    // Prune any orphan bins that have zero positive contacts to remaining active bins.
    let mut act_contact = vec![false; n];
    loop {
        act_contact.fill(false);
        for i in 0..n {
            if !active[i] {
                continue;
            }
            let (cols, counts) = matrix.row(i);
            for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                let j = j_u32 as usize;
                let d = j - i;
                if d > max_d {
                    break;
                }
                if d >= min_d && c > 0.0 && active[j] {
                    act_contact[i] = true;
                    act_contact[j] = true;
                }
            }
        }
        let mut pruned = false;
        for i in 0..n {
            if active[i] && !act_contact[i] {
                active[i] = false;
                pruned = true;
            }
        }
        if !pruned {
            break;
        }
    }

    let n_active = active.iter().filter(|&&v| v).count();
    if n_active == 0 {
        return BinMetadata::from_weights(vec![0.0; n], false, cfg.ignore_diags);
    }

    const NB_PHI: f64 = 0.25;
    const VAR_FLOOR: f64 = 0.25;

    let delta = cfg.huber_delta.max(1e-6);
    let max_fold = cfg.max_bias_fold.max(1.0);
    let max_u = max_fold.ln();
    let bias_ridge = if cfg.bias_ridge.is_finite() && cfg.bias_ridge > 0.0 {
        cfg.bias_ridge
    } else {
        0.0
    };

    // Exact zero-entry Huber clipping threshold: mu / sqrt(mu + NB_PHI * mu^2 + VAR_FLOOR) > delta
    // <=> (1 - NB_PHI * delta^2) * mu^2 - delta^2 * mu - VAR_FLOOR * delta^2 > 0.
    let d2 = delta * delta;
    let quad_a = 1.0 - NB_PHI * d2;
    let mu_zero_thresh = if !d2.is_finite() || quad_a <= 0.0 {
        f64::INFINITY
    } else {
        let hyp = delta.hypot(2.0 * (quad_a * VAR_FLOOR).sqrt());
        (delta * (delta + hyp)) / (2.0 * quad_a)
    };

    // Initial distance-decay E_0(d) under b_i = 1.0 on active bins.
    let valid_pairs = count_valid_pairs_bitset(&active, max_d);
    let mut raw_diag_sums = vec![0.0f64; max_d + 1];
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let (cols, counts) = matrix.row(i);
        for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
            let j = j_u32 as usize;
            let d = j - i;
            if d > max_d {
                break;
            }
            if d >= min_d && active[j] && c > 0.0 {
                raw_diag_sums[d] += c;
            }
        }
    }
    let mut e_curve = vec![0.0f64; max_d + 1];
    for d in min_d..=max_d {
        if valid_pairs[d] > 0 {
            e_curve[d] = raw_diag_sums[d] / (valid_pairs[d] as f64);
        }
    }

    let mut u = vec![0.0f64; n];
    let mut b: Vec<f64> = active
        .iter()
        .map(|&ok| if ok { 1.0 } else { 0.0 })
        .collect();

    if max_u == 0.0 || cfg.max_iters == 0 {
        let mut weights = vec![0.0f64; n];
        for i in 0..n {
            if active[i] {
                weights[i] = 1.0;
            }
        }
        return BinMetadata::from_weights(weights, false, cfg.ignore_diags);
    }

    // Precompute FFT plan once for exact O(n log n) 1D autocorrelation S_b(d) and convolution Phi(i).
    // Length L >= max(n + max_d, 2 * max_d + 1) guarantees zero wrap-around and zero kernel collision.
    let min_fft_len = (n + max_d).max(2 * max_d + 1).max(2);
    let fft_plan = Radix2FftPlan::new(min_fft_len.next_power_of_two());
    let n_fft = fft_plan.len;

    let mut b_re = vec![0.0f64; n_fft];
    let mut b_im = vec![0.0f64; n_fft];
    let mut k_re = vec![0.0f64; n_fft];
    let mut k_im = vec![0.0f64; n_fft];
    let mut tmp_re = vec![0.0f64; n_fft];
    let mut tmp_im = vec![0.0f64; n_fft];

    let mut grad = vec![0.0f64; n];
    let mut hess = vec![0.0f64; n];
    let mut obs_active = vec![0.0f64; n];
    let mut e_num = vec![0.0f64; max_d + 1];
    let mut e_den = vec![0.0f64; max_d + 1];
    let mut hot_zero_diags = Vec::new();
    let mut u_raw = vec![0.0f64; n];

    // Fixed block partition count guarantees 100% bit-determinism across any Rayon thread count.
    let n_blocks: usize = if n < 2048 { 1 } else { 16 };

    struct BlockAcc {
        r_start: usize,
        grad_loc: Vec<f64>,
        hess_loc: Vec<f64>,
        obs_loc: Vec<f64>,
        e_num_loc: Vec<f64>,
        e_den_loc: Vec<f64>,
    }

    for _iter in 0..cfg.max_iters {
        // 1. Forward FFT of active bias vector `b`.
        b_re.fill(0.0);
        b_im.fill(0.0);
        b_re[..n].copy_from_slice(&b);
        fft_plan.fft_in_place(&mut b_re, &mut b_im, false);

        // 2. Exact autocorrelation S_b(d) = sum_{i} b_i * b_{i+d} via IFFT(|FFT(b)|^2).
        for k in 0..n_fft {
            tmp_re[k] = b_re[k] * b_re[k] + b_im[k] * b_im[k];
            tmp_im[k] = 0.0;
        }
        fft_plan.fft_in_place(&mut tmp_re, &mut tmp_im, true);
        e_num.fill(0.0);
        e_den.fill(0.0);
        for d in min_d..=max_d {
            e_den[d] = tmp_re[d].max(0.0);
        }

        // 3. Exact symmetric 1D convolution Phi[i] = sum_{d} b_{i +/- d} * E_0(d).
        k_re.fill(0.0);
        k_im.fill(0.0);
        for d in min_d..=max_d {
            let e_val = e_curve[d];
            if e_val > 0.0 {
                k_re[d] = e_val;
                k_re[n_fft - d] = e_val;
            }
        }
        fft_plan.fft_in_place(&mut k_re, &mut k_im, false);
        for k in 0..n_fft {
            let br = b_re[k];
            let bi = b_im[k];
            let kr = k_re[k];
            let ki = k_im[k];
            tmp_re[k] = br * kr - bi * ki;
            tmp_im[k] = br * ki + bi * kr;
        }
        fft_plan.fft_in_place(&mut tmp_re, &mut tmp_im, true);

        // Initialize all-pairs baseline terms: grad[i] = -b_i * Phi[i], hess[i] = +b_i * Phi[i].
        let mut max_b = 0.0f64;
        for i in 0..n {
            obs_active[i] = 0.0;
            let bi = b[i];
            if bi > 0.0 {
                if bi > max_b {
                    max_b = bi;
                }
                let base_mu = bi * tmp_re[i].max(0.0);
                grad[i] = -base_mu;
                hess[i] = base_mu;
            } else {
                grad[i] = 0.0;
                hess[i] = 0.0;
            }
        }

        // Identify the (typically few or zero) near diagonals where a zero pixel can have mu > mu_zero_thresh.
        hot_zero_diags.clear();
        let max_b2 = max_b * max_b;
        if max_b2 > 0.0 && mu_zero_thresh.is_finite() {
            for (d, &e_val) in e_curve.iter().enumerate().take(max_d + 1).skip(min_d) {
                if e_val * max_b2 > mu_zero_thresh {
                    hot_zero_diags.push(d);
                }
            }
        }

        // 4. Deterministic fixed-block parallel O(nnz) Huber-IRLS accumulation.
        let blocks: Vec<BlockAcc> = (0..n_blocks)
            .into_par_iter()
            .map(|blk| {
                let r_start = (blk * n) / n_blocks;
                let r_end = ((blk + 1) * n) / n_blocks;
                let c_end = (r_end + max_d).min(n);
                let span = c_end.saturating_sub(r_start);
                let mut grad_loc = vec![0.0f64; span];
                let mut hess_loc = vec![0.0f64; span];
                let mut obs_loc = vec![0.0f64; span];
                let mut e_num_loc = vec![0.0f64; max_d + 1];
                let mut e_den_loc = vec![0.0f64; max_d + 1];

                for i in r_start..r_end {
                    let bi = b[i];
                    if bi <= 0.0 {
                        continue;
                    }
                    let li = i - r_start;
                    let (cols, counts) = matrix.row(i);

                    // Nonzero upper-triangular pixels in [min_d, max_d].
                    for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                        let j = j_u32 as usize;
                        let d = j - i;
                        if d > max_d {
                            break;
                        }
                        if d < min_d || c <= 0.0 {
                            continue;
                        }
                        let bj = b[j];
                        if bj <= 0.0 {
                            continue;
                        }
                        let e0 = e_curve[d];
                        if e0 <= 0.0 {
                            continue;
                        }
                        let bibj = bi * bj;
                        let mu = bibj * e0;
                        let sigma = (mu + NB_PHI * mu * mu + VAR_FLOOR).sqrt();
                        let r_abs = (c - mu).abs() / sigma;
                        let w = if r_abs <= delta { 1.0 } else { delta / r_abs };

                        let lj = j - r_start;
                        let dg = w * c + (1.0 - w) * mu;
                        grad_loc[li] += dg;
                        grad_loc[lj] += dg;
                        obs_loc[li] += c;
                        obs_loc[lj] += c;
                        e_num_loc[d] += w * c;

                        if w < 1.0 {
                            let wm1 = w - 1.0;
                            let dh = wm1 * mu;
                            hess_loc[li] += dh;
                            hess_loc[lj] += dh;
                            e_den_loc[d] += wm1 * bibj;
                        }
                    }

                    // Exact Huber correction for any zero pixels exceeding `mu_zero_thresh`.
                    if !hot_zero_diags.is_empty() {
                        let mut nz_pos = 0usize;
                        for &d in &hot_zero_diags {
                            let j = i + d;
                            if j >= n {
                                break;
                            }
                            let bj = b[j];
                            if bj <= 0.0 {
                                continue;
                            }
                            while nz_pos < cols.len() && (cols[nz_pos] as usize) < j {
                                nz_pos += 1;
                            }
                            if nz_pos < cols.len() && (cols[nz_pos] as usize) == j {
                                continue;
                            }
                            let bibj = bi * bj;
                            let mu = bibj * e_curve[d];
                            if mu > mu_zero_thresh {
                                let sigma = (mu + NB_PHI * mu * mu + VAR_FLOOR).sqrt();
                                let w = (delta * sigma / mu).min(1.0);
                                let wm1 = w - 1.0;
                                let dg = (1.0 - w) * mu;
                                let dh = wm1 * mu;
                                let lj = j - r_start;
                                grad_loc[li] += dg;
                                grad_loc[lj] += dg;
                                hess_loc[li] += dh;
                                hess_loc[lj] += dh;
                                e_den_loc[d] += wm1 * bibj;
                            }
                        }
                    }
                }

                BlockAcc {
                    r_start,
                    grad_loc,
                    hess_loc,
                    obs_loc,
                    e_num_loc,
                    e_den_loc,
                }
            })
            .collect();

        // Deterministic fixed-order reduction across blocks.
        for blk in blocks {
            for off in 0..blk.grad_loc.len() {
                let idx = blk.r_start + off;
                grad[idx] += blk.grad_loc[off];
                hess[idx] += blk.hess_loc[off];
                obs_active[idx] += blk.obs_loc[off];
            }
            for d in min_d..=max_d {
                e_num[d] += blk.e_num_loc[d];
                e_den[d] += blk.e_den_loc[d];
            }
        }

        // 5. Damped Newton step on u_i = ln(b_i) + optional scale-invariant MAP L2 ridge prior
        //    + exact Euclidean zero-mean box projection onto [-max_u, max_u].
        let mut any_active = false;
        let mut active_hess_vals: Vec<f64> = if bias_ridge > 0.0 {
            Vec::with_capacity(n_active)
        } else {
            Vec::new()
        };
        for i in 0..n {
            if !active[i] {
                u_raw[i] = 0.0;
                continue;
            }
            if obs_active[i] <= 0.0
                || hess[i] <= 1e-12
                || !hess[i].is_finite()
                || !grad[i].is_finite()
            {
                active[i] = false;
                b[i] = 0.0;
                u[i] = 0.0;
                u_raw[i] = 0.0;
                continue;
            }
            any_active = true;
            if bias_ridge > 0.0 {
                active_hess_vals.push(hess[i]);
            }
        }
        if !any_active {
            break;
        }

        let ridge_pen = if bias_ridge > 0.0 && !active_hess_vals.is_empty() {
            bias_ridge * median_in_place(&mut active_hess_vals)
        } else {
            0.0
        };

        for i in 0..n {
            if !active[i] {
                continue;
            }
            let eff_grad = grad[i] - ridge_pen * u[i];
            let eff_hess = hess[i] + ridge_pen;
            let step = (0.5 * eff_grad / eff_hess).clamp(-1.0, 1.0);
            // Do NOT pre-clamp before box projection so global shifts remain shift-invariant.
            u_raw[i] = u[i] + step;
        }

        // Exact bisection projection: find tau such that sum_{i in active} clamp(u_raw[i] - tau, -max_u, max_u) == 0.
        let tau = find_zero_mean_box_shift(&u_raw, &active, max_u);
        let mut max_du = 0.0f64;
        for i in 0..n {
            if active[i] {
                let u_new = (u_raw[i] - tau).clamp(-max_u, max_u);
                let du = (u_new - u[i]).abs();
                if du > max_du {
                    max_du = du;
                }
                u[i] = u_new;
                b[i] = u_new.exp();
            } else {
                u[i] = 0.0;
                b[i] = 0.0;
            }
        }

        // 6. Damped update of distance decay E_0(d) via Huber-weighted IRLS ratio
        //    (0.5 damping removes period-2 oscillation on isolated-diagonal islands).
        let mut max_rel_de = 0.0f64;
        for d in min_d..=max_d {
            let new_e = if e_den[d] > 1e-12 && e_num[d] >= 0.0 {
                let ratio = e_num[d] / e_den[d];
                if e_curve[d] > 0.0 {
                    0.5 * e_curve[d] + 0.5 * ratio
                } else {
                    ratio
                }
            } else {
                0.0
            };
            if e_curve[d] > 0.0 {
                let rel = (new_e - e_curve[d]).abs() / e_curve[d];
                if rel > max_rel_de {
                    max_rel_de = rel;
                }
            } else if new_e > 0.0 {
                max_rel_de = 1.0;
            }
            e_curve[d] = new_e;
        }

        if max_du < cfg.tol && max_rel_de < cfg.tol {
            break;
        }
    }

    // Emit standard multiplicative Cooler weights w_i = 1 / b_i = exp(-u_i) on active bins.
    let mut weights = vec![0.0f64; n];
    for i in 0..n {
        if active[i] && b[i] > 0.0 && b[i].is_finite() {
            weights[i] = 1.0 / b[i];
        }
    }
    BinMetadata::from_weights(weights, false, cfg.ignore_diags)
}

/// Find shift `tau` via exact monotonic bisection so that
/// `sum_{i : active[i]} clamp(u_raw[i] - tau, -max_u, max_u) == 0`.
fn find_zero_mean_box_shift(u_raw: &[f64], active: &[bool], max_u: f64) -> f64 {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_v = 0.0f64;
    let mut cnt = 0usize;
    for (&v, &ok) in u_raw.iter().zip(active.iter()) {
        if ok {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            sum_v += v;
            cnt += 1;
        }
    }
    if cnt == 0 || !min_v.is_finite() || !max_v.is_finite() {
        return 0.0;
    }
    if !max_u.is_finite() {
        return sum_v / (cnt as f64);
    }
    let mut lo = min_v - max_u;
    let mut hi = max_v + max_u;
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        let mut sum = 0.0;
        for (&v, &ok) in u_raw.iter().zip(active.iter()) {
            if ok {
                sum += (v - mid).clamp(-max_u, max_u);
            }
        }
        if sum > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Pure-Rust, zero-dependency, deterministic radix-2 Cooley-Tukey FFT plan with precomputed
/// bit-reversal and exact twiddle tables (`cos`, `sin`).
struct Radix2FftPlan {
    len: usize,
    bitrev: Vec<usize>,
    twiddle_cos: Vec<f64>,
    twiddle_sin: Vec<f64>,
}

impl Radix2FftPlan {
    fn new(len: usize) -> Self {
        assert!(
            len.is_power_of_two() && len >= 2,
            "FFT length must be a power of 2 >= 2"
        );
        let bits = len.trailing_zeros();
        let mut bitrev = vec![0usize; len];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }

        let half = len / 2;
        let mut twiddle_cos = Vec::with_capacity(half);
        let mut twiddle_sin = Vec::with_capacity(half);
        let step = -std::f64::consts::TAU / (len as f64);
        for k in 0..half {
            let angle = step * (k as f64);
            let (s, c) = angle.sin_cos();
            twiddle_cos.push(c);
            twiddle_sin.push(s);
        }

        Self {
            len,
            bitrev,
            twiddle_cos,
            twiddle_sin,
        }
    }

    fn fft_in_place(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.len;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        for (i, &j) in self.bitrev.iter().enumerate() {
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let sign = if inverse { -1.0 } else { 1.0 };
        let mut half_step = 1usize;
        while half_step < n {
            let step = half_step << 1;
            let stride = n / step;
            for start in (0..n).step_by(step) {
                for k in 0..half_step {
                    let tw_idx = k * stride;
                    let wr = self.twiddle_cos[tw_idx];
                    let wi = sign * self.twiddle_sin[tw_idx];

                    let i0 = start + k;
                    let i1 = i0 + half_step;
                    let tr = wr * re[i1] - wi * im[i1];
                    let ti = wr * im[i1] + wi * re[i1];
                    re[i1] = re[i0] - tr;
                    im[i1] = im[i0] - ti;
                    re[i0] += tr;
                    im[i0] += ti;
                }
            }
            half_step = step;
        }

        if inverse {
            let inv_n = 1.0 / (n as f64);
            for k in 0..n {
                re[k] *= inv_n;
                im[k] *= inv_n;
            }
        }
    }
}

fn median_in_place(vals: &mut [f64]) -> f64 {
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_valid_pairs_matches_naive() {
        let valid: Vec<bool> = (0..300)
            .map(|i| !(i % 17 == 0 || (50..63).contains(&i) || (190..205).contains(&i)))
            .collect();
        let max_d = 140;
        let fast = count_valid_pairs_bitset(&valid, max_d);
        for d in 0..=max_d {
            let mut naive = 0u64;
            for i in 0..(valid.len() - d) {
                if valid[i] && valid[i + d] {
                    naive += 1;
                }
            }
            assert_eq!(fast[d], naive, "mismatch at d={d}");
        }
    }

    #[test]
    fn expected_curve_matches_manual() {
        let mat = ChromMatrix::from_triplets(
            "chr1".into(),
            60_000,
            10_000,
            6,
            5,
            vec![(0, 2, 10.0), (1, 3, 20.0), (2, 4, 30.0), (0, 3, 5.0)],
        );
        // Bin 1 is masked (NaN).
        let bins = BinMetadata::from_weights(vec![0.5, f64::NAN, 0.2, 0.4, 0.5, 0.5], false, 2);
        let exp = ExpectedCurve::compute(&mat, &bins, 5);
        // d = 2 valid pairs: (0,2), (2,4), (3,5) -> 3 pairs; (1,3) invalid.
        // balanced sums at d = 2: 10*0.5*0.2 + 30*0.2*0.5 = 1.0 + 3.0 = 4.0.
        assert_eq!(exp.valid_pairs[2], 3);
        assert!((exp.values[2] - 4.0 / 3.0).abs() < 1e-12);
        // d = 0, 1 are ignored
        assert_eq!(exp.get(0), 0.0);
        assert_eq!(exp.get(1), 0.0);
    }

    #[test]
    fn expected_curve_marks_zero_valid_pair_diagonals_as_nan() {
        // Only bins 0 and 2 are valid -> valid pairs exist only at d = 0 and d = 2.
        // Diagonals d = 3, 4 have valid_pairs[d] == 0 and must be NaN.
        let mat =
            ChromMatrix::from_triplets("chr1".into(), 50_000, 10_000, 5, 4, vec![(0, 2, 12.0)]);
        let bins =
            BinMetadata::from_weights(vec![0.5, f64::NAN, 0.5, f64::NAN, f64::NAN], false, 2);
        let exp = ExpectedCurve::compute(&mat, &bins, 4);
        assert_eq!(exp.valid_pairs[2], 1);
        assert!((exp.values[2] - 3.0).abs() < 1e-12);
        assert_eq!(exp.valid_pairs[3], 0);
        assert!(
            exp.values[3].is_nan(),
            "expected NaN at d=3, got {}",
            exp.values[3]
        );
        assert!(exp.get(3).is_nan());
        assert_eq!(exp.valid_pairs[4], 0);
        assert!(
            exp.values[4].is_nan(),
            "expected NaN at d=4, got {}",
            exp.values[4]
        );
    }

    #[test]
    fn balance_ice_converges_and_zeros_isolated_bins() {
        // Build a synthetic 20-bin matrix with strongly varying bin biases (1x..5x)
        // plus one isolated bin (bin 19) that only interacts below ignore_diags.
        let n = 20usize;
        let true_bias: Vec<f64> = (0..n)
            .map(|i| if i == 19 { 0.0 } else { 1.0 + ((i % 5) as f64) })
            .collect();
        let mut triplets = Vec::new();
        for i in 0..19 {
            for j in (i + 2)..19 {
                let d = (j - i) as f64;
                let cnt = (100.0 / d) * true_bias[i] * true_bias[j];
                triplets.push((i, j, cnt));
            }
        }
        // Bin 19 only has a d = 1 contact (ignored by ignore_diags = 2).
        triplets.push((18, 19, 50.0));

        let mat = ChromMatrix::from_triplets("chrB".into(), 200_000, 10_000, n, 19, triplets);
        let cfg = IceConfig {
            ignore_diags: 2,
            min_nnz: 1,
            min_count: 0.0,
            mad_max: 0.0,
            max_iters: 200,
            tol: 1e-8,
        };
        let bins = balance_ice(&mat, cfg);

        assert!(!bins.valid[19], "isolated bin must be masked invalid");
        assert_eq!(bins.weights[19], 0.0);
        for (i, &is_valid) in bins.valid.iter().enumerate().take(19) {
            assert!(is_valid, "bin {i} should be valid");
        }

        // Verify balanced marginals of all valid bins converge to 1.0.
        let mut marg = vec![0.0f64; n];
        for i in 0..n {
            if !bins.valid[i] {
                continue;
            }
            let (cols, counts) = mat.row(i);
            for (&j_u32, &c) in cols.iter().zip(counts.iter()) {
                let j = j_u32 as usize;
                if j - i >= cfg.ignore_diags && bins.valid[j] {
                    let v = c * bins.weights[i] * bins.weights[j];
                    marg[i] += v;
                    marg[j] += v;
                }
            }
        }
        for (i, &m) in marg.iter().enumerate().take(19) {
            assert!(
                (m - 1.0).abs() < 1e-3,
                "bin {i} balanced marginal did not converge to 1.0: got {m}"
            );
        }

        // Also test max_iters = 0 with a bin whose only neighbor gets dropped by min_nnz:
        // final rescaling must zero out any bin with bias[i] > 0 && s[i] <= 0.
        let mat_iso = ChromMatrix::from_triplets(
            "chrI".into(),
            60_000,
            10_000,
            6,
            5,
            vec![(0, 2, 10.0), (0, 3, 10.0), (2, 4, 10.0), (1, 5, 10.0)],
        );
        let bins_zero_iter = balance_ice(
            &mat_iso,
            IceConfig {
                ignore_diags: 2,
                min_nnz: 2, // only bins 0 and 2 pass; bin 0's neighbor 3 is inactive -> bin 0 has contact with 2 only
                min_count: 0.0,
                mad_max: 0.0,
                max_iters: 0,
                tol: 1e-5,
            },
        );
        // Bins 0 and 2 interact with each other so remain valid; bins 1,3,4,5 have nnz < 2 -> invalid.
        assert!(bins_zero_iter.valid[0] && bins_zero_iter.valid[2]);
        assert!(!bins_zero_iter.valid[1] && !bins_zero_iter.valid[3]);

        // Now force bin 0 to pass min_nnz=2 only via contacts to inactive neighbors (nnz=1 each):
        // With max_iters=0, s[0] == 0 in final rescaling -> must be zeroed out!
        let mat_orphan = ChromMatrix::from_triplets(
            "chrO".into(),
            60_000,
            10_000,
            6,
            5,
            vec![(0, 2, 100.0), (0, 3, 100.0)],
        );
        let bins_orphan = balance_ice(
            &mat_orphan,
            IceConfig {
                ignore_diags: 2,
                min_nnz: 2,
                min_count: 0.0,
                mad_max: 0.0,
                max_iters: 0,
                tol: 1e-5,
            },
        );
        assert!(
            !bins_orphan.valid[0],
            "bin with s[i]==0 in final rescale must be zeroed"
        );
        assert_eq!(bins_orphan.weights[0], 0.0);
    }

    #[test]
    fn balance_ice_masked_excludes_blacklisted_hotspot_before_balancing() {
        let n = 12usize;
        let mut clean_triplets = Vec::new();
        for i in 0..n {
            for j in (i + 2)..n {
                if i == 5 || j == 5 {
                    continue;
                }
                clean_triplets.push((i, j, 50.0 / ((j - i) as f64)));
            }
        }
        // Add a massive centromeric repeat spike on bin 5.
        let mut noisy_triplets = clean_triplets.clone();
        for j in 7..n {
            noisy_triplets.push((5, j, 50_000.0));
        }

        let mat_clean =
            ChromMatrix::from_triplets("chr1".into(), 120_000, 10_000, n, 11, clean_triplets);
        let mat_noisy =
            ChromMatrix::from_triplets("chr1".into(), 120_000, 10_000, n, 11, noisy_triplets);

        let mut bl_mask = vec![false; n];
        bl_mask[5] = true;

        let cfg = IceConfig {
            ignore_diags: 2,
            min_nnz: 1,
            min_count: 0.0,
            mad_max: 5.0,
            max_iters: 200,
            tol: 1e-8,
        };
        let bins_clean = balance_ice_masked(&mat_clean, cfg, Some(&bl_mask));
        let bins_noisy = balance_ice_masked(&mat_noisy, cfg, Some(&bl_mask));

        assert!(!bins_noisy.valid[5]);
        assert_eq!(bins_noisy.weights[5], 0.0);
        // Because bin 5 is excluded BEFORE ICE, weights on all non-blacklisted bins must be bit-identical!
        assert_eq!(bins_clean.weights, bins_noisy.weights);
        assert_eq!(bins_clean.valid, bins_noisy.valid);
    }

    #[test]
    fn fft_autocorrelation_and_convolution_match_brute_force() {
        let n = 137usize;
        let max_d = 45usize;
        let ignore_diags = 2usize;
        let b: Vec<f64> = (0..n)
            .map(|i| {
                if i % 11 == 0 {
                    0.0
                } else {
                    0.4 + 0.15 * ((i % 7) as f64)
                }
            })
            .collect();
        let e: Vec<f64> = (0..=max_d)
            .map(|d| {
                if d < ignore_diags {
                    0.0
                } else {
                    10.0 / (d as f64)
                }
            })
            .collect();

        let l = (n + max_d).max(2 * max_d + 1).next_power_of_two();
        let plan = Radix2FftPlan::new(l);

        let mut b_re = vec![0.0; l];
        let mut b_im = vec![0.0; l];
        b_re[..n].copy_from_slice(&b);
        plan.fft_in_place(&mut b_re, &mut b_im, false);

        // Autocorrelation S_b(d)
        let mut p_re: Vec<f64> = (0..l)
            .map(|k| b_re[k] * b_re[k] + b_im[k] * b_im[k])
            .collect();
        let mut p_im = vec![0.0; l];
        plan.fft_in_place(&mut p_re, &mut p_im, true);
        for d in ignore_diags..=max_d {
            let mut exact = 0.0;
            for i in 0..(n - d) {
                exact += b[i] * b[i + d];
            }
            assert!(
                (p_re[d] - exact).abs() < 1e-10,
                "autocorr mismatch at d={d}: got {} vs exact {}",
                p_re[d],
                exact
            );
        }

        // Symmetric convolution Phi(i)
        let mut k_re = vec![0.0; l];
        let mut k_im = vec![0.0; l];
        for d in ignore_diags..=max_d {
            k_re[d] = e[d];
            k_re[l - d] = e[d];
        }
        plan.fft_in_place(&mut k_re, &mut k_im, false);
        let mut c_re = vec![0.0; l];
        let mut c_im = vec![0.0; l];
        for k in 0..l {
            c_re[k] = b_re[k] * k_re[k] - b_im[k] * k_im[k];
            c_im[k] = b_re[k] * k_im[k] + b_im[k] * k_re[k];
        }
        plan.fft_in_place(&mut c_re, &mut c_im, true);
        for i in 0..n {
            let mut exact = 0.0;
            for d in ignore_diags..=max_d {
                if i >= d {
                    exact += b[i - d] * e[d];
                }
                if i + d < n {
                    exact += b[i + d] * e[d];
                }
            }
            assert!(
                (c_re[i] - exact).abs() < 1e-10,
                "conv mismatch at i={i}: got {} vs exact {}",
                c_re[i],
                exact
            );
        }
    }

    #[test]
    fn robust_balancer_recovers_technical_bias_preserves_ep_hubs_and_respects_clamp() {
        // 80-bin synthetic chromosome with known 1D technical bias in [0.5, 2.0]
        // plus a dense multi-anchor active E-P hub (5 super-enhancer/promoter bins interacting
        // strongly with each other at 10x enrichment).
        let n = 80usize;
        let max_d = 45usize;
        let true_bias: Vec<f64> = (0..n)
            .map(|i| match i % 5 {
                0 => 0.55,
                1 => 0.85,
                2 => 1.0,
                3 => 1.35,
                _ => 1.9,
            })
            .collect();
        // Normalize true_bias to geometric mean 1.0 for direct comparison.
        let mean_ln: f64 = true_bias.iter().map(|v| v.ln()).sum::<f64>() / (n as f64);
        let true_bias: Vec<f64> = true_bias.iter().map(|v| (v.ln() - mean_ln).exp()).collect();

        // Active E-P hub bins (all pairwise distances in [5, 35]).
        let ep_hub = [20usize, 26, 33, 41, 49];
        let mut triplets = Vec::new();
        for i in 0..n {
            for d in 2..=max_d {
                let j = i + d;
                if j >= n {
                    break;
                }
                let e0 = 40.0 / (d as f64);
                let mut c = e0 * true_bias[i] * true_bias[j];
                if ep_hub.contains(&i) && ep_hub.contains(&j) {
                    c *= 12.0; // focal biological E-P hub contacts
                }
                triplets.push((i, j, c));
            }
        }

        let mat = ChromMatrix::from_triplets("chrEP".into(), 800_000, 10_000, n, max_d, triplets);
        let ice_bins = balance_ice(
            &mat,
            IceConfig {
                ignore_diags: 2,
                min_nnz: 1,
                mad_max: 0.0,
                ..IceConfig::default()
            },
        );
        let rob_bins = balance_robust(
            &mat,
            RobustConfig {
                ignore_diags: 2,
                min_nnz: 1,
                mad_max: 0.0,
                huber_delta: 1.345,
                max_bias_fold: 4.0,
                bias_ridge: 0.0,
                max_iters: 80,
                tol: 1e-6,
                ..RobustConfig::default()
            },
        );
        // Also verify default MAP ridge (`bias_ridge = 1.0`) shrinks biases smoothly and
        // preserves even stronger E-P hub fold enrichment than ICE.
        let rob_map_bins = balance_robust(
            &mat,
            RobustConfig {
                ignore_diags: 2,
                min_nnz: 1,
                mad_max: 0.0,
                ..RobustConfig::default()
            },
        );

        // 1. Check geometric mean of robust weights == 1.0 and strict clamp adherence.
        let geo_mean_ln: f64 = rob_bins.weights.iter().map(|w| w.ln()).sum::<f64>() / (n as f64);
        assert!(
            geo_mean_ln.abs() < 1e-9,
            "geometric mean log-weight should be 0, got {geo_mean_ln}"
        );
        for &w in &rob_bins.weights {
            assert!((0.25 - 1e-12..=4.0 + 1e-12).contains(&w));
        }

        // 2. On non-hub bins, robust recovered bias b_i = 1 / w_i closely tracks true_bias.
        for i in 0..n {
            if ep_hub.contains(&i) {
                continue;
            }
            let est_b = 1.0 / rob_bins.weights[i];
            let rel_err = (est_b - true_bias[i]).abs() / true_bias[i];
            assert!(
                rel_err < 0.05,
                "bin {i}: robust bias {est_b:.4} vs true {:.4} (rel_err={rel_err:.4})",
                true_bias[i]
            );
        }

        // 3. Compare E-P hub balanced fold over distance expected curve: robust MUST preserve
        //    strictly higher E-P fold enrichment than ICE (which inflates b_i on hub bins!).
        let exp_ice = ExpectedCurve::compute(&mat, &ice_bins, max_d);
        let exp_rob = ExpectedCurve::compute(&mat, &rob_bins, max_d);
        let exp_map = ExpectedCurve::compute(&mat, &rob_map_bins, max_d);
        let mut sum_fold_ice = 0.0;
        let mut sum_fold_rob = 0.0;
        let mut sum_fold_map = 0.0;
        let mut n_pairs = 0usize;
        for a in 0..ep_hub.len() {
            for b_idx in (a + 1)..ep_hub.len() {
                let i = ep_hub[a];
                let j = ep_hub[b_idx];
                let d = j - i;
                let raw = mat.get(i, j);
                let fold_ice = (raw * ice_bins.weights[i] * ice_bins.weights[j]) / exp_ice.get(d);
                let fold_rob = (raw * rob_bins.weights[i] * rob_bins.weights[j]) / exp_rob.get(d);
                let fold_map =
                    (raw * rob_map_bins.weights[i] * rob_map_bins.weights[j]) / exp_map.get(d);
                sum_fold_ice += fold_ice;
                sum_fold_rob += fold_rob;
                sum_fold_map += fold_map;
                n_pairs += 1;
            }
        }
        let mean_fold_ice = sum_fold_ice / (n_pairs as f64);
        let mean_fold_rob = sum_fold_rob / (n_pairs as f64);
        let mean_fold_map = sum_fold_map / (n_pairs as f64);
        assert!(
            mean_fold_rob > mean_fold_ice * 1.25,
            "expected robust E-P hub mean fold ({mean_fold_rob:.2}) >> ICE ({mean_fold_ice:.2})"
        );
        assert!(
            mean_fold_map > mean_fold_ice * 1.25,
            "expected MAP-ridge robust E-P hub mean fold ({mean_fold_map:.2}) >> ICE ({mean_fold_ice:.2})"
        );
        let map_geo_ln: f64 = rob_map_bins.weights.iter().map(|w| w.ln()).sum::<f64>() / (n as f64);
        assert!(
            map_geo_ln.abs() < 1e-9,
            "MAP-ridge geometric mean log-weight should be 0, got {map_geo_ln}"
        );

        // 4. Tight --max-bias-fold = 1.25 strictly clamps all weights into [0.8, 1.25].
        let tight = balance_robust(
            &mat,
            RobustConfig {
                ignore_diags: 2,
                min_nnz: 1,
                mad_max: 0.0,
                max_bias_fold: 1.25,
                ..RobustConfig::default()
            },
        );
        for &w in &tight.weights {
            assert!(
                (0.8 - 1e-12..=1.25 + 1e-12).contains(&w),
                "weight {w} violated max_bias_fold=1.25 clamp"
            );
        }
    }

    #[test]
    fn robust_balancer_is_bit_identical_across_threads_and_masks_blacklist() {
        // Use n = 2200 (>= 2048) so the 16-block Rayon parallel path is actively exercised.
        let n = 2200usize;
        let max_d = 40usize;
        let mut clean_trips = Vec::new();
        for i in 0..n {
            if i == 500 {
                continue;
            }
            for d in 2..=max_d {
                let j = i + d;
                if j >= n || j == 500 {
                    break;
                }
                let bi = if i % 3 == 0 { 1.4 } else { 0.85 };
                let bj = if j % 3 == 0 { 1.4 } else { 0.85 };
                clean_trips.push((i, j, (20.0 / (d as f64)) * bi * bj));
            }
        }
        let mut noisy_trips = clean_trips.clone();
        for d in 2..=20 {
            noisy_trips.push((500, 500 + d, 25_000.0));
        }

        let mat_clean = ChromMatrix::from_triplets(
            "chrD".into(),
            (n as u64) * 1000,
            1000,
            n,
            max_d,
            clean_trips,
        );
        let mat_noisy = ChromMatrix::from_triplets(
            "chrD".into(),
            (n as u64) * 1000,
            1000,
            n,
            max_d,
            noisy_trips,
        );
        let mut bl = vec![false; n];
        bl[500] = true;

        let cfg = RobustConfig {
            ignore_diags: 2,
            min_nnz: 1,
            mad_max: 5.0,
            max_iters: 30,
            tol: 1e-5,
            ..RobustConfig::default()
        };

        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let b1 = pool1.install(|| balance_robust_masked(&mat_noisy, cfg, Some(&bl)));
        let b4 = pool4.install(|| balance_robust_masked(&mat_noisy, cfg, Some(&bl)));
        let b_clean = pool1.install(|| balance_robust_masked(&mat_clean, cfg, Some(&bl)));

        assert!(!b1.valid[500]);
        assert_eq!(b1.weights[500], 0.0);
        assert_eq!(
            b1.weights, b4.weights,
            "robust balancer must be bit-identical across -t 1 and -t 4"
        );
        assert_eq!(
            b1.weights, b_clean.weights,
            "blacklisted repeat hotspot must not alter non-blacklisted robust weights"
        );

        // Verify orphan bin (passes min_nnz only via contacts to deactivated neighbors) is masked invalid,
        // NOT assigned weight == max_bias_fold!
        let mat_orphan = ChromMatrix::from_triplets(
            "chrO".into(),
            100_000,
            10_000,
            10,
            9,
            vec![
                // Orphan bin 0 only connects to bins 8 and 9 (which each have nnz=1 < min_nnz=2).
                (0, 8, 50.0),
                (0, 9, 50.0),
                // Active clique on bins 2, 4, 6 (each has nnz=2 >= min_nnz=2).
                (2, 4, 40.0),
                (2, 6, 40.0),
                (4, 6, 40.0),
            ],
        );
        let orphan_bins = balance_robust(
            &mat_orphan,
            RobustConfig {
                ignore_diags: 2,
                min_nnz: 2,
                mad_max: 0.0,
                max_iters: 20,
                ..RobustConfig::default()
            },
        );
        assert!(
            !orphan_bins.valid[0],
            "orphan bin must be deactivated, not clamped to max_bias_fold"
        );
        assert_eq!(orphan_bins.weights[0], 0.0);
        assert!(orphan_bins.valid[2] && orphan_bins.valid[4] && orphan_bins.valid[6]);
    }
}
