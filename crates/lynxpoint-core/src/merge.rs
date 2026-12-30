//! Deterministic multi-resolution (finest-resolution-wins) loop merging and
//! cross-replicate consensus loop calling.

use std::collections::HashMap;

use crate::cluster::LoopCall;

/// A loop call annotated with its winning (finest) resolution and all supporting resolutions.
#[derive(Debug, Clone, PartialEq)]
pub struct MergedLoopCall {
    /// Winning (finest-resolution) loop call coordinates and statistics.
    pub call: LoopCall,
    /// Resolution (bp) at which `call` was called.
    pub resolution_bp: u64,
    /// Sorted ascending unique list of resolutions (bp) supporting this loop
    /// (always includes `resolution_bp`).
    pub supporting_resolutions: Vec<u64>,
}

/// Configuration for deterministic multi-resolution merging.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultiResMergeConfig {
    /// Explicit fixed Chebyshev distance tolerance (bp) between anchor midpoints.
    /// When `None`, defaults to `max(5_000, 2 * coarse_res)`.
    pub merge_radius_bp: Option<u64>,
    /// Optional HiCPeaks-style conservative coarse-support filter (bp): fine loops with
    /// `resolution_bp < bp` are retained only if supported by at least one resolution `>= bp`
    /// (unless exempted as short-range via `coarse_support_min_dist_bp`).
    pub require_coarse_support_bp: Option<u64>,
    /// Genomic span cutoff (bp) below which fine loops are automatically exempted from
    /// `require_coarse_support_bp` (defaults to the target coarse tier's effective `min_dist_bp`).
    pub coarse_support_min_dist_bp: Option<u64>,
}

impl MultiResMergeConfig {
    /// Effective Chebyshev matching radius (bp) for a given coarse resolution.
    #[inline]
    pub fn radius_for_coarse_res(&self, coarse_res: u64) -> u64 {
        self.merge_radius_bp
            .unwrap_or_else(|| coarse_res.saturating_mul(2).max(5_000))
    }
}

/// A consensus loop call supported across multiple biological/technical replicates.
#[derive(Debug, Clone, PartialEq)]
pub struct ConsensusLoopCall {
    /// Representative (finest-resolution, highest-signal) loop call, with
    /// `supporting_resolutions` unioned across all matched replicate calls.
    pub merged: MergedLoopCall,
    /// Number of distinct replicates supporting this consensus loop.
    pub n_replicates_supported: usize,
    /// Sorted ascending 1-based replicate indices supporting this loop (e.g. `[1, 2]`).
    pub supporting_replicates: Vec<usize>,
    /// Mean raw observed contact count across supporting replicate calls.
    pub rep_observed_mean: f64,
    /// Mean balanced contact frequency across supporting replicate calls.
    pub rep_balanced_mean: f64,
    /// Maximum of `max(fdr_D, fdr_LL, fdr_H, fdr_V)` across supporting replicate calls.
    pub rep_max_fdr: f64,
}

/// Configuration for cross-replicate consensus loop merging.
#[derive(Debug, Clone, Copy)]
pub struct ReplicateConsensusConfig {
    /// Minimum number of supporting replicates required to retain a consensus loop.
    pub min_replicates: usize,
    /// Explicit fixed Chebyshev distance tolerance (bp) across replicates.
    /// When `None`, defaults to `max(5_000, 2 * max(res_a, res_b))`.
    pub rep_radius_bp: Option<u64>,
}

impl ReplicateConsensusConfig {
    /// Default minimum replicate support for `n_replicates` inputs (`ceil(n/2)`, min `2` when `n >= 2`).
    #[inline]
    pub fn default_min_replicates(n_replicates: usize) -> usize {
        if n_replicates <= 1 {
            n_replicates
        } else {
            n_replicates.div_ceil(2).max(2)
        }
    }

    /// Effective Chebyshev matching radius (bp) when comparing two calls at resolutions `res_a`, `res_b`.
    #[inline]
    pub fn radius_for_pair(&self, res_a: u64, res_b: u64) -> u64 {
        self.rep_radius_bp
            .unwrap_or_else(|| res_a.max(res_b).saturating_mul(2).max(5_000))
    }
}

/// Exact doubled anchor midpoint `start + end` (avoids 0.5 bp integer truncation).
#[inline]
fn mid_2x(start: u64, end: u64) -> u128 {
    u128::from(start) + u128::from(end)
}

/// Exact doubled Chebyshev and L1 anchor-midpoint distances `(cheb_2x, l1_2x)`.
#[inline]
fn anchor_dist_2x(a: &LoopCall, b: &LoopCall) -> (u128, u128) {
    let d1 = mid_2x(a.start1, a.end1).abs_diff(mid_2x(b.start1, b.end1));
    let d2 = mid_2x(a.start2, a.end2).abs_diff(mid_2x(b.start2, b.end2));
    (d1.max(d2), d1 + d2)
}

fn build_chrom_rank(chrom_order: &[String]) -> HashMap<&str, usize> {
    let mut map = HashMap::with_capacity(chrom_order.len());
    for (idx, c) in chrom_order.iter().enumerate() {
        map.entry(c.as_str()).or_insert(idx);
    }
    map
}

/// Merge loop calls across multiple resolutions using deterministic **finest-resolution-wins**
/// matching within Chebyshev anchor-midpoint distance `<= radius_for_coarse_res(coarse_res)`.
///
/// - Resolutions are processed strictly from finest to coarsest.
/// - Calls from a coarser resolution `r` are compared only against already-accepted calls
///   from strictly finer resolutions (`< r`) on the same chromosome.
/// - When a coarser call matches one or more finer calls within tolerance, `r` is recorded
///   in `supporting_resolutions` of every matching finer call and the coarser duplicate is
///   not emitted separately; when unmatched, the coarser call is accepted with
///   `resolution_bp = r`.
/// - Optional `require_coarse_support_bp` retains fine calls (`resolution_bp < bp`) only if
///   supported by a resolution `>= bp` or exempted by `start2 - start1 < coarse_support_min_dist_bp`.
///
/// Output is 100% deterministic and sorted by `(chrom_order, start1, start2, resolution_bp)`.
pub fn merge_multi_resolution(
    mut per_res_calls: Vec<(u64, Vec<LoopCall>)>,
    chrom_order: &[String],
    cfg: MultiResMergeConfig,
) -> Vec<MergedLoopCall> {
    if per_res_calls.is_empty() {
        return Vec::new();
    }

    // Group by resolution in ascending order (finest -> coarsest).
    per_res_calls.sort_unstable_by_key(|(res, _)| *res);
    let mut grouped: Vec<(u64, Vec<LoopCall>)> = Vec::new();
    for (res, calls) in per_res_calls {
        if let Some((last_res, last_calls)) = grouped.last_mut()
            && *last_res == res
        {
            last_calls.extend(calls);
        } else {
            grouped.push((res, calls));
        }
    }

    let chrom_rank = build_chrom_rank(chrom_order);
    let mut accepted_by_chrom: HashMap<String, Vec<MergedLoopCall>> = HashMap::new();

    for (coarse_res, mut calls) in grouped {
        // Deterministic ordering within this resolution tier.
        calls.sort_unstable_by(|a, b| {
            let ra = chrom_rank
                .get(a.chrom.as_str())
                .copied()
                .unwrap_or(usize::MAX);
            let rb = chrom_rank
                .get(b.chrom.as_str())
                .copied()
                .unwrap_or(usize::MAX);
            ra.cmp(&rb)
                .then_with(|| a.chrom.cmp(&b.chrom))
                .then_with(|| a.start1.cmp(&b.start1))
                .then_with(|| a.start2.cmp(&b.start2))
                .then_with(|| b.observed.total_cmp(&a.observed))
                .then_with(|| b.balanced.total_cmp(&a.balanced))
        });

        let tol_2x = u128::from(cfg.radius_for_coarse_res(coarse_res)) * 2;

        // Partition incoming calls by chromosome so we build the sorted mid1 index once per chrom.
        let mut by_chrom: HashMap<String, Vec<LoopCall>> = HashMap::new();
        for lp in calls {
            by_chrom.entry(lp.chrom.clone()).or_default().push(lp);
        }

        // Process chromosomes in deterministic order.
        let mut chrom_keys: Vec<String> = by_chrom.keys().cloned().collect();
        chrom_keys.sort_unstable_by(|a, b| {
            let ra = chrom_rank.get(a.as_str()).copied().unwrap_or(usize::MAX);
            let rb = chrom_rank.get(b.as_str()).copied().unwrap_or(usize::MAX);
            ra.cmp(&rb).then_with(|| a.cmp(b))
        });

        for chrom in chrom_keys {
            let tier_calls = by_chrom.remove(&chrom).unwrap_or_default();
            let accepted = accepted_by_chrom.entry(chrom).or_default();
            let n_finer = accepted.len();

            if n_finer == 0 {
                // Finest tier (or first tier with calls on this chromosome): accept all.
                for lp in tier_calls {
                    accepted.push(MergedLoopCall {
                        call: lp,
                        resolution_bp: coarse_res,
                        supporting_resolutions: vec![coarse_res],
                    });
                }
                continue;
            }

            // Build sorted mid1_2x index over strictly finer accepted calls (`0..n_finer`).
            let mut finer_index: Vec<(u128, usize)> = accepted[..n_finer]
                .iter()
                .enumerate()
                .map(|(idx, m)| (mid_2x(m.call.start1, m.call.end1), idx))
                .collect();
            finer_index.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut newly_accepted: Vec<MergedLoopCall> = Vec::new();
            for lp in tier_calls {
                let m1 = mid_2x(lp.start1, lp.end1);
                let lo = m1.saturating_sub(tol_2x);
                let hi = m1.saturating_add(tol_2x);

                let start_pos = finer_index.partition_point(|&(x, _)| x < lo);
                let mut matched_any = false;
                for &(x, acc_idx) in &finer_index[start_pos..] {
                    if x > hi {
                        break;
                    }
                    let (cheb_2x, _) = anchor_dist_2x(&accepted[acc_idx].call, &lp);
                    if cheb_2x <= tol_2x {
                        matched_any = true;
                        let sup = &mut accepted[acc_idx].supporting_resolutions;
                        if !sup.contains(&coarse_res) {
                            sup.push(coarse_res);
                        }
                    }
                }

                if !matched_any {
                    newly_accepted.push(MergedLoopCall {
                        call: lp,
                        resolution_bp: coarse_res,
                        supporting_resolutions: vec![coarse_res],
                    });
                }
            }

            accepted.extend(newly_accepted);
        }
    }

    let mut out: Vec<MergedLoopCall> = Vec::new();
    for (_, list) in accepted_by_chrom {
        for mut m in list {
            m.supporting_resolutions.sort_unstable();
            m.supporting_resolutions.dedup();

            if let Some(req_bp) = cfg.require_coarse_support_bp
                && m.resolution_bp < req_bp
            {
                let has_coarse = m.supporting_resolutions.iter().any(|&r| r >= req_bp);
                let span_bp = m.call.start2.abs_diff(m.call.start1);
                let short_range_exempt = cfg
                    .coarse_support_min_dist_bp
                    .is_some_and(|min_d| span_bp < min_d);
                if !has_coarse && !short_range_exempt {
                    continue;
                }
            }
            out.push(m);
        }
    }

    out.sort_unstable_by(|a, b| {
        let ra = chrom_rank
            .get(a.call.chrom.as_str())
            .copied()
            .unwrap_or(usize::MAX);
        let rb = chrom_rank
            .get(b.call.chrom.as_str())
            .copied()
            .unwrap_or(usize::MAX);
        ra.cmp(&rb)
            .then_with(|| a.call.chrom.cmp(&b.call.chrom))
            .then_with(|| a.call.start1.cmp(&b.call.start1))
            .then_with(|| a.call.start2.cmp(&b.call.start2))
            .then_with(|| a.resolution_bp.cmp(&b.resolution_bp))
            .then_with(|| a.call.end1.cmp(&b.call.end1))
            .then_with(|| a.call.end2.cmp(&b.call.end2))
    });

    out
}

/// Merge per-replicate loop call lists into deterministic cross-replicate consensus loops.
///
/// - Within each chromosome, replicate calls are ordered deterministically by
///   `(resolution_bp asc, observed desc, balanced desc, start1 asc, start2 asc, rep_idx asc)`.
/// - Each unassigned seed call greedily matches at most one unused call from each other
///   replicate within Chebyshev anchor-midpoint tolerance `radius_for_pair(res_seed, res_cand)`,
///   breaking ties by `(cheb_dist asc, l1_dist asc, resolution_bp asc, observed desc, balanced desc, start1 asc, start2 asc)`.
/// - Consensus groups supported by at least `cfg.min_replicates` replicates are retained.
pub fn merge_replicate_consensus(
    per_rep_calls: Vec<Vec<MergedLoopCall>>,
    chrom_order: &[String],
    cfg: ReplicateConsensusConfig,
) -> Vec<ConsensusLoopCall> {
    let n_reps = per_rep_calls.len();
    if n_reps == 0 || cfg.min_replicates == 0 || cfg.min_replicates > n_reps {
        return Vec::new();
    }

    let chrom_rank = build_chrom_rank(chrom_order);

    struct RepEntry {
        rep_idx: usize,
        merged: MergedLoopCall,
    }

    let mut by_chrom: HashMap<String, Vec<RepEntry>> = HashMap::new();
    for (rep_idx, calls) in per_rep_calls.into_iter().enumerate() {
        for merged in calls {
            by_chrom
                .entry(merged.call.chrom.clone())
                .or_default()
                .push(RepEntry { rep_idx, merged });
        }
    }

    let mut chrom_keys: Vec<String> = by_chrom.keys().cloned().collect();
    chrom_keys.sort_unstable_by(|a, b| {
        let ra = chrom_rank.get(a.as_str()).copied().unwrap_or(usize::MAX);
        let rb = chrom_rank.get(b.as_str()).copied().unwrap_or(usize::MAX);
        ra.cmp(&rb).then_with(|| a.cmp(b))
    });

    let mut consensus = Vec::new();

    for chrom in chrom_keys {
        let mut entries = by_chrom.remove(&chrom).unwrap_or_default();
        if entries.is_empty() {
            continue;
        }

        // Deterministic seed priority order: finest resolution, strongest signal, coordinates, rep_idx.
        entries.sort_unstable_by(|a, b| {
            a.merged
                .resolution_bp
                .cmp(&b.merged.resolution_bp)
                .then_with(|| b.merged.call.observed.total_cmp(&a.merged.call.observed))
                .then_with(|| b.merged.call.balanced.total_cmp(&a.merged.call.balanced))
                .then_with(|| a.merged.call.start1.cmp(&b.merged.call.start1))
                .then_with(|| a.merged.call.start2.cmp(&b.merged.call.start2))
                .then_with(|| a.merged.call.end1.cmp(&b.merged.call.end1))
                .then_with(|| a.merged.call.end2.cmp(&b.merged.call.end2))
                .then_with(|| a.rep_idx.cmp(&b.rep_idx))
        });

        let max_res = entries
            .iter()
            .map(|e| e.merged.resolution_bp)
            .max()
            .unwrap_or(1);
        let max_tol_2x = u128::from(cfg.radius_for_pair(max_res, max_res)) * 2;

        // Per-replicate sorted index by `mid1_2x` for fast exact window lookup.
        let mut rep_indices: Vec<Vec<(u128, usize)>> = vec![Vec::new(); n_reps];
        for (idx, e) in entries.iter().enumerate() {
            rep_indices[e.rep_idx].push((mid_2x(e.merged.call.start1, e.merged.call.end1), idx));
        }
        for idx_list in &mut rep_indices {
            idx_list.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        let mut used = vec![false; entries.len()];
        let mut group: Vec<usize> = Vec::with_capacity(n_reps);

        for seed_idx in 0..entries.len() {
            if used[seed_idx] {
                continue;
            }
            group.clear();
            group.push(seed_idx);

            let seed = &entries[seed_idx];
            let seed_m1 = mid_2x(seed.merged.call.start1, seed.merged.call.end1);
            let lo = seed_m1.saturating_sub(max_tol_2x);
            let hi = seed_m1.saturating_add(max_tol_2x);

            for (r, idx_list) in rep_indices.iter().enumerate() {
                if r == seed.rep_idx || idx_list.is_empty() {
                    continue;
                }
                let start_pos = idx_list.partition_point(|&(x, _)| x < lo);
                let mut best: Option<(usize, u128, u128)> = None;

                for &(x, cand_idx) in &idx_list[start_pos..] {
                    if x > hi {
                        break;
                    }
                    if used[cand_idx] {
                        continue;
                    }
                    let cand = &entries[cand_idx];
                    let tol_2x = u128::from(
                        cfg.radius_for_pair(seed.merged.resolution_bp, cand.merged.resolution_bp),
                    ) * 2;
                    let (cheb_2x, l1_2x) = anchor_dist_2x(&seed.merged.call, &cand.merged.call);
                    if cheb_2x > tol_2x {
                        continue;
                    }
                    let is_better = match best {
                        None => true,
                        Some((b_idx, b_cheb, b_l1)) => {
                            let bc = &entries[b_idx].merged;
                            let cc = &cand.merged;
                            (cheb_2x, l1_2x, cc.resolution_bp)
                                .cmp(&(b_cheb, b_l1, bc.resolution_bp))
                                .then_with(|| bc.call.observed.total_cmp(&cc.call.observed))
                                .then_with(|| bc.call.balanced.total_cmp(&cc.call.balanced))
                                .then_with(|| cc.call.start1.cmp(&bc.call.start1))
                                .then_with(|| cc.call.start2.cmp(&bc.call.start2))
                                .is_lt()
                        }
                    };
                    if is_better {
                        best = Some((cand_idx, cheb_2x, l1_2x));
                    }
                }

                if let Some((best_idx, _, _)) = best {
                    group.push(best_idx);
                }
            }

            // Only consume replicate calls once the consensus group passes `min_replicates`,
            // so a failed seed never burns another replicate's call needed by a valid group.
            if group.len() < cfg.min_replicates {
                continue;
            }
            for &m_idx in &group {
                used[m_idx] = true;
            }

            // Sort group members by rep_idx ascending for deterministic floating-point summation.
            group.sort_unstable_by_key(|&idx| entries[idx].rep_idx);

            let mut rep_merged = entries[seed_idx].merged.clone();
            let mut supporting_replicates = Vec::with_capacity(group.len());
            let mut sum_obs = 0.0f64;
            let mut sum_bal = 0.0f64;
            let mut max_fdr = 0.0f64;

            for &m_idx in &group {
                let e = &entries[m_idx];
                supporting_replicates.push(e.rep_idx + 1);
                sum_obs += e.merged.call.observed;
                sum_bal += e.merged.call.balanced;
                for &q in &e.merged.call.q_values {
                    if q.is_nan() || (!max_fdr.is_nan() && q > max_fdr) {
                        max_fdr = q;
                    }
                }
                for &r_bp in &e.merged.supporting_resolutions {
                    if !rep_merged.supporting_resolutions.contains(&r_bp) {
                        rep_merged.supporting_resolutions.push(r_bp);
                    }
                }
            }
            rep_merged.supporting_resolutions.sort_unstable();
            rep_merged.supporting_resolutions.dedup();

            let k = group.len() as f64;
            consensus.push(ConsensusLoopCall {
                merged: rep_merged,
                n_replicates_supported: group.len(),
                supporting_replicates,
                rep_observed_mean: sum_obs / k,
                rep_balanced_mean: sum_bal / k,
                rep_max_fdr: max_fdr,
            });
        }
    }

    consensus.sort_unstable_by(|a, b| {
        let ra = chrom_rank
            .get(a.merged.call.chrom.as_str())
            .copied()
            .unwrap_or(usize::MAX);
        let rb = chrom_rank
            .get(b.merged.call.chrom.as_str())
            .copied()
            .unwrap_or(usize::MAX);
        ra.cmp(&rb)
            .then_with(|| a.merged.call.chrom.cmp(&b.merged.call.chrom))
            .then_with(|| a.merged.call.start1.cmp(&b.merged.call.start1))
            .then_with(|| a.merged.call.start2.cmp(&b.merged.call.start2))
            .then_with(|| a.merged.resolution_bp.cmp(&b.merged.resolution_bp))
            .then_with(|| a.merged.call.end1.cmp(&b.merged.call.end1))
            .then_with(|| a.merged.call.end2.cmp(&b.merged.call.end2))
    });

    consensus
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_loop(chrom: &str, start1: u64, start2: u64, res: u64, obs: f64, q: f64) -> LoopCall {
        LoopCall {
            chrom: chrom.to_string(),
            start1,
            end1: start1 + res,
            start2,
            end2: start2 + res,
            bin1: (start1 / res) as u32,
            bin2: (start2 / res) as u32,
            observed: obs,
            balanced: obs * 0.01,
            expected: [obs / 4.0; 4],
            fold: [4.0; 4],
            q_values: [q; 4],
            centroid1: start1,
            centroid2: start2,
            cluster_size: 3,
            cluster_radius_bp: res,
            peak_width: 2,
            donut_width: 5,
        }
    }

    #[test]
    fn finest_resolution_wins_and_tracks_supporting_resolutions() {
        let l_1k = mk_loop("chr1", 100_000, 300_000, 1_000, 30.0, 1e-6);
        let l_2k = mk_loop("chr1", 100_000, 300_000, 2_000, 55.0, 1e-8);
        let l_5k = mk_loop("chr1", 100_000, 300_000, 5_000, 120.0, 1e-10);
        // Coarse-only loop at 5 kb far away
        let l_5k_only = mk_loop("chr1", 800_000, 1_200_000, 5_000, 90.0, 1e-7);

        let merged = merge_multi_resolution(
            vec![
                (5_000, vec![l_5k, l_5k_only]),
                (1_000, vec![l_1k.clone()]),
                (2_000, vec![l_2k]),
            ],
            &["chr1".into()],
            MultiResMergeConfig::default(),
        );

        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].resolution_bp, 1_000);
        assert_eq!(merged[0].call, l_1k);
        assert_eq!(merged[0].supporting_resolutions, vec![1_000, 2_000, 5_000]);

        assert_eq!(merged[1].resolution_bp, 5_000);
        assert_eq!(merged[1].supporting_resolutions, vec![5_000]);
    }

    #[test]
    fn default_merge_radius_uses_max_5kb_or_2x_coarse() {
        let cfg = MultiResMergeConfig::default();
        assert_eq!(cfg.radius_for_coarse_res(1_000), 5_000);
        assert_eq!(cfg.radius_for_coarse_res(2_000), 5_000);
        assert_eq!(cfg.radius_for_coarse_res(5_000), 10_000);
        assert_eq!(cfg.radius_for_coarse_res(10_000), 20_000);
        assert_eq!(cfg.radius_for_coarse_res(25_000), 50_000);
    }

    #[test]
    fn require_coarse_support_filters_long_range_and_exempts_short_range() {
        // Long-range 1 kb loop supported at 5 kb -> KEPT
        let l_1k_supported = mk_loop("chr1", 100_000, 300_000, 1_000, 30.0, 1e-6);
        let l_5k_support = mk_loop("chr1", 100_000, 300_000, 5_000, 90.0, 1e-8);
        // Long-range 1 kb loop (span 200 kb >= 40 kb) NOT supported at 5 kb -> DROPPED
        let l_1k_unsupported = mk_loop("chr1", 500_000, 700_000, 1_000, 25.0, 1e-5);
        // Short-range 1 kb E-P loop (span 25 kb < 40 kb coarse min_dist) NOT supported at 5 kb -> EXEMPT & KEPT
        let l_1k_short_ep = mk_loop("chr1", 900_000, 925_000, 1_000, 40.0, 1e-7);

        let cfg = MultiResMergeConfig {
            merge_radius_bp: None,
            require_coarse_support_bp: Some(5_000),
            coarse_support_min_dist_bp: Some(40_000),
        };
        let merged = merge_multi_resolution(
            vec![
                (1_000, vec![l_1k_supported, l_1k_unsupported, l_1k_short_ep]),
                (5_000, vec![l_5k_support]),
            ],
            &["chr1".into()],
            cfg,
        );

        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].call.start1, 100_000);
        assert_eq!(merged[0].supporting_resolutions, vec![1_000, 5_000]);
        assert_eq!(merged[1].call.start1, 900_000);
        assert_eq!(merged[1].supporting_resolutions, vec![1_000]);

        // With coarse_support_min_dist_bp = Some(0), short-range loop is also filtered out.
        let strict_cfg = MultiResMergeConfig {
            merge_radius_bp: None,
            require_coarse_support_bp: Some(5_000),
            coarse_support_min_dist_bp: Some(0),
        };
        let strict = merge_multi_resolution(
            vec![
                (
                    1_000,
                    vec![
                        mk_loop("chr1", 100_000, 300_000, 1_000, 30.0, 1e-6),
                        mk_loop("chr1", 900_000, 925_000, 1_000, 40.0, 1e-7),
                    ],
                ),
                (
                    5_000,
                    vec![mk_loop("chr1", 100_000, 300_000, 5_000, 90.0, 1e-8)],
                ),
            ],
            &["chr1".into()],
            strict_cfg,
        );
        assert_eq!(strict.len(), 1);
        assert_eq!(strict[0].call.start1, 100_000);
    }

    #[test]
    fn replicate_consensus_filters_noise_and_summarizes_shared_loops() {
        let rep1 = vec![
            MergedLoopCall {
                call: mk_loop("chr1", 100_000, 300_000, 5_000, 80.0, 1e-6),
                resolution_bp: 5_000,
                supporting_resolutions: vec![5_000],
            },
            // Rep1-specific noise
            MergedLoopCall {
                call: mk_loop("chr1", 400_000, 600_000, 5_000, 45.0, 1e-4),
                resolution_bp: 5_000,
                supporting_resolutions: vec![5_000],
            },
        ];
        let rep2 = vec![
            // Shifted by 1 bin (5 kb <= default 10 kb rep radius)
            MergedLoopCall {
                call: mk_loop("chr1", 105_000, 300_000, 5_000, 100.0, 1e-4),
                resolution_bp: 5_000,
                supporting_resolutions: vec![5_000, 10_000],
            },
            // Rep2-specific noise
            MergedLoopCall {
                call: mk_loop("chr1", 700_000, 900_000, 5_000, 50.0, 1e-5),
                resolution_bp: 5_000,
                supporting_resolutions: vec![5_000],
            },
        ];

        let cfg = ReplicateConsensusConfig {
            min_replicates: 2,
            rep_radius_bp: None,
        };
        let out = merge_replicate_consensus(vec![rep1, rep2], &["chr1".into()], cfg);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].n_replicates_supported, 2);
        assert_eq!(out[0].supporting_replicates, vec![1, 2]);
        assert!((out[0].rep_observed_mean - 90.0).abs() < 1e-12);
        assert!((out[0].rep_max_fdr - 1e-4).abs() < 1e-15);
        // Stronger rep2 seeded first (obs=100 > obs=80), and unioned supporting_resolutions = [5000, 10000].
        assert_eq!(out[0].merged.call.start1, 105_000);
        assert_eq!(out[0].merged.supporting_resolutions, vec![5_000, 10_000]);
    }

    #[test]
    fn failed_seed_does_not_consume_replicate_calls_needed_by_valid_consensus_group() {
        // 3 replicates, min_replicates = 3, rep_radius = 10 kb:
        // Rep 1 has A at 100 kb (obs 200); Rep 2 has B at 108 kb (obs 150); Rep 3 has C at 115 kb (obs 140).
        // Seed A matches B (8 kb <= 10 kb) but misses C (15 kb > 10 kb) -> group size 2 < 3 -> fails.
        // Because failed seed A does NOT consume B, seed B then matches both A (8 kb) and C (7 kb) -> valid 3-rep group!
        let rep1 = vec![MergedLoopCall {
            call: mk_loop("chr1", 100_000, 300_000, 5_000, 200.0, 1e-6),
            resolution_bp: 5_000,
            supporting_resolutions: vec![5_000],
        }];
        let rep2 = vec![MergedLoopCall {
            call: mk_loop("chr1", 108_000, 300_000, 5_000, 150.0, 1e-6),
            resolution_bp: 5_000,
            supporting_resolutions: vec![5_000],
        }];
        let rep3 = vec![MergedLoopCall {
            call: mk_loop("chr1", 115_000, 300_000, 5_000, 140.0, 1e-6),
            resolution_bp: 5_000,
            supporting_resolutions: vec![5_000],
        }];
        let cfg = ReplicateConsensusConfig {
            min_replicates: 3,
            rep_radius_bp: Some(10_000),
        };
        let out = merge_replicate_consensus(vec![rep1, rep2, rep3], &["chr1".into()], cfg);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].n_replicates_supported, 3);
        assert_eq!(out[0].supporting_replicates, vec![1, 2, 3]);
        assert_eq!(out[0].merged.call.start1, 108_000);
    }
}
