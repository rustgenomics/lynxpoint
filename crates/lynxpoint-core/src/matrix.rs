//! Sparse upper-triangular banded CSR contact storage and bin metadata.
//!
//! Designed strictly with a zero-dense-matrix policy: only nonzero cis contacts
//! within `1 <= j - i <= max_dist_bins` are retained per chromosome, decoupled
//! from balancing weights (`BinMetadata`) so alternative callers can reuse the
//! exact same contact slab.

use std::fmt;

/// Per-chromosome bin balancing weights and O(1) validity queries.
#[derive(Debug, Clone)]
pub struct BinMetadata {
    /// Multiplicative Cooler balancing weights (`balanced = raw * w[i] * w[j]`).
    /// Invalid / masked bins store `0.0`.
    pub weights: Vec<f64>,
    /// Inverse weights (`1.0 / w[i]`) for valid bins, `0.0` for invalid bins.
    pub inv_weights: Vec<f64>,
    /// `true` iff bin `i` is valid (`weight.is_finite() && weight > 0.0`).
    pub valid: Vec<bool>,
    /// Prefix sum of invalid bins (`bad_prefix.len() == n_bins + 1`).
    /// Number of invalid bins in `[lo, hi]` inclusive is `bad_prefix[hi + 1] - bad_prefix[lo]`.
    pub bad_prefix: Vec<u32>,
    /// Number of near-diagonal offsets ignored during balancing (typically 2: d = 0, 1).
    pub ignore_diags: usize,
}

impl BinMetadata {
    /// Construct bin metadata from Cooler weights.
    ///
    /// If `divisive_weights` is true (e.g. legacy KR vectors stored as divisors),
    /// weights are inverted into multiplicative Cooler convention (`balanced = raw * w_i * w_j`).
    pub fn from_weights(raw_weights: Vec<f64>, divisive_weights: bool, ignore_diags: usize) -> Self {
        let n = raw_weights.len();
        let mut weights = Vec::with_capacity(n);
        let mut inv_weights = Vec::with_capacity(n);
        let mut valid = Vec::with_capacity(n);
        let mut bad_prefix = Vec::with_capacity(n + 1);
        bad_prefix.push(0u32);
        let mut bad_count = 0u32;

        for w_raw in raw_weights {
            let is_ok = w_raw.is_finite() && w_raw > 0.0;
            if is_ok {
                let w = if divisive_weights { 1.0 / w_raw } else { w_raw };
                let inv = if divisive_weights { w_raw } else { 1.0 / w_raw };
                weights.push(w);
                inv_weights.push(inv);
                valid.push(true);
            } else {
                weights.push(0.0);
                inv_weights.push(0.0);
                valid.push(false);
                bad_count += 1;
            }
            bad_prefix.push(bad_count);
        }

        Self {
            weights,
            inv_weights,
            valid,
            bad_prefix,
            ignore_diags,
        }
    }

    /// Number of genomic bins on this chromosome.
    #[inline]
    pub fn len(&self) -> usize {
        self.valid.len()
    }

    /// Returns `true` if the chromosome has zero bins.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.valid.is_empty()
    }

    /// Returns `true` iff `[lo, hi]` (inclusive) lies completely inside `0..n_bins`
    /// and contains zero invalid/masked bins.
    #[inline]
    pub fn is_window_clean(&self, lo: isize, hi: isize) -> bool {
        if lo < 0 || hi < lo {
            return false;
        }
        let lo_u = lo as usize;
        let hi_u = hi as usize;
        if hi_u >= self.valid.len() {
            return false;
        }
        self.bad_prefix[hi_u + 1] == self.bad_prefix[lo_u]
    }

    /// Count of invalid bins inside `[lo, hi]` inclusive (clamped to `0..n_bins`).
    #[inline]
    pub fn bad_count_in(&self, lo: usize, hi: usize) -> u32 {
        if lo > hi || lo >= self.valid.len() {
            return 0;
        }
        let hi_clamped = hi.min(self.valid.len() - 1);
        self.bad_prefix[hi_clamped + 1] - self.bad_prefix[lo]
    }

    /// Returns a boolean mask marking bins within `±radius` of any invalid/gap bin.
    pub fn gap_vicinity_mask(&self, radius: usize) -> Vec<bool> {
        let n = self.valid.len();
        let mut bad = vec![false; n];
        for (i, slot) in bad.iter_mut().enumerate() {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(n.saturating_sub(1));
            if self.bad_prefix[hi + 1] > self.bad_prefix[lo] {
                *slot = true;
            }
        }
        bad
    }

    /// Mask out any bin where `blacklisted[i]` is `true` (`valid[i] = false`,
    /// `weights[i] = 0.0`, `inv_weights[i] = 0.0`) and rebuild `bad_prefix`.
    pub fn apply_mask(&mut self, blacklisted: &[bool]) {
        let n = self.valid.len();
        let limit = n.min(blacklisted.len());
        let mut any_changed = false;
        for i in 0..limit {
            if blacklisted[i] && self.valid[i] {
                self.valid[i] = false;
                self.weights[i] = 0.0;
                self.inv_weights[i] = 0.0;
                any_changed = true;
            }
        }
        if any_changed {
            self.bad_prefix.clear();
            self.bad_prefix.reserve(n + 1);
            self.bad_prefix.push(0u32);
            let mut bad_count = 0u32;
            for &ok in &self.valid {
                if !ok {
                    bad_count += 1;
                }
                self.bad_prefix.push(bad_count);
            }
        }
    }
}

/// Sparse upper-triangular banded CSR contact matrix for a single chromosome.
///
/// Stores only raw nonzero cis contacts `(i, j)` with `1 <= j - i <= max_dist_bins`,
/// sorted by ascending `j` within each row `i`.
#[derive(Clone)]
pub struct ChromMatrix {
    pub chrom: String,
    pub chrom_len_bp: u64,
    pub resolution: u64,
    pub n_bins: usize,
    pub max_dist_bins: usize,
    /// CSR row offsets, length `n_bins + 1`.
    pub row_ptr: Vec<usize>,
    /// Column bin indices (`u32` supports chromosomes up to 4B bins), strictly `> row`.
    pub col_idx: Vec<u32>,
    /// Raw contact counts corresponding to each `(row, col_idx)` entry.
    pub counts: Vec<f64>,
}

impl fmt::Debug for ChromMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChromMatrix")
            .field("chrom", &self.chrom)
            .field("n_bins", &self.n_bins)
            .field("resolution", &self.resolution)
            .field("max_dist_bins", &self.max_dist_bins)
            .field("nnz", &self.col_idx.len())
            .finish()
    }
}

impl ChromMatrix {
    /// Construct a `ChromMatrix` from pre-built CSR arrays.
    ///
    /// # Panics
    /// Panics if CSR invariants (`row_ptr.len() == n_bins + 1`, `col_idx.len() == counts.len()`)
    /// are violated.
    #[allow(clippy::too_many_arguments)]
    pub fn from_csr(
        chrom: String,
        chrom_len_bp: u64,
        resolution: u64,
        n_bins: usize,
        max_dist_bins: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<u32>,
        counts: Vec<f64>,
    ) -> Self {
        assert_eq!(row_ptr.len(), n_bins + 1, "CSR row_ptr length mismatch");
        assert_eq!(
            col_idx.len(),
            counts.len(),
            "CSR col_idx/counts length mismatch"
        );
        assert_eq!(
            *row_ptr.last().unwrap_or(&0),
            col_idx.len(),
            "CSR final row_ptr must equal nnz"
        );
        Self {
            chrom,
            chrom_len_bp,
            resolution,
            n_bins,
            max_dist_bins,
            row_ptr,
            col_idx,
            counts,
        }
    }

    /// Construct a banded CSR matrix from unsorted `(i, j, count)` triplets.
    ///
    /// Automatically folds `(i, j)` to upper triangle (`i < j`), sums duplicates,
    /// and discards entries with `j == i`, `j - i > max_dist_bins`, `count <= 0`,
    /// or out-of-bounds indices.
    pub fn from_triplets(
        chrom: String,
        chrom_len_bp: u64,
        resolution: u64,
        n_bins: usize,
        max_dist_bins: usize,
        triplets: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Self {
        let mut entries: Vec<(u32, u32, f64)> = Vec::new();
        for (a, b, c) in triplets {
            if !c.is_finite() || c <= 0.0 || a >= n_bins || b >= n_bins || a == b {
                continue;
            }
            let (i, j) = if a < b { (a, b) } else { (b, a) };
            if j - i <= max_dist_bins {
                entries.push((i as u32, j as u32, c));
            }
        }

        entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));

        let mut row_ptr = vec![0usize; n_bins + 1];
        let mut col_idx = Vec::with_capacity(entries.len());
        let mut counts = Vec::with_capacity(entries.len());

        let mut idx = 0usize;
        while idx < entries.len() {
            let (i, j, mut sum) = entries[idx];
            idx += 1;
            while idx < entries.len() && entries[idx].0 == i && entries[idx].1 == j {
                sum += entries[idx].2;
                idx += 1;
            }
            if sum > 0.0 {
                row_ptr[i as usize + 1] += 1;
                col_idx.push(j);
                counts.push(sum);
            }
        }

        for r in 0..n_bins {
            row_ptr[r + 1] += row_ptr[r];
        }

        Self::from_csr(
            chrom,
            chrom_len_bp,
            resolution,
            n_bins,
            max_dist_bins,
            row_ptr,
            col_idx,
            counts,
        )
    }

    /// Number of stored nonzero upper-triangular pixels.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Column indices and raw counts for row `i`.
    #[inline]
    pub fn row(&self, i: usize) -> (&[u32], &[f64]) {
        let start = self.row_ptr[i];
        let end = self.row_ptr[i + 1];
        (&self.col_idx[start..end], &self.counts[start..end])
    }

    /// Look up raw count at `(i, j)` with `i < j`. Returns `0.0` if absent.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i >= j || j >= self.n_bins || j - i > self.max_dist_bins {
            return 0.0;
        }
        let (cols, vals) = self.row(i);
        match cols.binary_search(&(j as u32)) {
            Ok(pos) => vals[pos],
            Err(_) => 0.0,
        }
    }

    /// Approximate heap memory footprint of the sparse CSR arrays in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.row_ptr.len() * size_of::<usize>()
            + self.col_idx.len() * size_of::<u32>()
            + self.counts.len() * size_of::<f64>()
    }
}

/// Combined per-chromosome sparse contacts and bin metadata.
#[derive(Debug, Clone)]
pub struct ChromData {
    pub matrix: ChromMatrix,
    pub bins: BinMetadata,
}

/// Incremental pooled sparse CSR accumulator for summing raw cis counts across
/// replicates chromosome-by-chromosome while keeping peak RAM bounded to at most
/// 3 single-chromosome CSRs transiently during each two-way merge.
#[derive(Debug, Clone)]
pub struct PooledChromMatrix {
    pub matrix: ChromMatrix,
    /// Optional per-pixel count of replicates with raw count `>= min_rep_count`,
    /// aligned 1-to-1 with `matrix.col_idx` / `matrix.counts`.
    pub rep_support: Option<Vec<u16>>,
    min_rep_count: Option<f64>,
}

impl PooledChromMatrix {
    /// Initialize the pooled accumulator from the first replicate's matrix.
    pub fn from_first(first: ChromMatrix, min_rep_count: Option<f64>) -> Self {
        let rep_support = min_rep_count.map(|thresh| {
            first
                .counts
                .iter()
                .map(|&c| u16::from(c >= thresh))
                .collect()
        });
        Self {
            matrix: first,
            rep_support,
            min_rep_count,
        }
    }

    /// Construct a `PooledChromMatrix` from pre-built pooled CSR and optional support counts.
    pub fn from_parts(
        matrix: ChromMatrix,
        rep_support: Option<Vec<u16>>,
        min_rep_count: Option<f64>,
    ) -> Self {
        Self {
            matrix,
            rep_support,
            min_rep_count,
        }
    }

    /// Add another replicate's banded CSR matrix into this pooled matrix via deterministic
    /// O(nnz) row-by-row sorted merging, using the `min_rep_count` threshold configured in
    /// [`Self::from_first`].
    pub fn add_replicate(&mut self, other: &ChromMatrix) -> Result<(), String> {
        if self.matrix.chrom != other.chrom {
            return Err(format!(
                "Cannot pool mismatched chromosomes '{}' and '{}'",
                self.matrix.chrom, other.chrom
            ));
        }
        if self.matrix.resolution != other.resolution {
            return Err(format!(
                "Cannot pool '{}' with mismatched resolutions {} bp vs {} bp",
                self.matrix.chrom, self.matrix.resolution, other.resolution
            ));
        }
        if self.matrix.n_bins != other.n_bins || self.matrix.chrom_len_bp != other.chrom_len_bp {
            return Err(format!(
                "Cannot pool '{}' with mismatched dimensions ({} bins / {} bp vs {} bins / {} bp)",
                self.matrix.chrom,
                self.matrix.n_bins,
                self.matrix.chrom_len_bp,
                other.n_bins,
                other.chrom_len_bp
            ));
        }

        let n = self.matrix.n_bins;
        let est_nnz = self.matrix.nnz().max(other.nnz());
        let mut row_ptr = vec![0usize; n + 1];
        let mut col_idx = Vec::with_capacity(est_nnz);
        let mut counts = Vec::with_capacity(est_nnz);
        let track_sup = self.min_rep_count.is_some();
        let thresh = self.min_rep_count.unwrap_or(0.0);
        let mut new_sup = if track_sup {
            Vec::with_capacity(est_nnz)
        } else {
            Vec::new()
        };

        for r in 0..n {
            let a_start = self.matrix.row_ptr[r];
            let a_end = self.matrix.row_ptr[r + 1];
            let b_start = other.row_ptr[r];
            let b_end = other.row_ptr[r + 1];

            let a_cols = &self.matrix.col_idx[a_start..a_end];
            let a_vals = &self.matrix.counts[a_start..a_end];
            let b_cols = &other.col_idx[b_start..b_end];
            let b_vals = &other.counts[b_start..b_end];

            let mut ia = 0usize;
            let mut ib = 0usize;
            while ia < a_cols.len() && ib < b_cols.len() {
                let ca = a_cols[ia];
                let cb = b_cols[ib];
                match ca.cmp(&cb) {
                    std::cmp::Ordering::Less => {
                        col_idx.push(ca);
                        counts.push(a_vals[ia]);
                        if track_sup {
                            let s = self
                                .rep_support
                                .as_ref()
                                .map_or(0, |v| v[a_start + ia]);
                            new_sup.push(s);
                        }
                        ia += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        col_idx.push(cb);
                        counts.push(b_vals[ib]);
                        if track_sup {
                            new_sup.push(u16::from(b_vals[ib] >= thresh));
                        }
                        ib += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        col_idx.push(ca);
                        counts.push(a_vals[ia] + b_vals[ib]);
                        if track_sup {
                            let sa = self
                                .rep_support
                                .as_ref()
                                .map_or(0, |v| v[a_start + ia]);
                            let sb = u16::from(b_vals[ib] >= thresh);
                            new_sup.push(sa.saturating_add(sb));
                        }
                        ia += 1;
                        ib += 1;
                    }
                }
            }
            while ia < a_cols.len() {
                col_idx.push(a_cols[ia]);
                counts.push(a_vals[ia]);
                if track_sup {
                    let s = self
                        .rep_support
                        .as_ref()
                        .map_or(0, |v| v[a_start + ia]);
                    new_sup.push(s);
                }
                ia += 1;
            }
            while ib < b_cols.len() {
                col_idx.push(b_cols[ib]);
                counts.push(b_vals[ib]);
                if track_sup {
                    new_sup.push(u16::from(b_vals[ib] >= thresh));
                }
                ib += 1;
            }
            row_ptr[r + 1] = col_idx.len();
        }

        self.matrix = ChromMatrix::from_csr(
            self.matrix.chrom.clone(),
            self.matrix.chrom_len_bp,
            self.matrix.resolution,
            n,
            self.matrix.max_dist_bins.max(other.max_dist_bins),
            row_ptr,
            col_idx,
            counts,
        );
        self.rep_support = if track_sup { Some(new_sup) } else { None };
        Ok(())
    }

    /// Look up the number of replicates supporting pixel `(i, j)` (`i < j`) above
    /// `min_rep_count`. Returns `0` if absent or if support tracking is disabled.
    #[inline]
    pub fn support_at(&self, i: usize, j: usize) -> u16 {
        let Some(ref sup) = self.rep_support else {
            return 0;
        };
        if i >= j || j >= self.matrix.n_bins {
            return 0;
        }
        let start = self.matrix.row_ptr[i];
        let end = self.matrix.row_ptr[i + 1];
        let cols = &self.matrix.col_idx[start..end];
        match cols.binary_search(&(j as u32)) {
            Ok(pos) => sup[start + pos],
            Err(_) => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_chrom_matrix_sums_and_tracks_support() {
        let m1 = ChromMatrix::from_triplets(
            "chr1".into(),
            60_000,
            10_000,
            6,
            5,
            vec![(0, 2, 10.0), (1, 4, 3.0), (2, 5, 8.0)],
        );
        let m2 = ChromMatrix::from_triplets(
            "chr1".into(),
            60_000,
            10_000,
            6,
            5,
            vec![(0, 2, 6.0), (1, 4, 7.0), (0, 3, 9.0)],
        );
        let mut pooled = PooledChromMatrix::from_first(m1, Some(5.0));
        pooled.add_replicate(&m2).unwrap();

        assert_eq!(pooled.matrix.get(0, 2), 16.0);
        assert_eq!(pooled.support_at(0, 2), 2); // 10 >= 5 and 6 >= 5
        assert_eq!(pooled.matrix.get(1, 4), 10.0);
        assert_eq!(pooled.support_at(1, 4), 1); // 3 < 5, 7 >= 5
        assert_eq!(pooled.matrix.get(2, 5), 8.0);
        assert_eq!(pooled.support_at(2, 5), 1); // rep1 only
        assert_eq!(pooled.matrix.get(0, 3), 9.0);
        assert_eq!(pooled.support_at(0, 3), 1); // rep2 only
        assert_eq!(pooled.support_at(1, 3), 0); // absent
    }

    #[test]
    fn bin_metadata_apply_mask_rebuilds_bad_prefix() {
        let mut bins = BinMetadata::from_weights(vec![0.5, 0.5, 0.5, 0.5, 0.5], false, 2);
        assert!(bins.is_window_clean(0, 4));
        bins.apply_mask(&[false, true, false, true, false]);
        assert_eq!(bins.valid, vec![true, false, true, false, true]);
        assert_eq!(bins.weights[1], 0.0);
        assert_eq!(bins.inv_weights[3], 0.0);
        assert_eq!(bins.bad_count_in(0, 4), 2);
        assert_eq!(bins.bad_count_in(0, 1), 1);
        assert!(!bins.is_window_clean(0, 2));
        assert!(bins.is_window_clean(2, 2));
    }
}
