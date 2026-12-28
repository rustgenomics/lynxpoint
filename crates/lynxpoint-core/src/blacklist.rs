//! Optional genomic blacklist BED (`.bed` / `.bed.gz`) parsing and per-chromosome bin masking.
//!
//! Any genomic bin overlapping a 0-based half-open `[start, end)` blacklist interval is
//! marked invalid (`valid[i] = false`, `weight[i] = 0.0`) before ICE balancing, expected
//! curve computation, and 4-kernel scanning.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;

use crate::io::IoError;

/// Parsed and interval-merged genomic blacklist indexed by chromosome name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Blacklist {
    intervals: HashMap<String, Vec<(u64, u64)>>,
}

impl Blacklist {
    /// Construct a `Blacklist` from `(chrom, start, end)` 0-based half-open intervals.
    ///
    /// Intervals with `end <= start` are ignored; overlapping or adjacent intervals on the
    /// same chromosome are sorted and merged.
    pub fn from_intervals(
        iter: impl IntoIterator<Item = (String, u64, u64)>,
    ) -> Self {
        let mut by_chrom: HashMap<String, Vec<(u64, u64)>> = HashMap::new();
        for (chrom, start, end) in iter {
            if end > start {
                by_chrom.entry(chrom).or_default().push((start, end));
            }
        }
        for ivs in by_chrom.values_mut() {
            merge_intervals_in_place(ivs);
        }
        Self {
            intervals: by_chrom,
        }
    }

    /// Load a standard 3+ column BED file (plain `.bed` or gzipped `.bed.gz` / `.bed.bgz`).
    ///
    /// Ignores blank lines and header/comment lines starting with `#`, `track`, or `browser`.
    /// Returns [`IoError::Malformed`] on non-header lines with fewer than 3 columns or
    /// non-integer `start`/`end` coordinates.
    pub fn from_bed(path: &Path) -> Result<Self, IoError> {
        let mut probe = File::open(path)?;
        let mut magic = [0u8; 2];
        let n_read = probe.read(&mut magic)?;
        let is_gz = (n_read == 2 && magic == [0x1f, 0x8b])
            || path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));

        let file = File::open(path)?;
        let reader: Box<dyn BufRead> = if is_gz {
            Box::new(BufReader::with_capacity(
                1 << 16,
                MultiGzDecoder::new(file),
            ))
        } else {
            Box::new(BufReader::with_capacity(1 << 16, file))
        };

        let mut by_chrom: HashMap<String, Vec<(u64, u64)>> = HashMap::new();
        for (line_idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || matches!(trimmed.split_whitespace().next(), Some("track" | "browser"))
            {
                continue;
            }
            let mut cols = trimmed.split_whitespace();
            let (Some(chrom), Some(start_s), Some(end_s)) = (cols.next(), cols.next(), cols.next())
            else {
                return Err(IoError::Malformed(format!(
                    "Blacklist BED '{}' line {}: expected at least 3 columns",
                    path.display(),
                    line_idx + 1
                )));
            };
            let start = start_s.parse::<u64>().map_err(|_| {
                IoError::Malformed(format!(
                    "Blacklist BED '{}' line {}: invalid start '{}'",
                    path.display(),
                    line_idx + 1,
                    start_s
                ))
            })?;
            let end = end_s.parse::<u64>().map_err(|_| {
                IoError::Malformed(format!(
                    "Blacklist BED '{}' line {}: invalid end '{}'",
                    path.display(),
                    line_idx + 1,
                    end_s
                ))
            })?;
            if end < start {
                return Err(IoError::Malformed(format!(
                    "Blacklist BED '{}' line {}: end ({end}) < start ({start})",
                    path.display(),
                    line_idx + 1
                )));
            }
            if end > start {
                by_chrom
                    .entry(chrom.to_string())
                    .or_default()
                    .push((start, end));
            }
        }

        for ivs in by_chrom.values_mut() {
            merge_intervals_in_place(ivs);
        }

        Ok(Self {
            intervals: by_chrom,
        })
    }

    /// Total number of merged intervals across all chromosomes.
    pub fn total_intervals(&self) -> usize {
        self.intervals.values().map(Vec::len).sum()
    }

    /// Number of chromosomes present in this blacklist.
    pub fn num_chroms(&self) -> usize {
        self.intervals.len()
    }

    /// Build a boolean bin mask of length `n_bins` for `chrom` at `resolution` bp,
    /// where `mask[b] == true` iff bin `b` (`[b * res, min((b + 1) * res, chrom_len_bp))`)
    /// overlaps any blacklisted interval on `chrom`.
    pub fn mask_for_chrom(
        &self,
        chrom: &str,
        n_bins: usize,
        resolution: u64,
        chrom_len_bp: u64,
    ) -> Vec<bool> {
        let mut mask = vec![false; n_bins];
        if n_bins == 0 || resolution == 0 {
            return mask;
        }
        let Some(ivs) = self.intervals.get(chrom) else {
            return mask;
        };

        let upper_bp = if chrom_len_bp > 0 {
            chrom_len_bp
        } else {
            (n_bins as u64).saturating_mul(resolution)
        };

        for &(start, end) in ivs {
            if start >= upper_bp || end <= start {
                continue;
            }
            let e_clamped = end.min(upper_bp);
            if e_clamped <= start {
                continue;
            }
            let b_start = (start / resolution) as usize;
            let b_end_incl = (((e_clamped - 1) / resolution) as usize).min(n_bins - 1);
            if b_start <= b_end_incl {
                for slot in &mut mask[b_start..=b_end_incl] {
                    *slot = true;
                }
            }
        }
        mask
    }
}

fn merge_intervals_in_place(ivs: &mut Vec<(u64, u64)>) {
    if ivs.len() <= 1 {
        return;
    }
    ivs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut write = 0usize;
    for read in 1..ivs.len() {
        let (s, e) = ivs[read];
        if s <= ivs[write].1 {
            if e > ivs[write].1 {
                ivs[write].1 = e;
            }
        } else {
            write += 1;
            ivs[write] = (s, e);
        }
    }
    ivs.truncate(write + 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn half_open_bin_overlap_is_exact() {
        let bl = Blacklist::from_intervals(vec![
            ("chr1".into(), 0, 1000),      // exactly bin 0
            ("chr1".into(), 2999, 3001),   // straddles bins 2 and 3
            ("chr1".into(), 5000, 5000),   // empty -> ignored
            ("chr1".into(), 9500, 12000),  // overlaps last bin (bin 9) only
        ]);
        let mask = bl.mask_for_chrom("chr1", 10, 1000, 10_000);
        assert_eq!(
            mask,
            vec![true, false, true, true, false, false, false, false, false, true]
        );
        // Unlisted chromosome gets all false
        assert_eq!(bl.mask_for_chrom("chr2", 4, 1000, 4000), vec![false; 4]);
    }

    #[test]
    fn parses_plain_and_gzipped_bed_files() {
        let dir = tempfile::tempdir().unwrap();
        let plain_path = dir.path().join("bl.bed");
        std::fs::write(
            &plain_path,
            "# comment\ntrack name=bl\nbrowser position chr1:1-1000\n\nchr1\t1000\t2500\tcentromere\nchr1\t2000\t4000\nchr2\t500\t600\n",
        )
        .unwrap();

        let gz_path = dir.path().join("bl.bed.gz");
        {
            let f = File::create(&gz_path).unwrap();
            let mut gz = GzEncoder::new(f, Compression::default());
            gz.write_all(std::fs::read(&plain_path).unwrap().as_slice())
                .unwrap();
            gz.finish().unwrap();
        }

        let bl_plain = Blacklist::from_bed(&plain_path).unwrap();
        let bl_gz = Blacklist::from_bed(&gz_path).unwrap();
        assert_eq!(bl_plain, bl_gz);
        assert_eq!(bl_plain.total_intervals(), 2); // chr1 merged to [1000, 4000) + chr2 [500, 600)
        assert_eq!(
            bl_plain.mask_for_chrom("chr1", 6, 1000, 6000),
            vec![false, true, true, true, false, false]
        );
    }
}
