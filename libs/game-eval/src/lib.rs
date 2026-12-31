//! Shared evaluation statistics, paired CRN confidence intervals, and atomic file/JSON I/O helpers.

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};

/// Hard upper bound on solver/simulation worker threads (ignores `RAYON_NUM_THREADS`).
pub const MAX_SOLVER_THREADS: usize = 21;

/// Exact two-sided 95% normal quantile (`Phi^{-1}(0.975)`).
pub const Z_95: f64 = 1.959_963_984_540_054;

/// Clamps a requested thread count to `1..=MAX_SOLVER_THREADS`.
#[inline]
pub fn clamp_solver_threads(requested_threads: usize) -> usize {
    requested_threads.clamp(1, MAX_SOLVER_THREADS)
}

/// Builds a dedicated Rayon thread pool clamped strictly to `1..=MAX_SOLVER_THREADS`.
///
/// Explicitly sets `num_threads`, so `RAYON_NUM_THREADS` is ignored and the global
/// Rayon pool is never touched.
pub fn build_capped_pool(requested_threads: usize) -> Result<ThreadPool, ThreadPoolBuildError> {
    let threads = clamp_solver_threads(requested_threads);
    ThreadPoolBuilder::new().num_threads(threads).build()
}

/// Online mean/variance accumulator (Welford's algorithm) supporting parallel merge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OnlineStats {
    pub count: u64,
    pub mean: f64,
    pub m2: f64,
}

impl OnlineStats {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Combines two independent `OnlineStats` accumulators (Chan's parallel algorithm).
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let total = self.count + other.count;
        let delta = other.mean - self.mean;
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let n = total as f64;
        self.mean = (n_a * self.mean + n_b * other.mean) / n;
        self.m2 += other.m2 + delta * delta * (n_a * n_b / n);
        self.count = total;
    }

    #[inline]
    pub fn variance(&self) -> f64 {
        if self.count > 1 {
            (self.m2 / ((self.count - 1) as f64)).max(0.0)
        } else {
            0.0
        }
    }

    #[inline]
    pub fn std_error(&self) -> f64 {
        if self.count > 1 {
            (self.variance() / (self.count as f64)).sqrt()
        } else {
            0.0
        }
    }

    /// Half-width of the symmetric 95% normal confidence interval (`Z_95 * SE`).
    #[inline]
    pub fn ci95_half_width(&self) -> f64 {
        Z_95 * self.std_error()
    }
}

/// Summary of a binary win/loss rate with both normal standard error and Wilson 95% CI.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WinRateSummary {
    pub wins: u64,
    pub games: u64,
    pub win_rate: f64,
    pub std_error: f64,
    pub wilson_ci95_low: f64,
    pub wilson_ci95_high: f64,
}

impl WinRateSummary {
    /// Constructs a `WinRateSummary` from `(wins, games)`.
    pub fn from_counts(wins: u64, games: u64) -> Self {
        assert!(wins <= games, "wins ({wins}) cannot exceed games ({games})");
        if games == 0 {
            return Self {
                wins: 0,
                games: 0,
                win_rate: 0.0,
                std_error: 0.0,
                wilson_ci95_low: 0.0,
                wilson_ci95_high: 1.0,
            };
        }
        let n = games as f64;
        let p = (wins as f64) / n;
        let se = (p * (1.0 - p) / n).sqrt();
        let z2 = Z_95 * Z_95;
        let denom = 1.0 + z2 / n;
        let center = (p + z2 / (2.0 * n)) / denom;
        let margin = (Z_95 * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
        let low = if wins == 0 {
            0.0
        } else {
            (center - margin).max(0.0)
        };
        let high = if wins == games {
            1.0
        } else {
            (center + margin).min(1.0)
        };
        Self {
            wins,
            games,
            win_rate: p,
            std_error: se,
            wilson_ci95_low: low,
            wilson_ci95_high: high,
        }
    }
}

/// Summary of a paired Common Random Numbers (CRN) comparison (`candidate - baseline`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedCrnSummary {
    pub samples: u64,
    pub mean_diff: f64,
    pub std_error: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

impl PairedCrnSummary {
    #[inline]
    pub fn from_stats(stats: &OnlineStats) -> Self {
        let se = stats.std_error();
        let hw = Z_95 * se;
        Self {
            samples: stats.count,
            mean_diff: stats.mean,
            std_error: se,
            ci95_low: stats.mean - hw,
            ci95_high: stats.mean + hw,
        }
    }
}

/// Ensures the parent directory of `path` exists.
pub fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }
    }
    Ok(())
}

/// Atomically writes a file by running `write_fn` into `<path>.tmp`, syncing it to disk,
/// and renaming it onto `path`. Cleans up `<path>.tmp` on failure.
pub fn write_file_atomic_with<F>(path: &Path, write_fn: F) -> Result<()>
where
    F: FnOnce(&Path) -> Result<()>,
{
    ensure_parent_dir(path)?;
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);

    if let Err(err) = write_fn(&tmp_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("failed to write {}", path.display()));
    }

    let sync_res = fs::OpenOptions::new()
        .write(true)
        .open(&tmp_path)
        .and_then(|f| f.sync_all());
    if let Err(err) = sync_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("failed to sync temporary file {}", tmp_path.display()));
    }

    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to atomically rename {} to {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Atomically writes pretty-printed JSON to `path` via `<path>.tmp` + `sync_all` + `rename`.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = PathBuf::from(tmp_os);

    let file = File::create(&tmp_path)
        .with_context(|| format!("failed to create temporary JSON {}", tmp_path.display()))?;
    let mut writer = BufWriter::new(file);

    let write_res = (|| -> Result<()> {
        serde_json::to_writer_pretty(&mut writer, value)?;
        writeln!(writer)?;
        writer.flush()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        drop(writer);
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("failed to write JSON to {}", path.display()));
    }

    let file = match writer.into_inner() {
        Ok(f) => f,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e.into_error()).context("failed to unwrap JSON writer");
        }
    };

    if let Err(err) = file.sync_all() {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err).context("failed to sync temporary JSON file");
    }
    drop(file);

    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to atomically rename {} to {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Reads current process resident memory (`VmRSS`, `VmHWM`) in MiB from `/proc/self/status` on Linux.
pub fn read_process_rss_mb() -> (Option<f64>, Option<f64>) {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss_mb = None;
    let mut hwm_mb = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<f64>() {
                    rss_mb = Some(kb / 1024.0);
                }
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<f64>() {
                    hwm_mb = Some(kb / 1024.0);
                }
            }
        }
    }
    (rss_mb, hwm_mb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_stats_merge_matches_single_pass() {
        let xs = [1.0, 2.5, -0.5, 4.0, 3.25, -2.0, 0.75, 5.5];
        let mut all = OnlineStats::new();
        for &x in &xs {
            all.push(x);
        }

        let mut left = OnlineStats::new();
        for &x in &xs[..3] {
            left.push(x);
        }
        let mut right = OnlineStats::new();
        for &x in &xs[3..] {
            right.push(x);
        }
        left.merge(&right);

        assert_eq!(left.count, all.count);
        assert!((left.mean - all.mean).abs() < 1e-12);
        assert!((left.variance() - all.variance()).abs() < 1e-12);
        assert!((left.std_error() - all.std_error()).abs() < 1e-12);
    }

    #[test]
    fn win_rate_summary_wilson_ci_bounds() {
        let s = WinRateSummary::from_counts(53_059, 100_000);
        assert!((s.win_rate - 0.53059).abs() < 1e-12);
        assert!(s.wilson_ci95_low < s.win_rate);
        assert!(s.wilson_ci95_high > s.win_rate);
        assert!((s.wilson_ci95_high - s.wilson_ci95_low) < 0.01);

        let zero = WinRateSummary::from_counts(0, 100);
        assert_eq!(zero.wilson_ci95_low, 0.0);
        assert!(zero.wilson_ci95_high > 0.0 && zero.wilson_ci95_high < 0.05);

        let all = WinRateSummary::from_counts(100, 100);
        assert_eq!(all.wilson_ci95_high, 1.0);
        assert!(all.wilson_ci95_low > 0.95 && all.wilson_ci95_low < 1.0);
    }
}
