//! Lock-free fixed-capacity atomic float arena for CFR regrets and strategy sums.

use std::fmt;
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Visit count threshold (`2^24`) at which `f32` integer precision saturates.
pub const VISITS_24BIT_THRESHOLD: u32 = 1 << 24;

/// Precision type stored in the arena (`f32` by default, `f64` with `f64-store`).
#[cfg(not(feature = "f64-store"))]
pub type StoreFloat = f32;

/// Precision type stored in the arena (`f32` by default, `f64` with `f64-store`).
#[cfg(feature = "f64-store")]
pub type StoreFloat = f64;

/// Width in bytes of each stored float (`4` for `f32`, `8` for `f64`).
#[cfg(not(feature = "f64-store"))]
pub const FLOAT_WIDTH_BYTES: u8 = 4;

/// Width in bytes of each stored float (`4` for `f32`, `8` for `f64`).
#[cfg(feature = "f64-store")]
pub const FLOAT_WIDTH_BYTES: u8 = 8;

/// Error returned when an arena runs out of row headers or float slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaCapacityError {
    RowsExhausted {
        allocated_rows: usize,
        max_rows: usize,
    },
    FloatsExhausted {
        floats_used: usize,
        floats_needed: usize,
        floats_capacity: usize,
    },
}

impl fmt::Display for ArenaCapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RowsExhausted {
                allocated_rows,
                max_rows,
            } => write!(
                f,
                "arena row capacity exhausted (allocated_rows={allocated_rows}, max_rows={max_rows})"
            ),
            Self::FloatsExhausted {
                floats_used,
                floats_needed,
                floats_capacity,
            } => write!(
                f,
                "arena float capacity exhausted (floats_used={floats_used}, floats_needed={floats_needed}, floats_capacity={floats_capacity})"
            ),
        }
    }
}

impl std::error::Error for ArenaCapacityError {}

/// Lock-free Hogwild atomic float cell using bit-casts into integer atomics.
#[cfg(not(feature = "f64-store"))]
#[repr(transparent)]
pub(crate) struct AtomicFloat(AtomicU32);

/// Lock-free Hogwild atomic float cell using bit-casts into integer atomics.
#[cfg(feature = "f64-store")]
#[repr(transparent)]
pub(crate) struct AtomicFloat(AtomicU64);

#[cfg(not(feature = "f64-store"))]
impl AtomicFloat {
    #[inline]
    pub(crate) const fn zero() -> Self {
        Self(AtomicU32::new(0))
    }

    #[inline]
    pub(crate) fn load_relaxed(&self) -> f64 {
        f32::from_bits(self.0.load(Ordering::Relaxed)) as f64
    }

    #[inline]
    pub(crate) fn store_relaxed(&self, val: f64) {
        self.0.store((val as f32).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn add_relaxed(&self, delta: f64) {
        let cur = self.load_relaxed();
        self.store_relaxed(cur + delta);
    }

    #[inline]
    pub(crate) fn scale_relaxed(&self, factor: f64) {
        let cur = self.load_relaxed();
        self.store_relaxed(cur * factor);
    }

    #[inline]
    pub(crate) fn write_le_bytes<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let bits = self.0.load(Ordering::Relaxed);
        w.write_all(&bits.to_le_bytes())
    }

    #[inline]
    pub(crate) fn read_le_bytes<R: Read>(&self, r: &mut R) -> io::Result<()> {
        let mut buf = [0u8; 4];
        r.read_exact(&mut buf)?;
        self.0.store(u32::from_le_bytes(buf), Ordering::Relaxed);
        Ok(())
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn load_raw_bits(&self) -> u64 {
        self.0.load(Ordering::Relaxed) as u64
    }
}

#[cfg(feature = "f64-store")]
impl AtomicFloat {
    #[inline]
    pub(crate) const fn zero() -> Self {
        Self(AtomicU64::new(0))
    }

    #[inline]
    pub(crate) fn load_relaxed(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    #[inline]
    pub(crate) fn store_relaxed(&self, val: f64) {
        self.0.store(val.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn add_relaxed(&self, delta: f64) {
        let cur = self.load_relaxed();
        self.store_relaxed(cur + delta);
    }

    #[inline]
    pub(crate) fn scale_relaxed(&self, factor: f64) {
        let cur = self.load_relaxed();
        self.store_relaxed(cur * factor);
    }

    #[inline]
    pub(crate) fn write_le_bytes<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let bits = self.0.load(Ordering::Relaxed);
        w.write_all(&bits.to_le_bytes())
    }

    #[inline]
    pub(crate) fn read_le_bytes<R: Read>(&self, r: &mut R) -> io::Result<()> {
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        self.0.store(u64::from_le_bytes(buf), Ordering::Relaxed);
        Ok(())
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn load_raw_bits(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

pub(crate) const OFFSET_MASK: u64 = (1u64 << 48) - 1;

/// High bit of `RowHeader::epoch_stamp` held by the CAS winner while scaling a row's floats.
pub(crate) const SCALING_BIT: u32 = 1u32 << 31;

#[inline]
pub(crate) fn pack_offset_and_actions(offset: u64, num_actions: u16) -> u64 {
    debug_assert!(offset <= OFFSET_MASK, "float offset exceeds 48-bit limit");
    ((num_actions as u64) << 48) | (offset & OFFSET_MASK)
}

#[inline]
pub(crate) fn unpack_offset_and_actions(packed: u64) -> (usize, usize) {
    let offset = (packed & OFFSET_MASK) as usize;
    let num_actions = (packed >> 48) as usize;
    (offset, num_actions)
}

/// Per-row metadata stored in a parallel fixed-capacity array.
///
/// Packs the 48-bit float offset and 16-bit `num_actions` into one `AtomicU64`
/// so the header is 16 bytes with zero padding.
#[repr(C)]
pub struct RowHeader {
    pub(crate) offset_and_actions: AtomicU64,
    pub(crate) epoch_stamp: AtomicU32,
    pub(crate) visits: AtomicU32,
}

impl RowHeader {
    #[inline]
    const fn empty() -> Self {
        Self {
            offset_and_actions: AtomicU64::new(0),
            epoch_stamp: AtomicU32::new(0),
            visits: AtomicU32::new(0),
        }
    }

    #[inline]
    pub(crate) fn offset_and_actions(&self) -> (usize, usize) {
        unpack_offset_and_actions(self.offset_and_actions.load(Ordering::Relaxed))
    }

    #[inline]
    pub(crate) fn wait_epoch_stable(&self) -> u32 {
        loop {
            let raw = self.epoch_stamp.load(Ordering::Acquire);
            if (raw & SCALING_BIT) == 0 {
                return raw;
            }
            std::hint::spin_loop();
        }
    }
}

/// Diagnostic summary of store capacity and visit counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StoreStats {
    pub allocated_rows: usize,
    pub max_rows: usize,
    pub floats_used: usize,
    pub floats_capacity: usize,
    pub max_visits: u32,
    pub rows_over_24bit: usize,
}

/// Immutable snapshot of a single arena row for debugging or testing.
#[derive(Debug, Clone, PartialEq)]
pub struct RowSnapshot {
    pub epoch_stamp: u32,
    pub visits: u32,
    pub num_actions: usize,
    pub regrets: Vec<f64>,
    pub strategy_sum: Vec<f64>,
}

/// Common lock-free infoset storage interface shared by `DenseTable` and `HashTable`.
pub trait InfoSetStore: Sync {
    /// Writes the current regret-matching strategy for `key` into `out_probs[..num_actions]`.
    ///
    /// Lazily applies Linear-CFR epoch scaling if the row is allocated and behind `epoch`.
    /// If `key` has not yet been allocated, writes uniform `1 / num_actions` without allocating.
    fn current_strategy(&self, key: u64, num_actions: usize, epoch: u32, out_probs: &mut [f64]);

    /// Lazily scales if needed, adds `deltas[..num_actions]` to regrets, and increments visits.
    fn add_regrets(&self, key: u64, num_actions: usize, epoch: u32, deltas: &[f64]);

    /// Lazily scales if needed and adds `weight * probs[..num_actions]` to `strategy_sum`.
    fn add_strategy_sum(&self, key: u64, num_actions: usize, epoch: u32, weight: f64, probs: &[f64]);

    /// Normalizes `strategy_sum` into `out_probs[..num_actions]` and returns `true` if positive.
    ///
    /// Returns `false` if `key` was never allocated or its `strategy_sum` totals `<= 0.0`.
    /// Never allocates.
    fn average_strategy(&self, key: u64, num_actions: usize, out_probs: &mut [f64]) -> bool;

    /// Returns `true` if `key` currently has an allocated row in the store.
    fn contains(&self, key: u64) -> bool;

    /// Returns capacity and visit statistics across all allocated rows.
    fn stats(&self) -> StoreStats;
}

/// Pre-allocated fixed-capacity lock-free arena backing both `DenseTable` and `HashTable`.
pub struct Arena {
    pub(crate) headers: Box<[RowHeader]>,
    pub(crate) data: Box<[AtomicFloat]>,
    pub(crate) next_row: AtomicU32,
    pub(crate) next_float: AtomicU64,
}

impl Arena {
    /// Creates a pre-allocated arena holding up to `max_rows` rows and `capacity_floats` floats.
    ///
    /// Each row with `A` actions consumes `2 * A` floats (`A` regrets followed by `A` strategy sums).
    pub fn new(max_rows: usize, capacity_floats: usize) -> Self {
        assert!(
            max_rows < u32::MAX as usize,
            "max_rows ({max_rows}) must be < u32::MAX"
        );
        assert!(
            (capacity_floats as u64) <= OFFSET_MASK,
            "capacity_floats ({capacity_floats}) exceeds 48-bit offset limit"
        );

        let mut headers = Vec::with_capacity(max_rows);
        headers.resize_with(max_rows, RowHeader::empty);

        let mut data = Vec::with_capacity(capacity_floats);
        data.resize_with(capacity_floats, AtomicFloat::zero);

        Self {
            headers: headers.into_boxed_slice(),
            data: data.into_boxed_slice(),
            next_row: AtomicU32::new(0),
            next_float: AtomicU64::new(0),
        }
    }

    /// Attempts to allocate a new zero-initialized row for `num_actions` at `current_epoch`.
    pub fn try_alloc_row(
        &self,
        num_actions: usize,
        current_epoch: u32,
    ) -> Result<u32, ArenaCapacityError> {
        assert!(num_actions > 0, "num_actions must be >= 1");
        assert!(
            num_actions <= u16::MAX as usize,
            "num_actions ({num_actions}) exceeds u16::MAX"
        );
        assert!(
            (1..SCALING_BIT).contains(&current_epoch),
            "epoch ({current_epoch}) must be in 1..{SCALING_BIT}"
        );

        let max_rows = self.headers.len() as u32;
        let cur_rows = self.next_row.load(Ordering::Relaxed);
        if cur_rows >= max_rows {
            return Err(ArenaCapacityError::RowsExhausted {
                allocated_rows: cur_rows as usize,
                max_rows: self.headers.len(),
            });
        }

        let floats_needed = (num_actions as u64) * 2;
        let floats_cap = self.data.len() as u64;
        let offset = self
            .next_float
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(floats_needed)
                    .filter(|&end| end <= floats_cap)
            })
            .map_err(|cur| ArenaCapacityError::FloatsExhausted {
                floats_used: cur as usize,
                floats_needed: floats_needed as usize,
                floats_capacity: self.data.len(),
            })?;

        let row_id = match self
            .next_row
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                if cur < max_rows {
                    Some(cur + 1)
                } else {
                    None
                }
            }) {
            Ok(id) => id,
            Err(cur) => {
                // Best-effort rollback if no concurrent allocator bumped `next_float` above us.
                let _ = self.next_float.compare_exchange(
                    offset + floats_needed,
                    offset,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
                return Err(ArenaCapacityError::RowsExhausted {
                    allocated_rows: cur as usize,
                    max_rows: self.headers.len(),
                });
            }
        };

        let header = &self.headers[row_id as usize];
        header.offset_and_actions.store(
            pack_offset_and_actions(offset, num_actions as u16),
            Ordering::Relaxed,
        );
        header.visits.store(0, Ordering::Relaxed);
        header.epoch_stamp.store(current_epoch, Ordering::Relaxed);

        Ok(row_id)
    }

    /// Allocates a new zero-initialized row, panicking with an informative message on exhaustion.
    pub fn alloc_row(&self, num_actions: usize, current_epoch: u32) -> u32 {
        self.try_alloc_row(num_actions, current_epoch)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// Lazily applies Linear-CFR epoch scaling from `e0` to `current_epoch`.
    ///
    /// The single thread winning the `epoch_stamp` CAS acquires `SCALING_BIT`,
    /// scales all `2 * num_actions` floats by `(e0 as f64) / (current_epoch as f64)`,
    /// and clears `SCALING_BIT` with `Ordering::Release`. Other threads observing
    /// `SCALING_BIT` spin until scaling completes so no concurrent writer or reader
    /// races with multiplicative scaling.
    #[inline]
    pub fn maybe_scale_epoch(&self, row_id: u32, current_epoch: u32) {
        assert!(
            (1..SCALING_BIT).contains(&current_epoch),
            "epoch ({current_epoch}) must be in 1..{SCALING_BIT}"
        );
        let header = &self.headers[row_id as usize];
        loop {
            let raw = header.epoch_stamp.load(Ordering::Acquire);
            if (raw & SCALING_BIT) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if raw >= current_epoch {
                return;
            }
            if header
                .epoch_stamp
                .compare_exchange(
                    raw,
                    current_epoch | SCALING_BIT,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                if raw > 0 {
                    let factor = (raw as f64) / (current_epoch as f64);
                    let (offset, n) = header.offset_and_actions();
                    let slice = &self.data[offset..offset + 2 * n];
                    for cell in slice {
                        cell.scale_relaxed(factor);
                    }
                }
                header.epoch_stamp.store(current_epoch, Ordering::Release);
                return;
            }
        }
    }

    /// Computes regret-matching strategy for `row_id` into `out_probs[..num_actions]`.
    #[inline]
    pub fn current_strategy(&self, row_id: u32, current_epoch: u32, out_probs: &mut [f64]) {
        self.maybe_scale_epoch(row_id, current_epoch);
        let (offset, n) = self.headers[row_id as usize].offset_and_actions();
        assert!(
            out_probs.len() >= n,
            "out_probs length ({}) < row num_actions ({n})",
            out_probs.len()
        );
        if n == 0 {
            return;
        }

        let regrets = &self.data[offset..offset + n];
        let mut pos_sum = 0.0f64;
        for a in 0..n {
            let r = regrets[a].load_relaxed();
            let pos = if r > 0.0 { r } else { 0.0 };
            out_probs[a] = pos;
            pos_sum += pos;
        }

        if pos_sum > 0.0 && pos_sum.is_finite() {
            let inv = 1.0 / pos_sum;
            if inv.is_finite() {
                for p in &mut out_probs[..n] {
                    *p *= inv;
                }
            } else {
                for p in &mut out_probs[..n] {
                    *p /= pos_sum;
                }
            }
        } else {
            fill_uniform(&mut out_probs[..n]);
        }
    }

    /// Adds `deltas[..num_actions]` to the row's regrets and increments `visits`.
    #[inline]
    pub fn add_regrets(&self, row_id: u32, current_epoch: u32, deltas: &[f64]) {
        self.maybe_scale_epoch(row_id, current_epoch);
        let header = &self.headers[row_id as usize];
        let (offset, n) = header.offset_and_actions();
        assert!(
            deltas.len() >= n,
            "deltas length ({}) < row num_actions ({n})",
            deltas.len()
        );

        let regrets = &self.data[offset..offset + n];
        for a in 0..n {
            regrets[a].add_relaxed(deltas[a]);
        }
        header.visits.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds `weight * probs[..num_actions]` to the row's `strategy_sum`.
    #[inline]
    pub fn add_strategy_sum(
        &self,
        row_id: u32,
        current_epoch: u32,
        weight: f64,
        probs: &[f64],
    ) {
        self.maybe_scale_epoch(row_id, current_epoch);
        let (offset, n) = self.headers[row_id as usize].offset_and_actions();
        assert!(
            probs.len() >= n,
            "probs length ({}) < row num_actions ({n})",
            probs.len()
        );

        let strat = &self.data[offset + n..offset + 2 * n];
        for a in 0..n {
            strat[a].add_relaxed(weight * probs[a]);
        }
    }

    /// Normalizes `strategy_sum` for `row_id` into `out_probs[..num_actions]`.
    ///
    /// Returns `true` if the positive strategy sum was strictly greater than zero;
    /// otherwise returns `false`.
    #[inline]
    pub fn average_strategy(&self, row_id: u32, out_probs: &mut [f64]) -> bool {
        let header = &self.headers[row_id as usize];
        header.wait_epoch_stable();
        let (offset, n) = header.offset_and_actions();
        assert!(
            out_probs.len() >= n,
            "out_probs length ({}) < row num_actions ({n})",
            out_probs.len()
        );
        if n == 0 {
            return false;
        }

        let strat = &self.data[offset + n..offset + 2 * n];
        let mut sum = 0.0f64;
        for a in 0..n {
            let s = strat[a].load_relaxed();
            let pos = if s > 0.0 { s } else { 0.0 };
            out_probs[a] = pos;
            sum += pos;
        }

        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            if inv.is_finite() {
                for p in &mut out_probs[..n] {
                    *p *= inv;
                }
            } else {
                for p in &mut out_probs[..n] {
                    *p /= sum;
                }
            }
            true
        } else {
            false
        }
    }

    /// Returns the number of actions configured for `row_id`.
    #[inline]
    pub fn row_num_actions(&self, row_id: u32) -> usize {
        self.headers[row_id as usize].offset_and_actions().1
    }

    /// Returns the current epoch stamp of `row_id`, waiting if a scale transition is in progress.
    #[inline]
    pub fn row_epoch(&self, row_id: u32) -> u32 {
        self.headers[row_id as usize].wait_epoch_stable()
    }

    /// Returns the visit counter of `row_id`.
    #[inline]
    pub fn row_visits(&self, row_id: u32) -> u32 {
        self.headers[row_id as usize].visits.load(Ordering::Relaxed)
    }

    /// Copies the regrets of `row_id` into `out[..num_actions]`.
    pub fn row_regrets(&self, row_id: u32, out: &mut [f64]) {
        let header = &self.headers[row_id as usize];
        header.wait_epoch_stable();
        let (offset, n) = header.offset_and_actions();
        assert!(out.len() >= n);
        for (dst, src) in out[..n].iter_mut().zip(&self.data[offset..offset + n]) {
            *dst = src.load_relaxed();
        }
    }

    /// Copies the strategy sums of `row_id` into `out[..num_actions]`.
    pub fn row_strategy_sum(&self, row_id: u32, out: &mut [f64]) {
        let header = &self.headers[row_id as usize];
        header.wait_epoch_stable();
        let (offset, n) = header.offset_and_actions();
        assert!(out.len() >= n);
        for (dst, src) in out[..n]
            .iter_mut()
            .zip(&self.data[offset + n..offset + 2 * n])
        {
            *dst = src.load_relaxed();
        }
    }

    /// Returns a full snapshot of `row_id` for inspection or testing.
    ///
    /// Waits for any active epoch scaling on `row_id` to complete and retries if an
    /// epoch transition begins mid-read, so callers never observe half-scaled rows.
    pub fn row_snapshot(&self, row_id: u32) -> RowSnapshot {
        let header = &self.headers[row_id as usize];
        let (offset, n) = header.offset_and_actions();
        let mut regrets = vec![0.0; n];
        let mut strategy_sum = vec![0.0; n];
        loop {
            let epoch_before = header.wait_epoch_stable();
            for (dst, src) in regrets.iter_mut().zip(&self.data[offset..offset + n]) {
                *dst = src.load_relaxed();
            }
            for (dst, src) in strategy_sum
                .iter_mut()
                .zip(&self.data[offset + n..offset + 2 * n])
            {
                *dst = src.load_relaxed();
            }
            let visits = header.visits.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let epoch_after = header.epoch_stamp.load(Ordering::Acquire);
            if epoch_before == epoch_after {
                return RowSnapshot {
                    epoch_stamp: epoch_after,
                    visits,
                    num_actions: n,
                    regrets,
                    strategy_sum,
                };
            }
            std::hint::spin_loop();
        }
    }

    #[inline]
    pub fn allocated_rows(&self) -> usize {
        self.next_row.load(Ordering::Relaxed) as usize
    }

    #[inline]
    pub fn max_rows(&self) -> usize {
        self.headers.len()
    }

    #[inline]
    pub fn floats_used(&self) -> usize {
        self.next_float.load(Ordering::Relaxed) as usize
    }

    #[inline]
    pub fn floats_capacity(&self) -> usize {
        self.data.len()
    }

    /// Scans allocated headers to compute capacity and visit-count diagnostics.
    pub fn stats(&self) -> StoreStats {
        let allocated_rows = self.allocated_rows().min(self.headers.len());
        let mut max_visits = 0u32;
        let mut rows_over_24bit = 0usize;

        for header in &self.headers[..allocated_rows] {
            let v = header.visits.load(Ordering::Relaxed);
            if v > max_visits {
                max_visits = v;
            }
            if v >= VISITS_24BIT_THRESHOLD {
                rows_over_24bit += 1;
            }
        }

        StoreStats {
            allocated_rows,
            max_rows: self.headers.len(),
            floats_used: self.floats_used(),
            floats_capacity: self.data.len(),
            max_visits,
            rows_over_24bit,
        }
    }

    #[cfg(test)]
    pub(crate) fn row_raw_bits(&self, row_id: u32) -> (Vec<u64>, Vec<u64>) {
        let (offset, n) = self.headers[row_id as usize].offset_and_actions();
        let regrets = (0..n)
            .map(|a| self.data[offset + a].load_raw_bits())
            .collect();
        let strat = (0..n)
            .map(|a| self.data[offset + n + a].load_raw_bits())
            .collect();
        (regrets, strat)
    }
}

#[inline]
pub(crate) fn fill_uniform(out: &mut [f64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let u = 1.0 / (n as f64);
    for p in out {
        *p = u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_header_is_compact_16_bytes() {
        assert_eq!(std::mem::size_of::<RowHeader>(), 16);
    }

    #[test]
    fn arena_allocation_and_capacity_limits() {
        let arena = Arena::new(2, 10);
        let r0 = arena.try_alloc_row(3, 1).expect("row 0");
        assert_eq!(r0, 0);
        assert_eq!(arena.allocated_rows(), 1);
        assert_eq!(arena.floats_used(), 6);

        // Requesting 3 actions needs 6 floats, only 4 remain -> FloatsExhausted without leaking a row.
        assert_eq!(
            arena.try_alloc_row(3, 1),
            Err(ArenaCapacityError::FloatsExhausted {
                floats_used: 6,
                floats_needed: 6,
                floats_capacity: 10,
            })
        );
        assert_eq!(arena.allocated_rows(), 1);
        assert_eq!(arena.floats_used(), 6);

        // RowsExhausted must not bump `next_float` or flip later calls to FloatsExhausted.
        let arena_rows = Arena::new(1, 10);
        assert_eq!(arena_rows.try_alloc_row(3, 1), Ok(0)); // uses 6 floats
        for _ in 0..5 {
            assert_eq!(
                arena_rows.try_alloc_row(3, 1),
                Err(ArenaCapacityError::RowsExhausted {
                    allocated_rows: 1,
                    max_rows: 1,
                })
            );
            assert_eq!(arena_rows.floats_used(), 6);
        }

        let arena_floats = Arena::new(10, 8);
        assert_eq!(arena_floats.try_alloc_row(3, 1), Ok(0)); // uses 6
        assert_eq!(
            arena_floats.try_alloc_row(2, 1), // needs 4, only 2 left
            Err(ArenaCapacityError::FloatsExhausted {
                floats_used: 6,
                floats_needed: 4,
                floats_capacity: 8,
            })
        );
        assert_eq!(arena_floats.allocated_rows(), 1);
        assert_eq!(arena_floats.try_alloc_row(1, 1), Ok(1)); // fits in remaining 2 floats
        assert_eq!(arena_floats.floats_used(), 8);
    }

    #[test]
    fn regret_matching_positive_and_all_negative() {
        let arena = Arena::new(4, 32);
        let row = arena.alloc_row(3, 1);

        // Zero regrets -> uniform.
        let mut probs = [0.0; 3];
        arena.current_strategy(row, 1, &mut probs);
        for &p in &probs {
            assert!((p - 1.0 / 3.0).abs() < 1e-12);
        }

        // Mixed positive and negative regrets -> positive only normalized.
        arena.add_regrets(row, 1, &[-2.0, 1.0, 3.0]);
        arena.current_strategy(row, 1, &mut probs);
        assert!((probs[0] - 0.0).abs() < 1e-6);
        assert!((probs[1] - 0.25).abs() < 1e-6);
        assert!((probs[2] - 0.75).abs() < 1e-6);
        assert_eq!(arena.row_visits(row), 1);

        // All negative regrets -> uniform.
        let row_neg = arena.alloc_row(4, 1);
        arena.add_regrets(row_neg, 1, &[-1.0, -5.0, -0.1, -10.0]);
        let mut probs4 = [0.0; 4];
        arena.current_strategy(row_neg, 1, &mut probs4);
        for &p in &probs4 {
            assert!((p - 0.25).abs() < 1e-12);
        }
    }

    #[test]
    fn strategy_sum_normalization() {
        let arena = Arena::new(4, 32);
        let row = arena.alloc_row(3, 1);
        let mut avg = [99.0; 3];
        assert!(!arena.average_strategy(row, &mut avg));

        arena.add_strategy_sum(row, 1, 2.0, &[0.5, 0.25, 0.25]);
        arena.add_strategy_sum(row, 1, 2.0, &[0.0, 0.75, 0.25]);
        // Sums: [1.0, 2.0, 1.0] -> normalized [0.25, 0.5, 0.25]
        assert!(arena.average_strategy(row, &mut avg));
        assert!((avg[0] - 0.25).abs() < 1e-6);
        assert!((avg[1] - 0.50).abs() < 1e-6);
        assert!((avg[2] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn lazy_epoch_scaling_telescopes_and_halves() {
        let arena = Arena::new(4, 32);
        let r_step = arena.alloc_row(2, 1);
        let r_direct = arena.alloc_row(2, 1);

        arena.add_regrets(r_step, 1, &[10.0, -5.0]);
        arena.add_strategy_sum(r_step, 1, 1.0, &[3.0, 7.0]);

        arena.add_regrets(r_direct, 1, &[10.0, -5.0]);
        arena.add_strategy_sum(r_direct, 1, 1.0, &[3.0, 7.0]);

        // Step 1 -> 2 -> 5
        arena.maybe_scale_epoch(r_step, 2);
        arena.maybe_scale_epoch(r_step, 5);
        // Direct 1 -> 5
        arena.maybe_scale_epoch(r_direct, 5);

        let snap_step = arena.row_snapshot(r_step);
        let snap_direct = arena.row_snapshot(r_direct);
        assert_eq!(snap_step.epoch_stamp, 5);
        assert_eq!(snap_direct.epoch_stamp, 5);

        let tol = if FLOAT_WIDTH_BYTES == 4 { 1e-5 } else { 1e-12 };
        for i in 0..2 {
            assert!(
                (snap_step.regrets[i] - snap_direct.regrets[i]).abs() < tol,
                "regret[{i}] mismatch: step={} direct={}",
                snap_step.regrets[i],
                snap_direct.regrets[i]
            );
            assert!(
                (snap_step.strategy_sum[i] - snap_direct.strategy_sum[i]).abs() < tol,
                "strat[{i}] mismatch: step={} direct={}",
                snap_step.strategy_sum[i],
                snap_direct.strategy_sum[i]
            );
        }
        assert!((snap_direct.regrets[0] - 2.0).abs() < tol);
        assert!((snap_direct.regrets[1] - (-1.0)).abs() < tol);
        assert!((snap_direct.strategy_sum[0] - 0.6).abs() < tol);
        assert!((snap_direct.strategy_sum[1] - 1.4).abs() < tol);

        // Epoch 10 -> 20 scales by exact 0.5
        let r_half = arena.alloc_row(2, 10);
        arena.add_regrets(r_half, 10, &[8.0, 4.0]);
        arena.add_strategy_sum(r_half, 10, 1.0, &[6.0, 2.0]);
        arena.maybe_scale_epoch(r_half, 20);
        let snap_half = arena.row_snapshot(r_half);
        assert_eq!(snap_half.epoch_stamp, 20);
        assert!((snap_half.regrets[0] - 4.0).abs() < 1e-12);
        assert!((snap_half.regrets[1] - 2.0).abs() < 1e-12);
        assert!((snap_half.strategy_sum[0] - 3.0).abs() < 1e-12);
        assert!((snap_half.strategy_sum[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn stats_tracks_24bit_visit_threshold() {
        let arena = Arena::new(4, 16);
        let r0 = arena.alloc_row(2, 1);
        let r1 = arena.alloc_row(2, 1);
        arena.headers[r0 as usize]
            .visits
            .store(VISITS_24BIT_THRESHOLD - 1, Ordering::Relaxed);
        arena.headers[r1 as usize]
            .visits
            .store(VISITS_24BIT_THRESHOLD, Ordering::Relaxed);

        let st = arena.stats();
        assert_eq!(st.allocated_rows, 2);
        assert_eq!(st.max_rows, 4);
        assert_eq!(st.floats_used, 8);
        assert_eq!(st.floats_capacity, 16);
        assert_eq!(st.max_visits, VISITS_24BIT_THRESHOLD);
        assert_eq!(st.rows_over_24bit, 1);
    }

    #[test]
    fn concurrent_epoch_scaling_executes_exactly_once() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        const THREADS: usize = 16;
        let arena = Arc::new(Arena::new(4, 32));
        let row = arena.alloc_row(4, 10);
        arena.add_regrets(row, 10, &[16.0, -8.0, 32.0, 4.0]);
        arena.add_strategy_sum(row, 10, 1.0, &[10.0, 20.0, 30.0, 40.0]);

        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let a = Arc::clone(&arena);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                b.wait();
                a.maybe_scale_epoch(row, 20);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let snap = arena.row_snapshot(row);
        assert_eq!(snap.epoch_stamp, 20);
        assert_eq!(snap.regrets, vec![8.0, -4.0, 16.0, 2.0]);
        assert_eq!(snap.strategy_sum, vec![5.0, 10.0, 15.0, 20.0]);
    }

    #[test]
    fn subnormal_normalization_does_not_produce_nan() {
        let arena = Arena::new(2, 16);
        let row = arena.alloc_row(3, 1);

        #[cfg(feature = "f64-store")]
        let tiny = f64::MIN_POSITIVE * 0.25; // 1.0 / tiny == +inf
        #[cfg(not(feature = "f64-store"))]
        let tiny = (f32::MIN_POSITIVE as f64) * 0.5;

        arena.add_regrets(row, 1, &[0.0, tiny, 0.0]);
        arena.add_strategy_sum(row, 1, 1.0, &[0.0, tiny, 0.0]);

        let mut probs = [0.0; 3];
        arena.current_strategy(row, 1, &mut probs);
        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
        assert_eq!(probs[0], 0.0);
        assert!((probs[1] - 1.0).abs() < 1e-12);
        assert_eq!(probs[2], 0.0);

        let mut avg = [0.0; 3];
        assert!(arena.average_strategy(row, &mut avg));
        assert!(avg.iter().all(|p| p.is_finite() && *p >= 0.0));
        assert_eq!(avg[0], 0.0);
        assert!((avg[1] - 1.0).abs() < 1e-12);
        assert_eq!(avg[2], 0.0);
    }

    #[test]
    fn concurrent_hot_row_epoch_transitions_never_drop_scaling() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        const THREADS: usize = 16;
        const ACTIONS: usize = 32;
        const ITERS_PER_EPOCH: usize = 40;
        const EPOCHS: [u32; 5] = [2, 4, 8, 16, 32];
        const INITIAL: f64 = 1_048_576.0; // 2^20: exact in both f32 and f64 across halvings
        const MAX_TOTAL_ADDS: f64 = (THREADS * ITERS_PER_EPOCH * EPOCHS.len()) as f64;
        const EXPECTED_SCALED_BASE: f64 = INITIAL / 32.0; // 32_768.0

        let arena = Arc::new(Arena::new(2, ACTIONS * 4));
        let row = arena.alloc_row(ACTIONS, 1);
        let init_vals = [INITIAL; ACTIONS];
        arena.add_regrets(row, 1, &init_vals);
        arena.add_strategy_sum(row, 1, 1.0, &init_vals);

        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let a = Arc::clone(&arena);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let ones = [1.0f64; ACTIONS];
                let mut probs = [0.0f64; ACTIONS];

                // Phase 1: synchronized epoch-boundary hammering so all threads race
                // directly against the scaling winner on every transition.
                for &epoch in &EPOCHS {
                    b.wait();
                    for iter in 0..ITERS_PER_EPOCH {
                        a.current_strategy(row, epoch, &mut probs);
                        assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                        let psum: f64 = probs.iter().sum();
                        assert!((psum - 1.0).abs() < 1e-4, "psum={psum}");

                        a.add_regrets(row, epoch, &ones);
                        a.add_strategy_sum(row, epoch, 1.0, &ones);

                        if (iter + tid) % 8 == 0 {
                            let snap = a.row_snapshot(row);
                            assert_eq!(snap.epoch_stamp & SCALING_BIT, 0);
                            assert!(snap.regrets.iter().all(|v| v.is_finite()));
                            assert!(snap.strategy_sum.iter().all(|v| v.is_finite()));
                            let r_min = snap
                                .regrets
                                .iter()
                                .copied()
                                .fold(f64::INFINITY, f64::min);
                            let r_max = snap
                                .regrets
                                .iter()
                                .copied()
                                .fold(f64::NEG_INFINITY, f64::max);
                            assert!(
                                r_max - r_min <= MAX_TOTAL_ADDS,
                                "half-scaled regret snapshot detected: min={r_min}, max={r_max}, epoch={}",
                                snap.epoch_stamp
                            );
                            let s_min = snap
                                .strategy_sum
                                .iter()
                                .copied()
                                .fold(f64::INFINITY, f64::min);
                            let s_max = snap
                                .strategy_sum
                                .iter()
                                .copied()
                                .fold(f64::NEG_INFINITY, f64::max);
                            assert!(
                                s_max - s_min <= MAX_TOTAL_ADDS,
                                "half-scaled strategy_sum snapshot detected: min={s_min}, max={s_max}, epoch={}",
                                snap.epoch_stamp
                            );
                        }
                    }
                    b.wait();
                }
            }));
        }

        for h in handles {
            h.join().expect("worker panicked in phase 1");
        }

        let snap = arena.row_snapshot(row);
        assert_eq!(snap.epoch_stamp, 32);
        assert_eq!(arena.row_epoch(row), 32);
        assert_eq!(
            snap.visits,
            1 + (THREADS * ITERS_PER_EPOCH * EPOCHS.len()) as u32
        );
        for (i, (&r, &s)) in snap
            .regrets
            .iter()
            .zip(snap.strategy_sum.iter())
            .enumerate()
        {
            assert!(
                (EXPECTED_SCALED_BASE..=EXPECTED_SCALED_BASE + MAX_TOTAL_ADDS).contains(&r),
                "action {i} regret out of expected scaled bounds: got {r}, expected [{EXPECTED_SCALED_BASE}, {}]",
                EXPECTED_SCALED_BASE + MAX_TOTAL_ADDS
            );
            assert!(
                (EXPECTED_SCALED_BASE..=EXPECTED_SCALED_BASE + MAX_TOTAL_ADDS).contains(&s),
                "action {i} strategy_sum out of expected scaled bounds: got {s}, expected [{EXPECTED_SCALED_BASE}, {}]",
                EXPECTED_SCALED_BASE + MAX_TOTAL_ADDS
            );
        }

        // Phase 2: unsynchronized mixed-epoch hammering across epochs 33..=64 to verify
        // lagging/leading threads never deadlock or produce NaN.
        let mut handles2 = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let a = Arc::clone(&arena);
            handles2.push(thread::spawn(move || {
                let deltas = [0.25f64; ACTIONS];
                let mut probs = [0.0f64; ACTIONS];
                for step in 0..32u32 {
                    let epoch = 33 + ((step + tid as u32) % 32);
                    a.current_strategy(row, epoch, &mut probs);
                    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                    a.add_regrets(row, epoch, &deltas);
                    a.add_strategy_sum(row, epoch, 1.0, &probs);
                    let e = a.row_epoch(row);
                    assert_eq!(e & SCALING_BIT, 0);
                    assert!((32..=64).contains(&e));
                }
            }));
        }
        for h in handles2 {
            h.join().expect("worker panicked in phase 2");
        }

        let final_snap = arena.row_snapshot(row);
        assert_eq!(final_snap.epoch_stamp, 64);
        assert!(final_snap.regrets.iter().all(|v| v.is_finite()));
        assert!(final_snap.strategy_sum.iter().all(|v| v.is_finite()));
    }
}
