//! Lock-free open-addressing hash table (`A2`, Kuhn, Tiny T2/T3, LBR) backed by an `Arena`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::arena::{fill_uniform, Arena, InfoSetStore, StoreStats};

/// Sentinel key marking an unoccupied hash bucket.
///
/// Callers must not insert `EMPTY_KEY` (`u64::MAX`) into a `HashTable`.
pub const EMPTY_KEY: u64 = u64::MAX;

/// Sentinel row value marking a bucket whose allocator panicked before publishing a row.
///
/// Because `Arena::new` requires `max_rows < u32::MAX`, valid `row_id + 1` values
/// are strictly `< u32::MAX`, leaving `u32::MAX` unambiguous.
const POISONED_ROW: u32 = u32::MAX;

struct RowPublishGuard<'a> {
    slot: &'a AtomicU32,
    published: bool,
}

impl Drop for RowPublishGuard<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.slot.store(POISONED_ROW, Ordering::Release);
        }
    }
}

#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Lock-free open-addressing hash table mapping arbitrary `u64` keys (`key != EMPTY_KEY`)
/// to rows in a pre-allocated `Arena`.
pub struct HashTable {
    pub(crate) keys: Box<[AtomicU64]>,
    pub(crate) rows: Box<[AtomicU32]>,
    pub(crate) mask: usize,
    pub(crate) arena: Arena,
}

impl HashTable {
    /// Creates a hash table with at least `min_buckets` (rounded up to a power of two)
    /// buckets and a pre-allocated arena.
    pub fn new(min_buckets: usize, max_rows: usize, capacity_floats: usize) -> Self {
        let num_buckets = min_buckets.max(2).next_power_of_two();
        let mut keys = Vec::with_capacity(num_buckets);
        keys.resize_with(num_buckets, || AtomicU64::new(EMPTY_KEY));

        let mut rows = Vec::with_capacity(num_buckets);
        rows.resize_with(num_buckets, || AtomicU32::new(0));

        Self {
            keys: keys.into_boxed_slice(),
            rows: rows.into_boxed_slice(),
            mask: num_buckets - 1,
            arena: Arena::new(max_rows, capacity_floats),
        }
    }

    /// Creates a hash table automatically sized to <= 50% load factor for `max_rows`.
    pub fn with_max_rows(max_rows: usize, capacity_floats: usize) -> Self {
        let min_buckets = max_rows.saturating_mul(2).max(16);
        Self::new(min_buckets, max_rows, capacity_floats)
    }

    /// Returns the power-of-two bucket count.
    #[inline]
    pub fn num_buckets(&self) -> usize {
        self.keys.len()
    }

    /// Returns a shared reference to the backing arena.
    #[inline]
    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    /// Read-only lookup of `key`; never allocates and never spins.
    ///
    /// If another thread has claimed the bucket for `key` but has not yet published
    /// `rows[idx]`, returns `None`.
    #[inline]
    pub fn get(&self, key: u64) -> Option<u32> {
        if key == EMPTY_KEY {
            return None;
        }
        let mask = self.mask;
        let start = (splitmix64(key) as usize) & mask;
        for step in 0..=mask {
            let idx = (start + step) & mask;
            let existing = self.keys[idx].load(Ordering::Acquire);
            if existing == key {
                let r = self.rows[idx].load(Ordering::Acquire);
                return if r == 0 || r == POISONED_ROW {
                    None
                } else {
                    Some(r - 1)
                };
            }
            if existing == EMPTY_KEY {
                return None;
            }
        }
        None
    }

    /// Lock-free lookup or insertion for `key` (`key != EMPTY_KEY`).
    #[inline]
    pub fn get_or_alloc(&self, key: u64, num_actions: usize, epoch: u32) -> u32 {
        assert_ne!(
            key, EMPTY_KEY,
            "HashTable key cannot equal EMPTY_KEY (u64::MAX)"
        );
        let mask = self.mask;
        let start = (splitmix64(key) as usize) & mask;

        for step in 0..=mask {
            let idx = (start + step) & mask;
            let existing = self.keys[idx].load(Ordering::Acquire);
            if existing == key {
                let row_id = self.wait_row_ready(idx);
                debug_assert_eq!(self.arena.row_num_actions(row_id), num_actions);
                return row_id;
            }
            if existing == EMPTY_KEY {
                match self.keys[idx].compare_exchange(
                    EMPTY_KEY,
                    key,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        let mut guard = RowPublishGuard {
                            slot: &self.rows[idx],
                            published: false,
                        };
                        let row_id = self.arena.alloc_row(num_actions, epoch);
                        self.rows[idx].store(row_id + 1, Ordering::Release);
                        guard.published = true;
                        return row_id;
                    }
                    Err(actual) => {
                        if actual == key {
                            let row_id = self.wait_row_ready(idx);
                            debug_assert_eq!(self.arena.row_num_actions(row_id), num_actions);
                            return row_id;
                        }
                    }
                }
            }
        }

        panic!(
            "HashTable is full (num_buckets={}, allocated_rows={})",
            self.keys.len(),
            self.arena.allocated_rows()
        );
    }

    #[inline]
    fn wait_row_ready(&self, idx: usize) -> u32 {
        loop {
            let r = self.rows[idx].load(Ordering::Acquire);
            if r == POISONED_ROW {
                panic!("HashTable bucket {idx} was poisoned by a panicked allocator");
            }
            if r != 0 {
                return r - 1;
            }
            std::hint::spin_loop();
        }
    }

    /// Iterates over all published `(key, row_id)` entries in the hash table.
    pub fn iter_allocated(&self) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.keys
            .iter()
            .zip(self.rows.iter())
            .filter_map(|(k, r)| {
                let key = k.load(Ordering::Acquire);
                if key == EMPTY_KEY {
                    return None;
                }
                let row = r.load(Ordering::Acquire);
                if row == 0 || row == POISONED_ROW {
                    None
                } else {
                    Some((key, row - 1))
                }
            })
    }
}

impl InfoSetStore for HashTable {
    #[inline]
    fn current_strategy(&self, key: u64, num_actions: usize, epoch: u32, out_probs: &mut [f64]) {
        assert!(
            out_probs.len() >= num_actions,
            "out_probs length ({}) < num_actions ({num_actions})",
            out_probs.len()
        );
        if let Some(row_id) = self.get(key) {
            assert_eq!(
                self.arena.row_num_actions(row_id),
                num_actions,
                "HashTable action count mismatch for key {key:#x}"
            );
            self.arena.current_strategy(row_id, epoch, out_probs);
        } else {
            fill_uniform(&mut out_probs[..num_actions]);
        }
    }

    #[inline]
    fn add_regrets(&self, key: u64, num_actions: usize, epoch: u32, deltas: &[f64]) {
        let row_id = self.get_or_alloc(key, num_actions, epoch);
        assert_eq!(
            self.arena.row_num_actions(row_id),
            num_actions,
            "HashTable action count mismatch for key {key:#x}"
        );
        self.arena.add_regrets(row_id, epoch, deltas);
    }

    #[inline]
    fn add_strategy_sum(
        &self,
        key: u64,
        num_actions: usize,
        epoch: u32,
        weight: f64,
        probs: &[f64],
    ) {
        let row_id = self.get_or_alloc(key, num_actions, epoch);
        assert_eq!(
            self.arena.row_num_actions(row_id),
            num_actions,
            "HashTable action count mismatch for key {key:#x}"
        );
        self.arena.add_strategy_sum(row_id, epoch, weight, probs);
    }

    #[inline]
    fn average_strategy(&self, key: u64, num_actions: usize, out_probs: &mut [f64]) -> bool {
        let Some(row_id) = self.get(key) else {
            return false;
        };
        assert_eq!(
            self.arena.row_num_actions(row_id),
            num_actions,
            "HashTable action count mismatch for key {key:#x}"
        );
        self.arena.average_strategy(row_id, out_probs)
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        self.get(key).is_some()
    }

    fn stats(&self) -> StoreStats {
        self.arena.stats()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::*;

    #[test]
    fn hash_table_collision_and_high_load() {
        // 8192 buckets, insert 7000 keys (~85% load factor -> heavy linear probing).
        const NUM_BUCKETS: usize = 8192;
        const NUM_KEYS: usize = 7000;
        let table = HashTable::new(NUM_BUCKETS, NUM_KEYS, NUM_KEYS * 6);

        for i in 0..NUM_KEYS {
            let key = (i as u64).wrapping_mul(0x1234_5678_9abc_def1) ^ 0x55aa_55aa_1122_3344;
            let r0 = (i % 7) as f64 + 1.0;
            let r1 = ((i * 3) % 11) as f64 + 1.0;
            let r2 = ((i * 5) % 13) as f64 + 1.0;
            table.add_regrets(key, 3, 1, &[r0, r1, r2]);
            table.add_strategy_sum(key, 3, 1, 1.0, &[r0, r1, r2]);
        }

        assert_eq!(table.stats().allocated_rows, NUM_KEYS);

        let mut avg = [0.0; 3];
        let mut regs = [0.0; 3];
        for i in 0..NUM_KEYS {
            let key = (i as u64).wrapping_mul(0x1234_5678_9abc_def1) ^ 0x55aa_55aa_1122_3344;
            let row_id = table.get(key).expect("key must exist");
            table.arena().row_regrets(row_id, &mut regs);

            let r0 = (i % 7) as f64 + 1.0;
            let r1 = ((i * 3) % 11) as f64 + 1.0;
            let r2 = ((i * 5) % 13) as f64 + 1.0;
            assert!((regs[0] - r0).abs() < 1e-6);
            assert!((regs[1] - r1).abs() < 1e-6);
            assert!((regs[2] - r2).abs() < 1e-6);

            assert!(table.average_strategy(key, 3, &mut avg));
            let s = r0 + r1 + r2;
            assert!((avg[0] - r0 / s).abs() < 1e-6);
            assert!((avg[1] - r1 / s).abs() < 1e-6);
            assert!((avg[2] - r2 / s).abs() < 1e-6);
        }

        // Uninserted keys return false/None without allocating.
        assert!(!table.contains(0xdead_beef_cafe_babe));
        assert!(!table.contains(EMPTY_KEY));
        assert!(!table.average_strategy(0xdead_beef_cafe_babe, 3, &mut avg));
        assert_eq!(table.stats().allocated_rows, NUM_KEYS);
    }

    #[test]
    fn hash_table_concurrent_16_threads_stress() {
        const THREADS: usize = 16;
        const SHARED_KEYS: usize = 32;
        const PRIVATE_PER_THREAD: usize = 48;
        const ITERS: usize = 400;
        const ACTIONS: usize = 4;

        let total_unique = SHARED_KEYS + THREADS * PRIVATE_PER_THREAD;
        let table = Arc::new(HashTable::new(
            (total_unique * 2).next_power_of_two(),
            total_unique,
            total_unique * ACTIONS * 2,
        ));

        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let t = Arc::clone(&table);
            handles.push(thread::spawn(move || {
                let mut probs = [0.0; ACTIONS];
                let deltas = [0.75, -0.25, 0.5, 0.125];
                for iter in 0..ITERS {
                    let epoch = (iter / 100) as u32 + 1;

                    // Overlapping shared keys
                    let sk = ((iter + tid) % SHARED_KEYS) as u64 + 1000;
                    t.current_strategy(sk, ACTIONS, epoch, &mut probs);
                    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                    t.add_regrets(sk, ACTIONS, epoch, &deltas);
                    t.add_strategy_sum(sk, ACTIONS, epoch, 1.0, &probs);

                    // Disjoint private keys
                    let pk = ((tid as u64) << 32) | ((iter % PRIVATE_PER_THREAD) as u64);
                    t.current_strategy(pk, ACTIONS, epoch, &mut probs);
                    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                    t.add_regrets(pk, ACTIONS, epoch, &deltas);
                    t.add_strategy_sum(pk, ACTIONS, epoch, 1.0, &probs);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker panicked");
        }

        // Exact row count: in HashTable only the bucket CAS winner allocates an arena row!
        let stats = table.stats();
        assert_eq!(stats.allocated_rows, total_unique);

        let mut avg = [0.0; ACTIONS];
        let mut total_shared_visits = 0u64;
        for k in 0..SHARED_KEYS {
            let key = k as u64 + 1000;
            let row_id = table.get(key).expect("shared key present");
            total_shared_visits += table.arena().row_visits(row_id) as u64;
            assert!(table.average_strategy(key, ACTIONS, &mut avg));
            let sum: f64 = avg.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            assert!(avg.iter().all(|p| p.is_finite() && *p >= 0.0));
        }
        assert_eq!(total_shared_visits, (THREADS * ITERS) as u64);

        for tid in 0..THREADS {
            let mut priv_visits = 0u64;
            for k in 0..PRIVATE_PER_THREAD {
                let key = ((tid as u64) << 32) | (k as u64);
                let row_id = table.get(key).expect("private key present");
                priv_visits += table.arena().row_visits(row_id) as u64;
                assert!(table.average_strategy(key, ACTIONS, &mut avg));
                let sum: f64 = avg.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5);
            }
            assert_eq!(priv_visits, ITERS as u64);
        }

        assert!(stats.max_visits >= (THREADS * ITERS / SHARED_KEYS) as u32);
    }

    #[test]
    #[should_panic(expected = "EMPTY_KEY")]
    fn hash_table_rejects_empty_key_insert() {
        let table = HashTable::new(16, 4, 32);
        table.add_regrets(EMPTY_KEY, 2, 1, &[1.0, 2.0]);
    }

    #[test]
    fn hash_table_poisoned_bucket_does_not_livelock() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        // Zero row capacity guarantees `alloc_row` panics after claiming `keys[idx]`.
        let table = HashTable::new(16, 0, 0);
        let first = catch_unwind(AssertUnwindSafe(|| {
            table.get_or_alloc(42, 2, 1);
        }));
        assert!(first.is_err(), "expected alloc_row panic on 0-row arena");
        assert_eq!(table.get(42), None);

        // Subsequent lookup/insert for the same key must panic promptly instead of spinning.
        let second = catch_unwind(AssertUnwindSafe(|| {
            table.get_or_alloc(42, 2, 1);
        }));
        let err = second.expect_err("expected poisoned bucket panic");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(msg.contains("poisoned"), "unexpected panic message: {msg}");
    }
}
