//! Dense lock-free slot table (`A1` abstraction) backed by an `Arena`.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::arena::{fill_uniform, Arena, InfoSetStore, StoreStats};

/// Lock-free dense table mapping `slot: usize` (`0..num_slots`) to an `Arena` row.
///
/// Each slot stores `0` when unallocated and `row_id + 1` once published with
/// `Ordering::Release`.
pub struct DenseTable {
    pub(crate) slots: Box<[AtomicU32]>,
    pub(crate) arena: Arena,
}

impl DenseTable {
    /// Creates a dense table with `num_slots` slots and a pre-allocated arena.
    pub fn new(num_slots: usize, max_rows: usize, capacity_floats: usize) -> Self {
        let mut slots = Vec::with_capacity(num_slots);
        slots.resize_with(num_slots, || AtomicU32::new(0));
        Self {
            slots: slots.into_boxed_slice(),
            arena: Arena::new(max_rows, capacity_floats),
        }
    }

    /// Returns the total number of dense slots in the table.
    #[inline]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Returns a shared reference to the backing arena.
    #[inline]
    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    /// Read-only lookup of `slot`; never allocates.
    #[inline]
    pub fn get(&self, slot: usize) -> Option<u32> {
        let cell = self.slots.get(slot)?;
        let val = cell.load(Ordering::Acquire);
        if val == 0 {
            None
        } else {
            Some(val - 1)
        }
    }

    /// Lock-free lookup or allocation for `slot`.
    ///
    /// On a rare first-touch race between two threads, the losing thread adopts
    /// the winner's `row_id` (leaving at most one benign unreferenced row in the arena).
    #[inline]
    pub fn get_or_alloc(&self, slot: usize, num_actions: usize, epoch: u32) -> u32 {
        assert!(
            slot < self.slots.len(),
            "DenseTable slot {slot} out of bounds (num_slots={})",
            self.slots.len()
        );
        let existing = self.slots[slot].load(Ordering::Acquire);
        if existing != 0 {
            let row_id = existing - 1;
            debug_assert_eq!(self.arena.row_num_actions(row_id), num_actions);
            return row_id;
        }

        let row_id = self.arena.alloc_row(num_actions, epoch);
        match self.slots[slot].compare_exchange(
            0,
            row_id + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => row_id,
            Err(winner) => {
                let winner_id = winner - 1;
                debug_assert_eq!(self.arena.row_num_actions(winner_id), num_actions);
                winner_id
            }
        }
    }

    /// Iterates over all currently allocated `(slot, row_id)` pairs.
    pub fn iter_allocated(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.slots.iter().enumerate().filter_map(|(slot, cell)| {
            let val = cell.load(Ordering::Acquire);
            if val == 0 {
                None
            } else {
                Some((slot, val - 1))
            }
        })
    }
}

impl InfoSetStore for DenseTable {
    #[inline]
    fn current_strategy(&self, key: u64, num_actions: usize, epoch: u32, out_probs: &mut [f64]) {
        assert!(
            out_probs.len() >= num_actions,
            "out_probs length ({}) < num_actions ({num_actions})",
            out_probs.len()
        );
        let slot = usize::try_from(key).expect("DenseTable key does not fit in usize");
        if let Some(row_id) = self.get(slot) {
            assert_eq!(
                self.arena.row_num_actions(row_id),
                num_actions,
                "DenseTable action count mismatch for slot {slot}"
            );
            self.arena.current_strategy(row_id, epoch, out_probs);
        } else {
            fill_uniform(&mut out_probs[..num_actions]);
        }
    }

    #[inline]
    fn add_regrets(&self, key: u64, num_actions: usize, epoch: u32, deltas: &[f64]) {
        let slot = usize::try_from(key).expect("DenseTable key does not fit in usize");
        let row_id = self.get_or_alloc(slot, num_actions, epoch);
        assert_eq!(
            self.arena.row_num_actions(row_id),
            num_actions,
            "DenseTable action count mismatch for slot {slot}"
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
        let slot = usize::try_from(key).expect("DenseTable key does not fit in usize");
        let row_id = self.get_or_alloc(slot, num_actions, epoch);
        assert_eq!(
            self.arena.row_num_actions(row_id),
            num_actions,
            "DenseTable action count mismatch for slot {slot}"
        );
        self.arena.add_strategy_sum(row_id, epoch, weight, probs);
    }

    #[inline]
    fn average_strategy(&self, key: u64, num_actions: usize, out_probs: &mut [f64]) -> bool {
        let Ok(slot) = usize::try_from(key) else {
            return false;
        };
        let Some(row_id) = self.get(slot) else {
            return false;
        };
        assert_eq!(
            self.arena.row_num_actions(row_id),
            num_actions,
            "DenseTable action count mismatch for slot {slot}"
        );
        self.arena.average_strategy(row_id, out_probs)
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        usize::try_from(key)
            .ok()
            .and_then(|slot| self.get(slot))
            .is_some()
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
    fn dense_table_basic_and_non_allocating_queries() {
        let table = DenseTable::new(16, 16, 128);
        assert!(!table.contains(3));

        let mut probs = [0.0; 4];
        assert!(!table.average_strategy(3, 4, &mut probs));
        assert!(!table.contains(3));

        table.current_strategy(3, 4, 1, &mut probs);
        for &p in &probs {
            assert!((p - 0.25).abs() < 1e-12);
        }
        assert!(!table.contains(3));

        table.add_regrets(3, 4, 1, &[0.0, 2.0, 6.0, -1.0]);
        assert!(table.contains(3));
        assert!(!table.average_strategy(3, 4, &mut probs));

        table.current_strategy(3, 4, 1, &mut probs);
        assert!((probs[0] - 0.0).abs() < 1e-6);
        assert!((probs[1] - 0.25).abs() < 1e-6);
        assert!((probs[2] - 0.75).abs() < 1e-6);
        assert!((probs[3] - 0.0).abs() < 1e-6);

        table.add_strategy_sum(3, 4, 1, 1.0, &probs);
        let mut avg = [0.0; 4];
        assert!(table.average_strategy(3, 4, &mut avg));
        assert!((avg[1] - 0.25).abs() < 1e-6);
        assert!((avg[2] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn dense_table_concurrent_16_threads_stress() {
        const THREADS: usize = 16;
        const SHARED_KEYS: usize = 32;
        const PRIVATE_PER_THREAD: usize = 32;
        const ITERS: usize = 400;
        const ACTIONS: usize = 5;

        let num_slots = SHARED_KEYS + THREADS * PRIVATE_PER_THREAD;
        // Leave small headroom for first-touch CAS race orphans.
        let max_rows = num_slots + THREADS * SHARED_KEYS;
        let table = Arc::new(DenseTable::new(num_slots, max_rows, max_rows * ACTIONS * 2));

        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let t = Arc::clone(&table);
            handles.push(thread::spawn(move || {
                let mut probs = [0.0; ACTIONS];
                let deltas = [0.5, -0.25, 1.0, 0.25, -0.5];
                for iter in 0..ITERS {
                    let epoch = (iter / 100) as u32 + 1;
                    // Hammer overlapping keys
                    let shared = (iter + tid) % SHARED_KEYS;
                    t.current_strategy(shared as u64, ACTIONS, epoch, &mut probs);
                    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                    t.add_regrets(shared as u64, ACTIONS, epoch, &deltas);
                    t.add_strategy_sum(shared as u64, ACTIONS, epoch, 1.0, &probs);

                    // Hammer disjoint private keys
                    let priv_slot = SHARED_KEYS + tid * PRIVATE_PER_THREAD + (iter % PRIVATE_PER_THREAD);
                    t.current_strategy(priv_slot as u64, ACTIONS, epoch, &mut probs);
                    assert!(probs.iter().all(|p| p.is_finite() && *p >= 0.0));
                    t.add_regrets(priv_slot as u64, ACTIONS, epoch, &deltas);
                    t.add_strategy_sum(priv_slot as u64, ACTIONS, epoch, 1.0, &probs);
                }
            }));
        }

        for h in handles {
            h.join().expect("worker panicked");
        }

        // Verify every shared and private slot has a valid, non-NaN average strategy and exact visits.
        let mut avg = [0.0; ACTIONS];
        let mut total_shared_visits = 0u64;
        for slot in 0..SHARED_KEYS {
            let row_id = table.get(slot).expect("shared slot allocated");
            total_shared_visits += table.arena().row_visits(row_id) as u64;
            assert!(table.average_strategy(slot as u64, ACTIONS, &mut avg));
            let sum: f64 = avg.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            assert!(avg.iter().all(|p| p.is_finite() && *p >= 0.0));
        }
        assert_eq!(total_shared_visits, (THREADS * ITERS) as u64);

        for tid in 0..THREADS {
            let mut priv_visits = 0u64;
            for k in 0..PRIVATE_PER_THREAD {
                let slot = SHARED_KEYS + tid * PRIVATE_PER_THREAD + k;
                let row_id = table.get(slot).expect("private slot allocated");
                priv_visits += table.arena().row_visits(row_id) as u64;
                assert!(table.average_strategy(slot as u64, ACTIONS, &mut avg));
                let sum: f64 = avg.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5);
            }
            assert_eq!(priv_visits, ITERS as u64);
        }

        let stats = table.stats();
        assert!(stats.allocated_rows >= num_slots);
        assert!(stats.max_visits >= (THREADS * ITERS / SHARED_KEYS) as u32);
    }
}
