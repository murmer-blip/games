//! Generic extensive-form game trait and strictly capped Rayon thread pool builder.

use game_rng::Xoshiro256PlusPlus;
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

/// Hard upper bound on solver worker threads (ignores `RAYON_NUM_THREADS`).
pub const MAX_SOLVER_THREADS: usize = 21;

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

/// Generic extensive-form game interface consumed by the ES-MCCFR engine.
pub trait Game: Sync {
    /// Complete game state (public + private information).
    type State: Clone;

    /// Lightweight action handle.
    type Action: Copy;

    /// Total number of players (`>= 1`).
    fn num_players(&self) -> usize;

    /// Upper bound on the number of legal actions at any decision node.
    fn max_actions(&self) -> usize;

    /// Samples an initial chance deal / root state using `rng`.
    fn sample_initial_state(&self, rng: &mut Xoshiro256PlusPlus) -> Self::State;

    /// Returns `true` if `state` is a terminal leaf.
    fn is_terminal(&self, state: &Self::State) -> bool;

    /// Payoff to `traverser` at a terminal `state`.
    fn terminal_utility(&self, state: &Self::State, traverser: usize) -> f64;

    /// Acting player index in `0..self.num_players()` at a non-terminal `state`.
    fn current_player(&self, state: &Self::State) -> usize;

    /// Information-set key for `player` at `state` (must not equal `game_store::EMPTY_KEY`
    /// when used with `HashTable`).
    fn info_key(&self, state: &Self::State, player: usize) -> u64;

    /// Writes all legal actions at `state` into `out` (caller clears `out` before calling).
    fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>);

    /// Returns the successor state after applying `action` to `state`.
    fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_cap_clamps_strictly() {
        assert_eq!(clamp_solver_threads(0), 1);
        assert_eq!(clamp_solver_threads(1), 1);
        assert_eq!(clamp_solver_threads(8), 8);
        assert_eq!(clamp_solver_threads(MAX_SOLVER_THREADS), MAX_SOLVER_THREADS);
        assert_eq!(clamp_solver_threads(64), MAX_SOLVER_THREADS);
        assert_eq!(clamp_solver_threads(usize::MAX), MAX_SOLVER_THREADS);

        let pool_min = build_capped_pool(0).expect("build min pool");
        assert_eq!(pool_min.current_num_threads(), 1);

        let pool_max = build_capped_pool(64).expect("build capped pool");
        assert_eq!(pool_max.current_num_threads(), MAX_SOLVER_THREADS);
    }
}
