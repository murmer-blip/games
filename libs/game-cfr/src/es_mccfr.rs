//! External-Sampling MCCFR engine with Linear-CFR epochs, strict thread capping,
//! zero-allocation per-node traversal, and quiescent checkpoint barriers.

use std::time::Instant;

use game_rng::{derive_seed, Xoshiro256PlusPlus};
use game_store::InfoSetStore;
use rayon::prelude::*;

use crate::game::{build_capped_pool, clamp_solver_threads, Game};

/// Upper bound on valid 1-based Linear-CFR epoch values (matches `ld-store`'s `SCALING_BIT`).
const MAX_EPOCH: u32 = (1u32 << 31) - 1;

/// Configuration for an External-Sampling MCCFR run.
#[derive(Debug, Clone)]
pub struct MccfrConfig {
    /// Total target iterations across the solve (1 iteration = 1 external-sampling traversal).
    /// When resuming, this is the cumulative target including `start_iteration`.
    pub total_iterations: u64,
    /// Number of 1-based Linear-CFR epochs (`1..=num_epochs`, default 200).
    pub num_epochs: u32,
    /// Requested worker thread count (clamped strictly to `1..=MAX_SOLVER_THREADS`).
    pub num_threads: usize,
    /// Master RNG seed.
    pub master_seed: u64,
    /// Player-count / variant tag mixed into `derive_seed`.
    pub p_tag: u8,
    /// Cumulative iterations already completed before this call (0 for a fresh run).
    pub start_iteration: u64,
    /// 1-based starting epoch (default 1).
    pub start_epoch: u32,
    /// Optional wall-clock limit in seconds.
    pub time_limit_secs: Option<f64>,
    /// Optional wall-clock interval in seconds between quiescent `on_checkpoint` calls.
    pub checkpoint_interval_secs: Option<f64>,
    /// If `Some(seat)`, traverse exclusively for `seat`; if `None`, cycle `iter % num_players`.
    pub single_traverser: Option<usize>,
}

impl Default for MccfrConfig {
    fn default() -> Self {
        Self {
            total_iterations: 0,
            num_epochs: 200,
            num_threads: 1,
            master_seed: 1,
            p_tag: 0,
            start_iteration: 0,
            start_epoch: 1,
            time_limit_secs: None,
            checkpoint_interval_secs: None,
            single_traverser: None,
        }
    }
}

/// Summary statistics returned by `run_es_mccfr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MccfrRunStats {
    /// Cumulative iteration count reached at the end of this run.
    pub iterations_done: u64,
    /// Highest 1-based epoch active at the end of this run.
    pub final_epoch: u32,
    /// Wall-clock duration of this call in seconds.
    pub elapsed_secs: f64,
    /// Throughput (iterations executed in this call divided by `elapsed_secs`).
    pub iters_per_sec: f64,
    /// `true` if the run terminated early due to `time_limit_secs`.
    pub stopped_by_time_limit: bool,
}

/// Preallocated per-worker scratch buffers indexed by recursion depth so node traversal
/// performs zero heap allocations in the hot loop.
struct ScratchBuffers<G: Game> {
    max_actions: usize,
    actions_stack: Vec<Vec<G::Action>>,
    strat_stack: Vec<Vec<f64>>,
    deltas_stack: Vec<Vec<f64>>,
}

impl<G: Game> ScratchBuffers<G> {
    fn new(max_actions: usize, initial_depth: usize) -> Self {
        let mut actions_stack = Vec::with_capacity(initial_depth);
        let mut strat_stack = Vec::with_capacity(initial_depth);
        let mut deltas_stack = Vec::with_capacity(initial_depth);

        for _ in 0..initial_depth {
            actions_stack.push(Vec::with_capacity(max_actions));
            strat_stack.push(vec![0.0; max_actions]);
            deltas_stack.push(vec![0.0; max_actions]);
        }

        Self {
            max_actions,
            actions_stack,
            strat_stack,
            deltas_stack,
        }
    }

    #[inline]
    fn ensure_depth(&mut self, depth: usize) {
        while self.actions_stack.len() <= depth {
            self.actions_stack.push(Vec::with_capacity(self.max_actions));
            self.strat_stack.push(vec![0.0; self.max_actions]);
            self.deltas_stack.push(vec![0.0; self.max_actions]);
        }
    }
}

/// Computes the inclusive-start, exclusive-end iteration range `[start, end)` for 1-based `epoch`.
#[inline]
fn epoch_iter_bounds(total_iterations: u64, num_epochs: u32, epoch: u32) -> (u64, u64) {
    let e = epoch as u128;
    let total = total_iterations as u128;
    let epochs = num_epochs as u128;
    let start = ((e - 1) * total / epochs) as u64;
    let end = (e * total / epochs) as u64;
    (start, end)
}

#[inline]
fn seed_worker_for_epoch(
    cfg: &MccfrConfig,
    worker_idx: usize,
    epoch: u32,
    iter_begin: u64,
    epoch_start: u64,
) -> Xoshiro256PlusPlus {
    if iter_begin == epoch_start {
        Xoshiro256PlusPlus::from_derived(cfg.master_seed, cfg.p_tag, worker_idx as u32, epoch)
    } else {
        // Mid-epoch resume: mix `iter_begin` into the master seed so the resumed suffix
        // draws an independent RNG stream instead of replaying the completed prefix.
        let mixed = cfg.master_seed ^ iter_begin.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Xoshiro256PlusPlus::from_seed(derive_seed(mixed, cfg.p_tag, worker_idx as u32, epoch))
    }
}

/// Runs External-Sampling MCCFR with lazy Linear-CFR epoch scaling.
///
/// - Uses a dedicated Rayon pool strictly clamped to `1..=MAX_SOLVER_THREADS` when
///   `num_threads > 1`, and runs sequentially on the calling thread when `num_threads == 1`
///   for guaranteed bit-reproducibility.
/// - Invokes `on_checkpoint(iterations_done, epoch, store)` only at quiescent barriers
///   (between parallel waves / epochs) so `store` is guaranteed 100% idle for atomic saves.
pub fn run_es_mccfr<G, S, F>(
    game: &G,
    store: &S,
    cfg: &MccfrConfig,
    mut on_checkpoint: F,
) -> MccfrRunStats
where
    G: Game,
    S: InfoSetStore,
    F: FnMut(u64, u32, &S),
{
    let num_players = game.num_players();
    assert!(num_players >= 1, "Game::num_players() must be >= 1");
    assert!(
        cfg.num_epochs >= 1 && cfg.num_epochs <= MAX_EPOCH,
        "num_epochs ({}) must be in 1..={MAX_EPOCH}",
        cfg.num_epochs
    );
    assert!(
        cfg.start_epoch >= 1,
        "start_epoch ({}) must be >= 1",
        cfg.start_epoch
    );
    if let Some(seat) = cfg.single_traverser {
        assert!(
            seat < num_players,
            "single_traverser ({seat}) must be < num_players ({num_players})"
        );
    }

    let start_time = Instant::now();
    let num_threads = clamp_solver_threads(cfg.num_threads);
    let max_actions = game.max_actions().max(2);

    // When only one player is ever traversed, accumulate reach-weighted average strategy
    // at traverser nodes so `store.average_strategy` is populated for that player.
    let update_traverser_avg = cfg.single_traverser.is_some() || num_players == 1;

    let mut iterations_done = cfg.start_iteration;
    let mut executed_in_run: u64 = 0;
    let mut final_epoch = cfg.start_epoch.min(cfg.num_epochs);
    let mut stopped_by_time_limit = false;

    if let Some(limit) = cfg.time_limit_secs {
        if limit <= 0.0 {
            return MccfrRunStats {
                iterations_done,
                final_epoch,
                elapsed_secs: start_time.elapsed().as_secs_f64(),
                iters_per_sec: 0.0,
                stopped_by_time_limit: true,
            };
        }
    }

    if cfg.start_epoch > cfg.num_epochs || cfg.start_iteration >= cfg.total_iterations {
        let elapsed_secs = start_time.elapsed().as_secs_f64();
        return MccfrRunStats {
            iterations_done,
            final_epoch,
            elapsed_secs,
            iters_per_sec: 0.0,
            stopped_by_time_limit: false,
        };
    }

    let pool = if num_threads > 1 {
        Some(
            build_capped_pool(num_threads)
                .expect("failed to build capped Rayon solver thread pool"),
        )
    } else {
        None
    };

    const INITIAL_DEPTH_CAP: usize = 32;
    let mut worker_rngs: Vec<Xoshiro256PlusPlus> =
        vec![Xoshiro256PlusPlus::from_seed(1); num_threads];
    let mut single_scratch = if pool.is_none() {
        Some(ScratchBuffers::<G>::new(max_actions, INITIAL_DEPTH_CAP))
    } else {
        None
    };

    let mut last_checkpoint = Instant::now();
    let use_sub_epoch_waves = cfg.time_limit_secs.is_some()
        || cfg
            .checkpoint_interval_secs
            .is_some_and(|secs| secs.is_finite() && secs > 0.0);

    let mut last_wave_iters: u64 = 0;

    'epochs: for epoch in cfg.start_epoch..=cfg.num_epochs {
        let (epoch_start, epoch_end) =
            epoch_iter_bounds(cfg.total_iterations, cfg.num_epochs, epoch);
        let iter_begin = epoch_start.max(cfg.start_iteration);
        if iter_begin >= epoch_end {
            continue;
        }

        final_epoch = epoch;

        for (w_idx, rng) in worker_rngs.iter_mut().enumerate() {
            *rng = seed_worker_for_epoch(cfg, w_idx, epoch, iter_begin, epoch_start);
        }

        let mut cursor = iter_begin;
        while cursor < epoch_end {
            let remaining_in_epoch = epoch_end - cursor;
            let wave_len = if !use_sub_epoch_waves {
                remaining_in_epoch
            } else {
                choose_wave_size(
                    remaining_in_epoch,
                    num_threads,
                    executed_in_run,
                    last_wave_iters,
                    start_time.elapsed().as_secs_f64(),
                    cfg.time_limit_secs,
                    cfg.checkpoint_interval_secs,
                )
            };

            let wave_start = cursor;
            let wave_end = cursor + wave_len;

            run_wave(
                game,
                store,
                pool.as_ref(),
                &mut worker_rngs,
                single_scratch.as_mut(),
                max_actions,
                INITIAL_DEPTH_CAP,
                wave_start,
                wave_end,
                epoch,
                num_players,
                cfg.single_traverser,
                update_traverser_avg,
            );

            cursor = wave_end;
            iterations_done = wave_end;
            executed_in_run += wave_len;
            last_wave_iters = wave_len;

            // Table is 100% quiescent here. Check periodic checkpoint and wall-clock limit.
            if let Some(interval) = cfg.checkpoint_interval_secs {
                if interval.is_finite()
                    && interval >= 0.0
                    && (interval > 0.0 || cursor == epoch_end)
                    && last_checkpoint.elapsed().as_secs_f64() >= interval
                {
                    on_checkpoint(iterations_done, epoch, store);
                    last_checkpoint = Instant::now();
                }
            }

            if let Some(limit) = cfg.time_limit_secs {
                if start_time.elapsed().as_secs_f64() >= limit {
                    stopped_by_time_limit = true;
                    break 'epochs;
                }
            }
        }
    }

    let elapsed_secs = start_time.elapsed().as_secs_f64();
    let iters_per_sec = if elapsed_secs > 0.0 {
        (executed_in_run as f64) / elapsed_secs
    } else {
        0.0
    };

    MccfrRunStats {
        iterations_done,
        final_epoch,
        elapsed_secs,
        iters_per_sec,
        stopped_by_time_limit,
    }
}

fn choose_wave_size(
    remaining_in_epoch: u64,
    num_threads: usize,
    executed_in_run: u64,
    last_wave_iters: u64,
    elapsed_secs: f64,
    time_limit_secs: Option<f64>,
    checkpoint_interval_secs: Option<f64>,
) -> u64 {
    let min_batch = (num_threads as u64).max(1);
    if remaining_in_epoch <= min_batch {
        return remaining_in_epoch;
    }

    // Initial small probe batch to measure empirical throughput before sizing waves.
    if executed_in_run == 0 || elapsed_secs <= 1e-6 {
        return (min_batch * 64).min(remaining_in_epoch);
    }

    let mut target_wave_secs = 2.0f64;
    if let Some(limit) = time_limit_secs {
        let remaining_secs = (limit - elapsed_secs).max(0.0);
        target_wave_secs = target_wave_secs.min((remaining_secs * 0.25).clamp(0.02, 2.0));
    }
    if let Some(interval) = checkpoint_interval_secs {
        if interval.is_finite() && interval > 0.0 {
            target_wave_secs = target_wave_secs.min((interval * 0.25).clamp(0.02, 5.0));
        }
    }

    let throughput = (executed_in_run as f64) / elapsed_secs;
    let est = (throughput * target_wave_secs).round().max(min_batch as f64) as u64;

    // Limit step-up growth to avoid overshooting a tight time budget after a fast warmup wave.
    let growth_cap = if last_wave_iters > 0 {
        last_wave_iters.saturating_mul(4).max(min_batch * 64)
    } else {
        min_batch * 64
    };

    let raw = est.min(growth_cap).max(min_batch);
    // Align to a multiple of `num_threads` when smaller than `remaining_in_epoch`.
    let aligned = if raw >= remaining_in_epoch {
        remaining_in_epoch
    } else {
        ((raw / min_batch).max(1) * min_batch).min(remaining_in_epoch)
    };
    aligned.max(1)
}

#[allow(clippy::too_many_arguments)]
fn run_wave<G, S>(
    game: &G,
    store: &S,
    pool: Option<&rayon::ThreadPool>,
    worker_rngs: &mut [Xoshiro256PlusPlus],
    single_scratch: Option<&mut ScratchBuffers<G>>,
    max_actions: usize,
    initial_depth: usize,
    wave_start: u64,
    wave_end: u64,
    epoch: u32,
    num_players: usize,
    single_traverser: Option<usize>,
    update_traverser_avg: bool,
) where
    G: Game,
    S: InfoSetStore,
{
    let wave_len = wave_end - wave_start;
    if wave_len == 0 {
        return;
    }

    if let Some(pool) = pool {
        let num_workers = worker_rngs.len() as u64;
        pool.install(|| {
            worker_rngs
                .par_iter_mut()
                .enumerate()
                .for_each_init(
                    || ScratchBuffers::<G>::new(max_actions, initial_depth),
                    |scratch, (w_idx, rng)| {
                        let w = w_idx as u64;
                        let w_start = wave_start
                            + ((w as u128 * wave_len as u128) / num_workers as u128) as u64;
                        let w_end = wave_start
                            + (((w + 1) as u128 * wave_len as u128) / num_workers as u128) as u64;
                        run_worker_range(
                            game,
                            store,
                            rng,
                            scratch,
                            w_start,
                            w_end,
                            epoch,
                            num_players,
                            single_traverser,
                            update_traverser_avg,
                        );
                    },
                );
        });
    } else {
        let scratch = single_scratch.expect("single-thread scratch buffer must be initialized");
        run_worker_range(
            game,
            store,
            &mut worker_rngs[0],
            scratch,
            wave_start,
            wave_end,
            epoch,
            num_players,
            single_traverser,
            update_traverser_avg,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn run_worker_range<G, S>(
    game: &G,
    store: &S,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut ScratchBuffers<G>,
    iter_start: u64,
    iter_end: u64,
    epoch: u32,
    num_players: usize,
    single_traverser: Option<usize>,
    update_traverser_avg: bool,
) where
    G: Game,
    S: InfoSetStore,
{
    let p_u64 = num_players as u64;
    if update_traverser_avg {
        for iter in iter_start..iter_end {
            let traverser = single_traverser.unwrap_or((iter % p_u64) as usize);
            let root = game.sample_initial_state(rng);
            let _ =
                traverse::<G, S, true>(game, store, &root, traverser, epoch, 0, 1.0, rng, scratch);
        }
    } else {
        for iter in iter_start..iter_end {
            let traverser = (iter % p_u64) as usize;
            let root = game.sample_initial_state(rng);
            let _ =
                traverse::<G, S, false>(game, store, &root, traverser, epoch, 0, 1.0, rng, scratch);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn traverse<G, S, const UPDATE_TRAVERSER_AVG: bool>(
    game: &G,
    store: &S,
    state: &G::State,
    traverser: usize,
    epoch: u32,
    depth: usize,
    traverser_reach: f64,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut ScratchBuffers<G>,
) -> f64
where
    G: Game,
    S: InfoSetStore,
{
    if game.is_terminal(state) {
        return game.terminal_utility(state, traverser);
    }

    scratch.ensure_depth(depth);

    let n_act = {
        let actions = &mut scratch.actions_stack[depth];
        actions.clear();
        game.legal_actions(state, actions);
        actions.len()
    };
    debug_assert!(
        n_act > 0,
        "non-terminal state returned zero legal actions"
    );

    if n_act == 1 {
        let action = scratch.actions_stack[depth][0];
        let next = game.apply_action(state, action);
        return traverse::<G, S, UPDATE_TRAVERSER_AVG>(
            game,
            store,
            &next,
            traverser,
            epoch,
            depth + 1,
            traverser_reach,
            rng,
            scratch,
        );
    }

    let player = game.current_player(state);
    let key = game.info_key(state, player);

    if player == traverser {
        {
            let strat = &mut scratch.strat_stack[depth];
            if strat.len() < n_act {
                strat.resize(n_act, 0.0);
            }
            store.current_strategy(key, n_act, epoch, &mut strat[..n_act]);
            if UPDATE_TRAVERSER_AVG && traverser_reach > 0.0 {
                store.add_strategy_sum(key, n_act, epoch, traverser_reach, &strat[..n_act]);
            }
        }

        {
            let deltas = &mut scratch.deltas_stack[depth];
            if deltas.len() < n_act {
                deltas.resize(n_act, 0.0);
            }
        }

        let mut node_util = 0.0;
        for a in 0..n_act {
            let action = scratch.actions_stack[depth][a];
            let next_reach = if UPDATE_TRAVERSER_AVG {
                traverser_reach * scratch.strat_stack[depth][a]
            } else {
                1.0
            };
            let next = game.apply_action(state, action);
            let u = traverse::<G, S, UPDATE_TRAVERSER_AVG>(
                game,
                store,
                &next,
                traverser,
                epoch,
                depth + 1,
                next_reach,
                rng,
                scratch,
            );
            scratch.deltas_stack[depth][a] = u;
            node_util += scratch.strat_stack[depth][a] * u;
        }

        let deltas = &mut scratch.deltas_stack[depth][..n_act];
        for d in deltas.iter_mut() {
            *d -= node_util;
        }
        store.add_regrets(key, n_act, epoch, deltas);
        node_util
    } else {
        let chosen_idx = {
            let strat = &mut scratch.strat_stack[depth];
            if strat.len() < n_act {
                strat.resize(n_act, 0.0);
            }
            store.current_strategy(key, n_act, epoch, &mut strat[..n_act]);
            if !UPDATE_TRAVERSER_AVG {
                store.add_strategy_sum(key, n_act, epoch, 1.0, &strat[..n_act]);
            }
            rng.sample_categorical(&strat[..n_act])
        };

        let action = scratch.actions_stack[depth][chosen_idx];
        let next = game.apply_action(state, action);
        traverse::<G, S, UPDATE_TRAVERSER_AVG>(
            game,
            store,
            &next,
            traverser,
            epoch,
            depth + 1,
            traverser_reach,
            rng,
            scratch,
        )
    }
}

#[cfg(test)]
mod tests {
    use game_store::HashTable;

    use super::*;
    use crate::kuhn::KuhnPoker;

    /// Single-player 2-step test game with a forced single-action root node (`n_act == 1`)
    /// followed by a 3-action decision node whose optimal action is index `2`.
    struct ForcedAndBanditGame;

    #[derive(Clone, Copy)]
    struct BanditState {
        step: u8,
        reward: f64,
    }

    impl Game for ForcedAndBanditGame {
        type State = BanditState;
        type Action = u8;

        fn num_players(&self) -> usize {
            1
        }

        fn max_actions(&self) -> usize {
            3
        }

        fn sample_initial_state(&self, _rng: &mut Xoshiro256PlusPlus) -> Self::State {
            BanditState {
                step: 0,
                reward: 0.0,
            }
        }

        fn is_terminal(&self, state: &Self::State) -> bool {
            state.step >= 2
        }

        fn terminal_utility(&self, state: &Self::State, _traverser: usize) -> f64 {
            state.reward
        }

        fn current_player(&self, _state: &Self::State) -> usize {
            0
        }

        fn info_key(&self, state: &Self::State, _player: usize) -> u64 {
            state.step as u64
        }

        fn legal_actions(&self, state: &Self::State, out: &mut Vec<Self::Action>) {
            if state.step == 0 {
                // Forced single action: must skip store allocation.
                out.push(0);
            } else {
                out.push(0);
                out.push(1);
                out.push(2);
            }
        }

        fn apply_action(&self, state: &Self::State, action: Self::Action) -> Self::State {
            if state.step == 0 {
                BanditState {
                    step: 1,
                    reward: 0.0,
                }
            } else {
                let reward = match action {
                    0 => -1.0,
                    1 => 0.5,
                    _ => 2.0,
                };
                BanditState { step: 2, reward }
            }
        }
    }

    #[test]
    fn single_traverser_updates_average_strategy_and_skips_forced_nodes() {
        let store = HashTable::with_max_rows(16, 16 * 6);
        let cfg = MccfrConfig {
            total_iterations: 20_000,
            num_epochs: 20,
            num_threads: 1,
            master_seed: 42,
            p_tag: 1,
            single_traverser: Some(0),
            ..MccfrConfig::default()
        };

        let stats = run_es_mccfr(&ForcedAndBanditGame, &store, &cfg, |_, _, _| {});
        assert_eq!(stats.iterations_done, 20_000);

        // Forced node (key 0) must NOT allocate a row in the store.
        assert!(!store.contains(0));
        assert!(store.contains(1));
        assert_eq!(store.stats().allocated_rows, 1);

        // Decision node (key 1) must have populated average strategy concentrated on action 2.
        let mut avg = [0.0; 3];
        assert!(store.average_strategy(1, 3, &mut avg));
        assert!(avg[2] > 0.99, "expected action 2 optimal, got {avg:?}");
    }

    #[test]
    fn time_limit_stops_run_early() {
        let store = HashTable::with_max_rows(64, 64 * 4);

        // Zero time limit stops immediately without executing iterations.
        let zero_cfg = MccfrConfig {
            total_iterations: 1_000_000,
            num_epochs: 200,
            num_threads: 1,
            time_limit_secs: Some(0.0),
            ..MccfrConfig::default()
        };
        let zero_stats = run_es_mccfr(&KuhnPoker, &store, &zero_cfg, |_, _, _| {});
        assert!(zero_stats.stopped_by_time_limit);
        assert_eq!(zero_stats.iterations_done, 0);

        // Tiny positive time limit stops well before 100M iterations.
        let short_cfg = MccfrConfig {
            total_iterations: 100_000_000,
            num_epochs: 200,
            num_threads: 2,
            time_limit_secs: Some(0.02),
            ..MccfrConfig::default()
        };
        let short_stats = run_es_mccfr(&KuhnPoker, &store, &short_cfg, |_, _, _| {});
        assert!(short_stats.stopped_by_time_limit);
        assert!(short_stats.iterations_done > 0);
        assert!(short_stats.iterations_done < short_cfg.total_iterations);
    }

    #[test]
    fn mid_epoch_resume_completes_remaining_iterations() {
        let store = HashTable::with_max_rows(64, 64 * 4);
        let cfg = MccfrConfig {
            total_iterations: 100_000,
            num_epochs: 10,
            num_threads: 1,
            master_seed: 99,
            p_tag: 2,
            start_iteration: 43_000,
            start_epoch: 5,
            ..MccfrConfig::default()
        };
        let stats = run_es_mccfr(&KuhnPoker, &store, &cfg, |_, _, _| {});
        assert_eq!(stats.iterations_done, 100_000);
        assert_eq!(stats.final_epoch, 10);
        assert!(!stats.stopped_by_time_limit);
    }
}
