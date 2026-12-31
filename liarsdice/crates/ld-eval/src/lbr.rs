//! Single-player External-Sampling MCCFR Learned Best Response (LBR) trainer and certifier.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use ld_abs::{
    encode_key, legal_actions, max_actions, A1Indexer, AbstractionLevel, ActionMode, FallbackPolicy,
};
use game_cfr::{build_capped_pool, clamp_solver_threads, fill_uniform};
use ld_core::{
    derive_seed, Action, BidId, CallModel, HandId, HandTable, Policy, ProbTable, PubState, Rules,
    Xoshiro256PlusPlus,
};
use ld_game::{encode_full_history_key, step_state, KeyMode, LiarsDiceState, Phase};
use game_store::{HashTable, InfoSetStore};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::selfplay::{evaluate_seat_crn_hit_aware, HitAwarePolicy, PlainPolicy};

/// Target per-seat exploitability bound (0.4 percentage points of loss probability).
pub const LBR_TARGET_GAIN_THRESHOLD: f64 = 0.004;

/// Hard-fail per-seat exploitability bound (1.0 percentage points of loss probability).
pub const LBR_HARD_GAIN_THRESHOLD: f64 = 0.010;

/// Mandatory disclaimer attached to every `LbrReport`.
pub const LBR_LOWER_BOUND_NOTE: &str = "Learned best response (LBR) trained in the configured abstraction is a lower bound on true exact exploitability.";

/// Upper bound on valid 1-based Linear-CFR epoch values (matches `ld-store`'s `SCALING_BIT`).
const MAX_EPOCH: u32 = (1u32 << 31) - 1;

/// Configuration for training and evaluating a Learned Best Response (LBR).
#[derive(Clone, Debug, PartialEq)]
pub struct LbrConfig {
    /// Infoset keying mode for the deviating seat (`KeyMode::A2Hash` for standard games,
    /// `KeyMode::FullHistoryHash` for tiny verification games).
    pub key_mode: KeyMode,
    /// Action mode for the deviating seat (typically `ActionMode::FullLegal`).
    pub deviator_action_mode: ActionMode,
    /// Action mode used when querying the frozen opponent policy.
    pub opponent_action_mode: ActionMode,
    /// Maximum number of single-player ES-MCCFR training iterations per seat.
    pub train_iterations: u64,
    /// Optional wall-clock training time limit per seat in seconds.
    pub time_limit_secs: Option<f64>,
    /// Number of 1-based Linear-CFR epochs (`1..=num_epochs`).
    pub num_epochs: u32,
    /// Number of paired CRN evaluation rounds per seat after training.
    pub eval_rounds: u64,
    /// Requested worker thread count (clamped strictly to `1..=21`).
    pub num_threads: usize,
    /// Master RNG seed (mixed with seat index for independent per-seat streams).
    pub master_seed: u64,
    /// Hash table bucket count (rounded up to a power of two by `HashTable::new`).
    pub hash_buckets: usize,
    /// Maximum arena rows allocated for the deviator `HashTable`.
    pub max_rows: usize,
    /// Maximum arena floats allocated for the deviator `HashTable`.
    pub capacity_floats: usize,
}

impl LbrConfig {
    /// Default configuration for standard Liar's Dice (`P = 4..8`) with A2 abstraction,
    /// `FullLegal` deviator actions, 4e6 paired evaluation rounds, and generous `HashTable` sizing.
    pub fn default_for_standard(p: u8, time_limit_secs: f64) -> Self {
        let (hash_buckets, max_rows, capacity_floats) = if p <= 5 {
            (1usize << 25, 16_000_000, 640_000_000)
        } else {
            (1usize << 26, 32_000_000, 1_200_000_000)
        };

        Self {
            key_mode: KeyMode::A2Hash,
            deviator_action_mode: ActionMode::FullLegal,
            opponent_action_mode: ActionMode::Abstract,
            train_iterations: 500_000_000,
            time_limit_secs: Some(time_limit_secs),
            num_epochs: 100,
            eval_rounds: 4_000_000,
            num_threads: 20,
            master_seed: 0x4C42_525F_5345_4544,
            hash_buckets,
            max_rows,
            capacity_floats,
        }
    }

    /// Convenience configuration for tiny verification games (Tiny T2/T3) using exact
    /// `KeyMode::FullHistoryHash` and `ActionMode::FullLegal`.
    pub fn default_for_tiny(train_iterations: u64, eval_rounds: u64) -> Self {
        Self {
            key_mode: KeyMode::FullHistoryHash,
            deviator_action_mode: ActionMode::FullLegal,
            opponent_action_mode: ActionMode::FullLegal,
            train_iterations,
            time_limit_secs: None,
            num_epochs: 100,
            eval_rounds,
            num_threads: 4,
            master_seed: 0x5433_4C42_525F_0001,
            hash_buckets: 1usize << 16,
            max_rows: 32_768,
            capacity_floats: 1_000_000,
        }
    }
}

/// Per-seat Learned Best Response training and paired CRN evaluation result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LbrSeatResult {
    pub seat: u8,
    pub baseline_loss: f64,
    pub lbr_loss: f64,
    /// `baseline_loss - lbr_loss` (positive means LBR loses LESS than baseline).
    pub gain: f64,
    pub gain_se: f64,
    pub gain_ci95: f64,
    /// Fraction of deviator decisions during evaluation that hit fallback (unvisited keys).
    pub deviator_fallback_rate: f64,
    pub train_iterations: u64,
    pub train_secs: f64,
    pub allocated_rows: usize,
    pub max_visits: u32,
}

/// Full multi-seat Learned Best Response certification report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LbrReport {
    pub p: u8,
    pub call_model: CallModel,
    pub seats: Vec<LbrSeatResult>,
    pub max_seat_gain: f64,
    pub nash_conv: f64,
    pub nash_conv_se: f64,
    pub passed_target_0_4pp: bool,
    pub passed_hard_1_0pp: bool,
    pub note: String,
}

/// Trained Learned Best Response policy for a single deviating seat backed by a `HashTable`.
#[derive(Clone)]
pub struct LbrPolicy {
    store: Arc<HashTable>,
    rules: Rules,
    hands: HandTable,
    key_mode: KeyMode,
    action_mode: ActionMode,
    a1_indexer: Option<A1Indexer>,
    fallback: FallbackPolicy,
    /// For `KeyMode::FullHistoryHash` on small games (`num_bids <= 12`), maps `PubState` to
    /// matching `bid_mask`s so `&dyn Policy` callers (such as `ld_exact::eval_seat_policy_against_exact`)
    /// resolve trained keys seamlessly without an explicit `bid_mask`.
    pub_to_masks: Option<HashMap<PubState, Vec<u16>>>,
}

impl LbrPolicy {
    /// Wraps a trained `HashTable` into an `LbrPolicy`.
    pub fn new(
        store: Arc<HashTable>,
        rules: Rules,
        key_mode: KeyMode,
        action_mode: ActionMode,
    ) -> Self {
        rules.validate();
        if key_mode == KeyMode::FullHistoryHash {
            assert!(
                rules.num_bids() <= 16,
                "KeyMode::FullHistoryHash requires rules.num_bids() <= 16, got {}",
                rules.num_bids()
            );
        }

        let hands = HandTable::new(rules.dice, rules.faces);
        let a1_indexer = if key_mode == KeyMode::A1Dense {
            Some(A1Indexer::new(&rules, hands.num_classes()))
        } else {
            None
        };
        let fallback = FallbackPolicy::new(ProbTable::for_rules(&rules), hands.clone());
        let pub_to_masks = if key_mode == KeyMode::FullHistoryHash && rules.num_bids() <= 12 {
            Some(build_pub_to_masks_map(&rules))
        } else {
            None
        };

        Self {
            store,
            rules,
            hands,
            key_mode,
            action_mode,
            a1_indexer,
            fallback,
            pub_to_masks,
        }
    }

    /// Underlying trained `HashTable`.
    #[inline]
    pub fn store(&self) -> &HashTable {
        &self.store
    }

    /// Rules this LBR policy was trained for.
    #[inline]
    pub const fn rules(&self) -> Rules {
        self.rules
    }

    /// Multiset hand table for `rules`.
    #[inline]
    pub fn hands(&self) -> &HandTable {
        &self.hands
    }

    /// Infoset key mode used by this LBR policy.
    #[inline]
    pub const fn key_mode(&self) -> KeyMode {
        self.key_mode
    }

    /// Action mode used during LBR training.
    #[inline]
    pub const fn action_mode(&self) -> ActionMode {
        self.action_mode
    }

    /// Resolves the `HashTable` key for `(pub_state, bid_mask, seat, hand)`.
    #[inline]
    fn resolve_key(
        &self,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
    ) -> Option<u64> {
        match self.key_mode {
            KeyMode::A1Dense => Some(
                self.a1_indexer
                    .as_ref()
                    .expect("A1Indexer initialized for A1Dense")
                    .slot_from_state(&self.rules, pub_state, seat, hand) as u64,
            ),
            KeyMode::A2Hash => Some(encode_key(
                &self.rules,
                pub_state,
                seat,
                hand,
                AbstractionLevel::A2,
            )),
            KeyMode::FullHistoryHash => {
                let role = pub_state.role_of(&self.rules, seat);
                if let Some(mask) = bid_mask {
                    return Some(encode_full_history_key(mask, role, hand));
                }
                let map = self.pub_to_masks.as_ref()?;
                let candidates = map.get(pub_state)?;
                if candidates.len() == 1 {
                    return Some(encode_full_history_key(candidates[0], role, hand));
                }
                // Pick the visited candidate mask with the highest visit count.
                let mut best_key: Option<u64> = None;
                let mut best_visits: u32 = 0;
                for &mask in candidates {
                    let k = encode_full_history_key(mask, role, hand);
                    if let Some(row_id) = self.store.get(k) {
                        let visits = self.store.arena().row_visits(row_id);
                        if best_key.is_none() || visits > best_visits {
                            best_key = Some(k);
                            best_visits = visits;
                        }
                    }
                }
                best_key
            }
        }
    }

    /// Writes action probabilities into `out_probs` and returns `true` if served from the trained
    /// `HashTable` (or a forced 1-action node), `false` if `FallbackPolicy` was used.
    pub fn action_probs_with_hit(
        &self,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool {
        self.action_probs_with_fallback(
            pub_state,
            bid_mask,
            seat,
            hand,
            actions,
            out_probs,
            &self.fallback,
        )
    }

    /// Writes action probabilities into `out_probs`, delegating to `fallback_policy` on unvisited
    /// keys and returning `true` on hit / `false` on fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn action_probs_with_fallback(
        &self,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
        fallback_policy: &dyn Policy,
    ) -> bool {
        let fb = PlainPolicy(fallback_policy);
        self.action_probs_with_hit_aware_fallback(
            pub_state, bid_mask, seat, hand, actions, out_probs, &fb,
        )
    }

    /// Writes action probabilities into `out_probs`, delegating to a `HitAwarePolicy` fallback
    /// (preserving `bid_mask` for `FullHistoryHash` opponents) on unvisited keys and returning
    /// `true` on hit / `false` on fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn action_probs_with_hit_aware_fallback<F: HitAwarePolicy + ?Sized>(
        &self,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
        fallback_policy: &F,
    ) -> bool {
        assert_eq!(
            actions.len(),
            out_probs.len(),
            "actions len ({}) != out_probs len ({})",
            actions.len(),
            out_probs.len()
        );
        assert!(!actions.is_empty(), "actions must not be empty");

        if actions.len() == 1 {
            out_probs[0] = 1.0;
            return true;
        }

        let train_actions = legal_actions(&self.rules, pub_state, seat, self.action_mode);
        let n_train = train_actions.len();
        if n_train == 1 {
            if let Some(idx) = actions.iter().position(|&a| a == train_actions[0]) {
                out_probs.fill(0.0);
                out_probs[idx] = 1.0;
                return true;
            }
            let _ = fallback_policy.query_probs(
                &self.rules,
                pub_state,
                bid_mask,
                seat,
                hand,
                actions,
                out_probs,
            );
            return false;
        }

        if let Some(key) = self.resolve_key(pub_state, bid_mask, seat, hand) {
            let mut buf = [0.0f64; 256];
            if self.store.average_strategy(key, n_train, &mut buf[..n_train]) {
                if actions == train_actions.as_slice() {
                    out_probs.copy_from_slice(&buf[..n_train]);
                    return true;
                }

                out_probs.fill(0.0);
                let mut sum = 0.0;
                for (i, &ta) in train_actions.iter().enumerate() {
                    let p = buf[i];
                    if p > 0.0 {
                        if let Some(j) = actions.iter().position(|&a| a == ta) {
                            out_probs[j] += p;
                            sum += p;
                        }
                    }
                }
                if sum > 0.0 && sum.is_finite() {
                    let inv = 1.0 / sum;
                    for p in out_probs.iter_mut() {
                        *p *= inv;
                    }
                    return true;
                }
            }
        }

        let _ = fallback_policy.query_probs(
            &self.rules,
            pub_state,
            bid_mask,
            seat,
            hand,
            actions,
            out_probs,
        );
        false
    }
}

impl Policy for LbrPolicy {
    #[inline]
    fn action_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) {
        debug_assert_eq!(*rules, self.rules);
        let _ = self.action_probs_with_hit(pub_state, None, seat, hand, actions, out_probs);
    }
}

impl HitAwarePolicy for LbrPolicy {
    #[inline]
    fn query_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool {
        debug_assert_eq!(*rules, self.rules);
        self.action_probs_with_hit(pub_state, bid_mask, seat, hand, actions, out_probs)
    }
}

struct LbrWithOpponentFallback<'a, O: HitAwarePolicy + ?Sized> {
    lbr: &'a LbrPolicy,
    opponent: &'a O,
}

impl<O: HitAwarePolicy + ?Sized> HitAwarePolicy for LbrWithOpponentFallback<'_, O> {
    #[inline]
    fn query_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool {
        debug_assert_eq!(*rules, self.lbr.rules);
        self.lbr.action_probs_with_hit_aware_fallback(
            pub_state,
            bid_mask,
            seat,
            hand,
            actions,
            out_probs,
            self.opponent,
        )
    }
}

fn build_pub_to_masks_map(rules: &Rules) -> HashMap<PubState, Vec<u16>> {
    let num_bids = rules.num_bids();
    let num_masks = 1usize << num_bids;
    let mut map: HashMap<PubState, Vec<u16>> = HashMap::with_capacity(num_masks);

    for mask_usize in 0..num_masks {
        let mask = mask_usize as u16;
        let mut pub_state = PubState::new_round();
        let mut rem = mask;
        let mut turn = 0usize;
        while rem != 0 {
            let b = rem.trailing_zeros() as u8;
            rem &= rem - 1;
            let bidder = (turn % rules.p as usize) as u8;
            pub_state = pub_state.apply_bid(rules, bidder, BidId(b));
            turn += 1;
        }
        map.entry(pub_state).or_default().push(mask);
    }
    map
}

#[inline]
fn encode_lbr_key(
    rules: &Rules,
    state: &LiarsDiceState,
    seat: u8,
    key_mode: KeyMode,
    a1_indexer: Option<&A1Indexer>,
) -> u64 {
    let hand = state.deal[seat as usize];
    match key_mode {
        KeyMode::A1Dense => a1_indexer
            .expect("A1Indexer initialized for A1Dense")
            .slot_from_state(rules, &state.pub_state, seat, hand) as u64,
        KeyMode::A2Hash => encode_key(rules, &state.pub_state, seat, hand, AbstractionLevel::A2),
        KeyMode::FullHistoryHash => {
            let role = state.pub_state.role_of(rules, seat);
            encode_full_history_key(state.bid_mask, role, hand)
        }
    }
}

/// Depth-indexed scratch buffers so single-player ES-MCCFR recursion performs zero heap allocations.
struct LbrScratch {
    strat_stack: Vec<[f64; 256]>,
    deltas_stack: Vec<[f64; 256]>,
}

impl LbrScratch {
    fn new(initial_depth: usize) -> Self {
        Self {
            strat_stack: vec![[0.0; 256]; initial_depth],
            deltas_stack: vec![[0.0; 256]; initial_depth],
        }
    }

    #[inline]
    fn ensure_depth(&mut self, depth: usize) {
        while self.strat_stack.len() <= depth {
            self.strat_stack.push([0.0; 256]);
            self.deltas_stack.push([0.0; 256]);
        }
    }
}

struct LbrTraverseCtx<'a, O: HitAwarePolicy + ?Sized> {
    rules: &'a Rules,
    hands: &'a HandTable,
    deviator_seat: u8,
    opponent: &'a O,
    store: &'a HashTable,
    key_mode: KeyMode,
    deviator_action_mode: ActionMode,
    opponent_action_mode: ActionMode,
    a1_indexer: Option<&'a A1Indexer>,
    row_headroom: usize,
    float_headroom: usize,
    max_load_rows: usize,
}

#[inline]
fn get_or_try_alloc_row<O: HitAwarePolicy + ?Sized>(
    ctx: &LbrTraverseCtx<'_, O>,
    key: u64,
    n_act: usize,
    epoch: u32,
) -> Option<u32> {
    if let Some(row_id) = ctx.store.get(key) {
        return Some(row_id);
    }
    let arena = ctx.store.arena();
    let alloc_rows = arena.allocated_rows();
    let floats_used = arena.floats_used();
    let row_floats = 2usize.saturating_mul(n_act);
    let can_alloc = alloc_rows.saturating_add(ctx.row_headroom) < arena.max_rows()
        && alloc_rows < ctx.max_load_rows
        && floats_used
            .saturating_add(row_floats)
            .saturating_add(ctx.float_headroom)
            <= arena.floats_capacity();
    if can_alloc {
        Some(ctx.store.get_or_alloc(key, n_act, epoch))
    } else {
        None
    }
}

fn traverse_lbr<O: HitAwarePolicy + ?Sized>(
    ctx: &LbrTraverseCtx<'_, O>,
    state: &LiarsDiceState,
    epoch: u32,
    depth: usize,
    deviator_reach: f64,
    rng: &mut Xoshiro256PlusPlus,
    scratch: &mut LbrScratch,
) -> f64 {
    if let Phase::Terminal { loser, .. } = state.phase {
        return if loser == ctx.deviator_seat { -1.0 } else { 0.0 };
    }

    scratch.ensure_depth(depth);
    let seat = state.current_seat(ctx.rules);

    if seat == ctx.deviator_seat {
        let actions = legal_actions(ctx.rules, &state.pub_state, seat, ctx.deviator_action_mode);
        let n_act = actions.len();
        if n_act == 1 {
            let next = step_state(state, ctx.rules, ctx.hands, actions[0]);
            return traverse_lbr(ctx, &next, epoch, depth + 1, deviator_reach, rng, scratch);
        }

        let key = encode_lbr_key(ctx.rules, state, seat, ctx.key_mode, ctx.a1_indexer);
        let row_opt = get_or_try_alloc_row(ctx, key, n_act, epoch);
        let arena = ctx.store.arena();

        if let Some(row_id) = row_opt {
            arena.current_strategy(row_id, epoch, &mut scratch.strat_stack[depth][..n_act]);
            if deviator_reach > 0.0 {
                arena.add_strategy_sum(
                    row_id,
                    epoch,
                    deviator_reach,
                    &scratch.strat_stack[depth][..n_act],
                );
            }
        } else {
            fill_uniform(&mut scratch.strat_stack[depth][..n_act]);
        }

        let mut node_util = 0.0;
        for a in 0..n_act {
            let prob_a = scratch.strat_stack[depth][a];
            let next = step_state(state, ctx.rules, ctx.hands, actions[a]);
            let u = traverse_lbr(
                ctx,
                &next,
                epoch,
                depth + 1,
                deviator_reach * prob_a,
                rng,
                scratch,
            );
            scratch.deltas_stack[depth][a] = u;
            node_util += prob_a * u;
        }

        if let Some(row_id) = row_opt {
            let deltas = &mut scratch.deltas_stack[depth][..n_act];
            for d in deltas.iter_mut() {
                *d -= node_util;
            }
            arena.add_regrets(row_id, epoch, deltas);
        }

        node_util
    } else {
        let actions = legal_actions(ctx.rules, &state.pub_state, seat, ctx.opponent_action_mode);
        let n_act = actions.len();
        if n_act == 1 {
            let next = step_state(state, ctx.rules, ctx.hands, actions[0]);
            return traverse_lbr(ctx, &next, epoch, depth + 1, deviator_reach, rng, scratch);
        }

        let chosen_idx = {
            let strat = &mut scratch.strat_stack[depth][..n_act];
            let _ = ctx.opponent.query_probs(
                ctx.rules,
                &state.pub_state,
                Some(state.bid_mask),
                seat,
                state.deal[seat as usize],
                actions.as_slice(),
                strat,
            );
            rng.sample_categorical(strat)
        };
        let next = step_state(state, ctx.rules, ctx.hands, actions[chosen_idx]);
        traverse_lbr(ctx, &next, epoch, depth + 1, deviator_reach, rng, scratch)
    }
}

fn choose_lbr_wave_size(
    remaining_iters: u64,
    num_threads: usize,
    executed: u64,
    last_wave: u64,
    elapsed_secs: f64,
    time_limit_secs: f64,
    num_epochs: u32,
) -> u64 {
    let min_batch = (num_threads as u64).max(1);
    if remaining_iters <= min_batch {
        return remaining_iters;
    }
    if executed == 0 || elapsed_secs <= 1e-6 {
        return (min_batch * 32).min(remaining_iters);
    }

    let remaining_secs = (time_limit_secs - elapsed_secs).max(0.0);
    let epoch_slice = (time_limit_secs / (num_epochs.max(1) as f64)).clamp(0.01, 1.5);
    let target_secs = epoch_slice.min((remaining_secs * 0.25).clamp(0.01, 1.5));

    let throughput = (executed as f64) / elapsed_secs;
    let est = (throughput * target_secs).round().max(min_batch as f64) as u64;
    let growth_cap = if last_wave > 0 {
        last_wave.saturating_mul(4).max(min_batch * 32)
    } else {
        min_batch * 32
    };
    let raw = est.min(growth_cap).max(min_batch);
    if raw >= remaining_iters {
        remaining_iters
    } else {
        ((raw / min_batch).max(1) * min_batch).min(remaining_iters)
    }
}

/// Trains a single-seat Learned Best Response against `P - 1` frozen copies of a `HitAwarePolicy`
/// `opponent` (supporting `BlueprintPolicy` with `KeyMode::FullHistoryHash` via `bid_mask`) and
/// evaluates it via paired CRN.
///
/// Returns `(LbrPolicy, LbrSeatResult)` so callers and verification tests can also evaluate the
/// returned `LbrPolicy` directly via `ld_exact::eval_seat_policy_against_exact`.
pub fn train_lbr_seat_hit_aware<O: HitAwarePolicy + ?Sized>(
    rules: &Rules,
    deviator_seat: u8,
    opponent: &O,
    cfg: &LbrConfig,
) -> (LbrPolicy, LbrSeatResult) {
    rules.validate();
    assert!(
        deviator_seat < rules.p,
        "deviator_seat ({deviator_seat}) must be < rules.p ({})",
        rules.p
    );
    assert!(
        cfg.num_epochs >= 1 && cfg.num_epochs <= MAX_EPOCH,
        "num_epochs ({}) must be in 1..={MAX_EPOCH}",
        cfg.num_epochs
    );
    if cfg.key_mode == KeyMode::FullHistoryHash {
        assert!(
            rules.num_bids() <= 16,
            "KeyMode::FullHistoryHash requires rules.num_bids() <= 16, got {}",
            rules.num_bids()
        );
    }

    let hands = HandTable::new(rules.dice, rules.faces);
    let a1_indexer = if cfg.key_mode == KeyMode::A1Dense {
        Some(A1Indexer::new(rules, hands.num_classes()))
    } else {
        None
    };

    let store = Arc::new(HashTable::new(
        cfg.hash_buckets,
        cfg.max_rows,
        cfg.capacity_floats,
    ));

    let threads = clamp_solver_threads(cfg.num_threads);
    let max_n_act = max_actions(rules, cfg.deviator_action_mode);
    let max_row_floats = 2usize.saturating_mul(max_n_act);
    let row_headroom = if threads > 1 { threads.max(64) } else { 0 };
    let float_headroom = if threads > 1 {
        threads.saturating_mul(max_row_floats)
    } else {
        0
    };
    let num_buckets = store.num_buckets();
    let three_quarters = (num_buckets / 2).saturating_add(num_buckets / 4);
    let max_load_rows = three_quarters.min(num_buckets.saturating_sub(row_headroom));

    let ctx = LbrTraverseCtx {
        rules,
        hands: &hands,
        deviator_seat,
        opponent,
        store: &store,
        key_mode: cfg.key_mode,
        deviator_action_mode: cfg.deviator_action_mode,
        opponent_action_mode: cfg.opponent_action_mode,
        a1_indexer: a1_indexer.as_ref(),
        row_headroom,
        float_headroom,
        max_load_rows,
    };

    let train_seed = derive_seed(cfg.master_seed, rules.p, deviator_seat as u32, 0x4C42_5201);
    let eval_seed = derive_seed(cfg.master_seed, rules.p, deviator_seat as u32, 0x4C42_5202);

    let start_time = Instant::now();
    let mut iterations_done = 0u64;

    let skip_train = cfg.train_iterations == 0
        || cfg.time_limit_secs.is_some_and(|limit| limit <= 0.0);

    if !skip_train {
        let pool = if threads > 1 {
            Some(build_capped_pool(threads).expect("failed to build capped Rayon pool"))
        } else {
            None
        };

        let mut worker_rngs: Vec<Xoshiro256PlusPlus> = (0..threads)
            .map(|w| Xoshiro256PlusPlus::from_derived(train_seed, rules.p, w as u32, 1))
            .collect();
        let mut single_scratch = if pool.is_none() {
            Some(LbrScratch::new(32))
        } else {
            None
        };

        let run_wave = |wave_len: u64,
                        epoch: u32,
                        worker_rngs: &mut [Xoshiro256PlusPlus],
                        single_scratch: Option<&mut LbrScratch>| {
            if wave_len == 0 {
                return;
            }
            if let Some(ref pool) = pool {
                let n_workers = worker_rngs.len() as u64;
                pool.install(|| {
                    worker_rngs
                        .par_iter_mut()
                        .enumerate()
                        .for_each_init(
                            || LbrScratch::new(32),
                            |scratch, (w_idx, rng)| {
                                let w = w_idx as u64;
                                let w_start =
                                    ((w as u128 * wave_len as u128) / n_workers as u128) as u64;
                                let w_end = (((w + 1) as u128 * wave_len as u128)
                                    / n_workers as u128)
                                    as u64;
                                for _ in w_start..w_end {
                                    let deal = ctx.hands.deal_all(ctx.rules.p as usize, rng);
                                    let root = LiarsDiceState::new_round(deal);
                                    let _ = traverse_lbr(&ctx, &root, epoch, 0, 1.0, rng, scratch);
                                }
                            },
                        );
                });
            } else {
                let scratch = single_scratch.expect("single-thread scratch initialized");
                let rng = &mut worker_rngs[0];
                for _ in 0..wave_len {
                    let deal = ctx.hands.deal_all(ctx.rules.p as usize, rng);
                    let root = LiarsDiceState::new_round(deal);
                    let _ = traverse_lbr(&ctx, &root, epoch, 0, 1.0, rng, scratch);
                }
            }
        };

        if let Some(limit) = cfg.time_limit_secs {
            let mut cur_epoch = 1u32;
            let mut last_wave = 0u64;
            while iterations_done < cfg.train_iterations {
                let elapsed = start_time.elapsed().as_secs_f64();
                if elapsed >= limit {
                    break;
                }
                let iter_epoch = (((iterations_done as u128 * cfg.num_epochs as u128)
                    / (cfg.train_iterations as u128)) as u32
                    + 1)
                .clamp(1, cfg.num_epochs);
                let time_epoch = (((elapsed / limit) * (cfg.num_epochs as f64)).floor() as u32 + 1)
                    .clamp(1, cfg.num_epochs);
                cur_epoch = cur_epoch.max(iter_epoch).max(time_epoch).min(cfg.num_epochs);

                let remaining = cfg.train_iterations - iterations_done;
                let wave_len = choose_lbr_wave_size(
                    remaining,
                    threads,
                    iterations_done,
                    last_wave,
                    elapsed,
                    limit,
                    cfg.num_epochs,
                );
                run_wave(wave_len, cur_epoch, &mut worker_rngs, single_scratch.as_mut());
                iterations_done += wave_len;
                last_wave = wave_len;
            }
        } else {
            for epoch in 1..=cfg.num_epochs {
                let e = epoch as u128;
                let total = cfg.train_iterations as u128;
                let epochs = cfg.num_epochs as u128;
                let start = ((e - 1) * total / epochs) as u64;
                let end = (e * total / epochs) as u64;
                let wave_len = end - start;
                if wave_len == 0 {
                    continue;
                }
                for (w_idx, rng) in worker_rngs.iter_mut().enumerate() {
                    *rng = Xoshiro256PlusPlus::from_derived(train_seed, rules.p, w_idx as u32, epoch);
                }
                run_wave(wave_len, epoch, &mut worker_rngs, single_scratch.as_mut());
                iterations_done += wave_len;
            }
        }
    }

    let train_secs = start_time.elapsed().as_secs_f64();
    let store_stats = store.stats();

    let lbr_policy = LbrPolicy::new(
        Arc::clone(&store),
        *rules,
        cfg.key_mode,
        cfg.deviator_action_mode,
    );

    let eval_lbr = LbrWithOpponentFallback {
        lbr: &lbr_policy,
        opponent,
    };
    let cmp = evaluate_seat_crn_hit_aware(
        rules,
        deviator_seat as usize,
        &opponent,
        cfg.opponent_action_mode,
        &eval_lbr,
        cfg.deviator_action_mode,
        cfg.eval_rounds,
        cfg.num_threads,
        eval_seed,
    );

    let result = LbrSeatResult {
        seat: deviator_seat,
        baseline_loss: cmp.baseline_loss,
        lbr_loss: cmp.candidate_loss,
        gain: cmp.gain,
        gain_se: cmp.gain_se,
        gain_ci95: cmp.gain_ci95,
        deviator_fallback_rate: cmp.candidate_fallback_rate,
        train_iterations: iterations_done,
        train_secs,
        allocated_rows: store_stats.allocated_rows,
        max_visits: store_stats.max_visits,
    };

    (lbr_policy, result)
}

/// Trains a single-seat Learned Best Response against `P - 1` frozen copies of `opponent` and
/// evaluates it via paired CRN.
///
/// Delegates to `train_lbr_seat_hit_aware` via `PlainPolicy`. For `BlueprintPolicy` opponents
/// with `KeyMode::FullHistoryHash`, call `train_lbr_seat_hit_aware` directly.
pub fn train_lbr_seat(
    rules: &Rules,
    deviator_seat: u8,
    opponent: &dyn Policy,
    cfg: &LbrConfig,
) -> (LbrPolicy, LbrSeatResult) {
    let opp = PlainPolicy(opponent);
    train_lbr_seat_hit_aware(rules, deviator_seat, &opp, cfg)
}

/// Runs Learned Best Response certification across all seats `0..P` against a `HitAwarePolicy`
/// `opponent` (supporting `BlueprintPolicy` with `KeyMode::FullHistoryHash`).
pub fn certify_policy_lbr_hit_aware<O: HitAwarePolicy + ?Sized>(
    rules: &Rules,
    opponent: &O,
    cfg: &LbrConfig,
) -> LbrReport {
    rules.validate();
    let p = rules.p as usize;
    let mut seats = Vec::with_capacity(p);
    let mut max_seat_gain = f64::NEG_INFINITY;
    let mut nash_conv = 0.0;
    let mut nash_conv_var = 0.0;

    for seat in 0..rules.p {
        let (_policy, seat_res) = train_lbr_seat_hit_aware(rules, seat, opponent, cfg);
        if seat_res.gain > max_seat_gain {
            max_seat_gain = seat_res.gain;
        }
        nash_conv += seat_res.gain;
        nash_conv_var += seat_res.gain_se * seat_res.gain_se;
        seats.push(seat_res);
    }

    if seats.is_empty() {
        max_seat_gain = 0.0;
    }

    LbrReport {
        p: rules.p,
        call_model: rules.call_model,
        seats,
        max_seat_gain,
        nash_conv,
        nash_conv_se: nash_conv_var.sqrt(),
        passed_target_0_4pp: max_seat_gain <= LBR_TARGET_GAIN_THRESHOLD,
        passed_hard_1_0pp: max_seat_gain <= LBR_HARD_GAIN_THRESHOLD,
        note: LBR_LOWER_BOUND_NOTE.to_string(),
    }
}

/// Runs Learned Best Response certification across all seats `0..P` against `opponent`.
///
/// Delegates to `certify_policy_lbr_hit_aware` via `PlainPolicy`. For `BlueprintPolicy` opponents
/// with `KeyMode::FullHistoryHash`, call `certify_policy_lbr_hit_aware` directly.
pub fn certify_policy_lbr(rules: &Rules, opponent: &dyn Policy, cfg: &LbrConfig) -> LbrReport {
    let opp = PlainPolicy(opponent);
    certify_policy_lbr_hit_aware(rules, &opp, cfg)
}
