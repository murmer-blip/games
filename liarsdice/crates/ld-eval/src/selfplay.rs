//! Parallel self-play simulation, telemetry aggregation, and paired CRN evaluation.

use ld_abs::{legal_actions, ActionMode};
use game_cfr::{build_capped_pool, clamp_solver_threads};
use ld_core::{
    total_match_count, Action, BidId, CallModel, HandId, HandTable, Policy, PubState, Rules,
    WildState, Xoshiro256PlusPlus,
};
use ld_game::{step_state, BlueprintPolicy, LiarsDiceState, Phase, StoreRef};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Exact two-sided 95% normal quantile (`Phi^{-1}(0.975)`).
pub const Z_95: f64 = 1.959_963_984_540_054;

/// Policy extension supporting hit/fallback reporting and optional exact `bid_mask`
/// (used by `BlueprintPolicy` and `LbrPolicy` for zero-contention fallback tracking).
pub trait HitAwarePolicy: Sync {
    /// Writes a probability distribution over `actions` into `out_probs` and returns
    /// `true` if served without fallback (or forced 1-action node), `false` on fallback.
    #[allow(clippy::too_many_arguments)]
    fn query_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool;
}

/// Adapter wrapping any generic `&dyn Policy` as a `HitAwarePolicy` (always reports `hit = true`).
#[derive(Copy, Clone)]
pub struct PlainPolicy<'a>(pub &'a dyn Policy);

impl HitAwarePolicy for PlainPolicy<'_> {
    #[inline]
    fn query_probs(
        &self,
        rules: &Rules,
        pub_state: &PubState,
        _bid_mask: Option<u16>,
        seat: u8,
        hand: HandId,
        actions: &[Action],
        out_probs: &mut [f64],
    ) -> bool {
        self.0
            .action_probs(rules, pub_state, seat, hand, actions, out_probs);
        true
    }
}

impl<B: StoreRef> HitAwarePolicy for BlueprintPolicy<B> {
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
        debug_assert_eq!(*rules, self.rules());
        self.action_probs_with_hit(pub_state, bid_mask, seat, hand, actions, out_probs)
    }
}

/// Summary statistics from a parallel self-play simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfPlayStats {
    pub p: u8,
    pub call_model: CallModel,
    pub rounds: u64,
    pub seat_losses: Vec<f64>,
    pub seat_loss_se: Vec<f64>,
    pub seat_loss_ci95: Vec<f64>,
    pub mean_bids_per_round: f64,
    /// Indexed `0..p` where index `k` (`k >= 1`) is the fraction of rounds ended by a call
    /// from clockwise role `k` (`sum_{k=1..p-1} == 1.0`; index `0` is `0.0`).
    pub call_rate_by_role: Vec<f64>,
    /// Fraction of rounds ended by an out-of-turn call (`sum_{k=2..p-1} call_rate_by_role[k]`).
    pub oot_call_rate: f64,
    /// Fraction of rounds in which wilds were broken (a committed bid on face 1 occurred).
    pub wild_break_rate: f64,
    /// Fraction of all committed bids whose actual matching count on the dealt dice was `< freq`.
    pub all_bids_false_rate: f64,
    /// Fraction of terminal called bids that were false (i.e., guesser lost).
    pub called_bid_false_rate: f64,
    /// Distribution of terminal standing bid frequencies `(freq, fraction_of_rounds)`.
    pub final_bid_freq_dist: Vec<(u8, f64)>,
    /// Fraction of policy decisions that hit fallback (`0.0` for generic `Policy`).
    pub fallback_decision_rate: f64,
}

/// Single bucket in the empirical call-curve telemetry table.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CallCurveEntry {
    pub count: u64,
    /// Sum of exact policy `P(Call)` across all `count` visited decision nodes.
    pub call_prob_sum: f64,
}

impl CallCurveEntry {
    #[inline]
    pub fn call_prob(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.call_prob_sum / (self.count as f64)
        }
    }

    #[inline]
    fn merge_from(&mut self, other: &Self) {
        self.count += other.count;
        self.call_prob_sum += other.call_prob_sum;
    }
}

/// Single bucket in the empirical raise telemetry table.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaiseEntry {
    pub count: u64,
    pub same_face: u64,
    pub switch_face: u64,
    pub jump0: u64,
    pub jump1: u64,
    pub jump2: u64,
    pub jump3plus: u64,
    /// Raises to face `1` from `WildState::Wild` (breaking wilds).
    pub ones_break: u64,
    /// All raises to face `1` (from either `WildState::Wild` or `WildState::Pure`).
    pub ones_bid: u64,
}

impl RaiseEntry {
    #[inline]
    fn merge_from(&mut self, other: &Self) {
        self.count += other.count;
        self.same_face += other.same_face;
        self.switch_face += other.switch_face;
        self.jump0 += other.jump0;
        self.jump1 += other.jump1;
        self.jump2 += other.jump2;
        self.jump3plus += other.jump3plus;
        self.ones_break += other.ones_break;
        self.ones_bid += other.ones_bid;
    }
}

/// Aggregated empirical call-curve and raise tables collected during a single self-play pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TelemetryTables {
    pub rules: Rules,
    /// Flat call-curve buckets indexed by `(bid_id, own_support, sup, wild_idx, role_idx)`.
    pub(crate) call_curve: Vec<CallCurveEntry>,
    /// Flat raise buckets indexed by `(freq_idx, wild_idx, own_support)`.
    pub(crate) raises: Vec<RaiseEntry>,
}

impl TelemetryTables {
    /// Creates an empty zero-initialized telemetry accumulator for `rules`.
    pub fn new(rules: Rules) -> Self {
        rules.validate();
        let num_bids = rules.num_bids();
        let num_own = rules.dice as usize + 1;
        let num_sup = 3usize;
        let num_wild = 2usize;
        let num_roles = (rules.p as usize).saturating_sub(1);
        let call_len = num_bids * num_own * num_sup * num_wild * num_roles;

        let num_freqs = (rules.max_freq() - rules.open_min) as usize + 1;
        let raise_len = num_freqs * num_wild * num_own;

        Self {
            rules,
            call_curve: vec![CallCurveEntry::default(); call_len],
            raises: vec![RaiseEntry::default(); raise_len],
        }
    }

    #[inline]
    fn call_index(
        &self,
        standing: BidId,
        own_support: u8,
        sup: u8,
        wild: WildState,
        role: u8,
    ) -> usize {
        let num_own = self.rules.dice as usize + 1;
        let num_sup = 3usize;
        let num_wild = 2usize;
        let num_roles = (self.rules.p as usize) - 1;
        let wild_idx = usize::from(wild == WildState::Wild);
        let role_idx = (role as usize) - 1;
        ((((standing.0 as usize) * num_own + own_support as usize) * num_sup + sup as usize)
            * num_wild
            + wild_idx)
            * num_roles
            + role_idx
    }

    #[inline]
    fn raise_index(&self, freq: u8, wild: WildState, own_support: u8) -> usize {
        let num_own = self.rules.dice as usize + 1;
        let num_wild = 2usize;
        let freq_idx = (freq - self.rules.open_min) as usize;
        let wild_idx = usize::from(wild == WildState::Wild);
        (freq_idx * num_wild + wild_idx) * num_own + (own_support as usize)
    }

    #[inline]
    fn record_call_decision(
        &mut self,
        standing: BidId,
        own_support: u8,
        sup: u8,
        wild: WildState,
        role: u8,
        call_prob: f64,
    ) {
        let idx = self.call_index(standing, own_support, sup.min(2), wild, role);
        let entry = &mut self.call_curve[idx];
        entry.count += 1;
        entry.call_prob_sum += call_prob;
    }

    #[inline]
    fn record_raise(
        &mut self,
        standing: BidId,
        wild: WildState,
        own_support: u8,
        raise_bid: BidId,
    ) {
        let standing_freq = self.rules.bid_freq(standing);
        let standing_rank = self.rules.bid_rank(standing);
        let raise_freq = self.rules.bid_freq(raise_bid);
        let raise_rank = self.rules.bid_rank(raise_bid);

        let idx = self.raise_index(standing_freq, wild, own_support);
        let entry = &mut self.raises[idx];
        entry.count += 1;
        if raise_rank == standing_rank {
            entry.same_face += 1;
        } else {
            entry.switch_face += 1;
        }
        match raise_freq.saturating_sub(standing_freq) {
            0 => entry.jump0 += 1,
            1 => entry.jump1 += 1,
            2 => entry.jump2 += 1,
            _ => entry.jump3plus += 1,
        }
        if self.rules.is_ones_bid(raise_bid) {
            entry.ones_bid += 1;
            if wild == WildState::Wild {
                entry.ones_break += 1;
            }
        }
    }

    /// Merges another `TelemetryTables` (for the same `Rules`) into `self`.
    pub fn merge_from(&mut self, other: &Self) {
        assert_eq!(self.rules, other.rules, "cannot merge telemetry for different rules");
        for (dst, src) in self.call_curve.iter_mut().zip(&other.call_curve) {
            dst.merge_from(src);
        }
        for (dst, src) in self.raises.iter_mut().zip(&other.raises) {
            dst.merge_from(src);
        }
    }

    /// Iterates over all non-empty call-curve rows in deterministic order:
    /// `(freq, face_label, own_support, sup, wild_state, role, entry)`.
    pub fn iter_call_curve(
        &self,
    ) -> impl Iterator<Item = (u8, u8, u8, u8, WildState, u8, CallCurveEntry)> + '_ {
        let rules = self.rules;
        let num_bids = rules.num_bids();
        let num_own = rules.dice as usize + 1;
        let num_roles = (rules.p as usize) - 1;

        (0..num_bids).flat_map(move |b| {
            let bid = BidId(b as u8);
            let freq = rules.bid_freq(bid);
            let face = rules.face_label(rules.bid_rank(bid));
            (0..num_own).flat_map(move |own| {
                (0u8..3).flat_map(move |sup| {
                    [WildState::Pure, WildState::Wild]
                        .into_iter()
                        .flat_map(move |wild| {
                            (0..num_roles).filter_map(move |r_idx| {
                                let role = (r_idx + 1) as u8;
                                let idx = self.call_index(bid, own as u8, sup, wild, role);
                                let entry = self.call_curve[idx];
                                if entry.count > 0 {
                                    Some((freq, face, own as u8, sup, wild, role, entry))
                                } else {
                                    None
                                }
                            })
                        })
                })
            })
        })
    }

    /// Iterates over all non-empty raise rows in deterministic order:
    /// `(freq, wild_state, own_support, role=1, entry)`.
    pub fn iter_raises(&self) -> impl Iterator<Item = (u8, WildState, u8, u8, RaiseEntry)> + '_ {
        let rules = self.rules;
        let num_own = rules.dice as usize + 1;
        let open_min = rules.open_min;
        let max_freq = rules.max_freq();

        (open_min..=max_freq).flat_map(move |freq| {
            [WildState::Pure, WildState::Wild]
                .into_iter()
                .flat_map(move |wild| {
                    (0..num_own).filter_map(move |own| {
                        let idx = self.raise_index(freq, wild, own as u8);
                        let entry = self.raises[idx];
                        if entry.count > 0 {
                            Some((freq, wild, own as u8, 1u8, entry))
                        } else {
                            None
                        }
                    })
                })
        })
    }
}

/// Paired Common-Random-Numbers (CRN) comparison for a single deviating seat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrnComparison {
    pub rounds: u64,
    pub baseline_loss: f64,
    pub candidate_loss: f64,
    /// `baseline_loss - candidate_loss` (positive means candidate loses LESS than baseline).
    pub gain: f64,
    pub gain_se: f64,
    pub gain_ci95: f64,
    pub candidate_fallback_rate: f64,
}

/// Seat-averaged paired CRN evaluation of one `candidate` against `P - 1` copies of `field`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AllSeatsCrnResult {
    pub p: u8,
    pub call_model: CallModel,
    pub rounds_per_seat: Vec<u64>,
    pub total_rounds: u64,
    pub seat_comparisons: Vec<CrnComparison>,
    pub baseline_seat_losses: Vec<f64>,
    pub candidate_seat_losses: Vec<f64>,
    pub mean_baseline_loss: f64,
    pub mean_candidate_loss: f64,
    /// `mean_candidate_loss - 1.0 / P` (positive means candidate loses MORE than uniform `1/P`).
    pub ev_loss_vs_uniform: f64,
    /// `mean_baseline_loss - mean_candidate_loss` (positive means candidate loses LESS than field).
    pub mean_gain: f64,
    /// Standard error of `mean_candidate_loss` (and `ev_loss_vs_uniform`).
    pub se: f64,
    /// Paired CRN standard error of `mean_gain` (`0.0` bit-for-bit when `candidate == field`).
    pub gain_se: f64,
    pub gain_ci95: f64,
    pub candidate_fallback_rate: f64,
}

#[derive(Clone)]
struct SelfPlayAccum {
    rounds: u64,
    seat_losses: [u64; 8],
    calls_by_role: [u64; 8],
    total_committed_bids: u64,
    total_false_bids: u64,
    called_false_bids: u64,
    wild_breaks: u64,
    final_freq_counts: Vec<u64>,
    total_decisions: u64,
    fallback_decisions: u64,
    telemetry: Option<TelemetryTables>,
}

impl SelfPlayAccum {
    fn new(rules: &Rules, collect_telemetry: bool) -> Self {
        let num_freqs = (rules.max_freq() - rules.open_min) as usize + 1;
        Self {
            rounds: 0,
            seat_losses: [0; 8],
            calls_by_role: [0; 8],
            total_committed_bids: 0,
            total_false_bids: 0,
            called_false_bids: 0,
            wild_breaks: 0,
            final_freq_counts: vec![0; num_freqs],
            total_decisions: 0,
            fallback_decisions: 0,
            telemetry: if collect_telemetry {
                Some(TelemetryTables::new(*rules))
            } else {
                None
            },
        }
    }

    fn merge_from(&mut self, other: &Self) {
        self.rounds += other.rounds;
        for s in 0..8 {
            self.seat_losses[s] += other.seat_losses[s];
            self.calls_by_role[s] += other.calls_by_role[s];
        }
        self.total_committed_bids += other.total_committed_bids;
        self.total_false_bids += other.total_false_bids;
        self.called_false_bids += other.called_false_bids;
        self.wild_breaks += other.wild_breaks;
        for (dst, &src) in self
            .final_freq_counts
            .iter_mut()
            .zip(&other.final_freq_counts)
        {
            *dst += src;
        }
        self.total_decisions += other.total_decisions;
        self.fallback_decisions += other.fallback_decisions;
        if let (Some(dst_tel), Some(src_tel)) = (&mut self.telemetry, &other.telemetry) {
            dst_tel.merge_from(src_tel);
        }
    }

    fn into_stats(self, rules: &Rules) -> (SelfPlayStats, Option<TelemetryTables>) {
        let p = rules.p as usize;
        if self.rounds == 0 {
            let stats = SelfPlayStats {
                p: rules.p,
                call_model: rules.call_model,
                rounds: 0,
                seat_losses: vec![0.0; p],
                seat_loss_se: vec![0.0; p],
                seat_loss_ci95: vec![0.0; p],
                mean_bids_per_round: 0.0,
                call_rate_by_role: vec![0.0; p],
                oot_call_rate: 0.0,
                wild_break_rate: 0.0,
                all_bids_false_rate: 0.0,
                called_bid_false_rate: 0.0,
                final_bid_freq_dist: Vec::new(),
                fallback_decision_rate: 0.0,
            };
            return (stats, self.telemetry);
        }

        let n = self.rounds as f64;
        let mut seat_losses = Vec::with_capacity(p);
        let mut seat_loss_se = Vec::with_capacity(p);
        let mut seat_loss_ci95 = Vec::with_capacity(p);
        for s in 0..p {
            let rate = (self.seat_losses[s] as f64) / n;
            let se = if self.rounds > 1 {
                ((rate * (1.0 - rate)).max(0.0) / ((self.rounds - 1) as f64)).sqrt()
            } else {
                0.0
            };
            seat_losses.push(rate);
            seat_loss_se.push(se);
            seat_loss_ci95.push(Z_95 * se);
        }

        let mut call_rate_by_role = vec![0.0; p];
        let mut oot_call_rate = 0.0;
        for (k, slot) in call_rate_by_role.iter_mut().enumerate().take(p).skip(1) {
            let r = (self.calls_by_role[k] as f64) / n;
            *slot = r;
            if k >= 2 {
                oot_call_rate += r;
            }
        }

        let mut final_bid_freq_dist = Vec::with_capacity(self.final_freq_counts.len());
        for (idx, &cnt) in self.final_freq_counts.iter().enumerate() {
            if cnt > 0 {
                final_bid_freq_dist.push((rules.open_min + idx as u8, (cnt as f64) / n));
            }
        }

        let all_bids_false_rate = if self.total_committed_bids > 0 {
            (self.total_false_bids as f64) / (self.total_committed_bids as f64)
        } else {
            0.0
        };
        let fallback_decision_rate = if self.total_decisions > 0 {
            (self.fallback_decisions as f64) / (self.total_decisions as f64)
        } else {
            0.0
        };

        let stats = SelfPlayStats {
            p: rules.p,
            call_model: rules.call_model,
            rounds: self.rounds,
            seat_losses,
            seat_loss_se,
            seat_loss_ci95,
            mean_bids_per_round: (self.total_committed_bids as f64) / n,
            call_rate_by_role,
            oot_call_rate,
            wild_break_rate: (self.wild_breaks as f64) / n,
            all_bids_false_rate,
            called_bid_false_rate: (self.called_false_bids as f64) / n,
            final_bid_freq_dist,
            fallback_decision_rate,
        };
        (stats, self.telemetry)
    }
}

#[inline]
fn run_selfplay_worker<P: HitAwarePolicy>(
    rules: &Rules,
    hands: &HandTable,
    policies: &[P],
    action_modes: &[ActionMode],
    num_rounds: u64,
    rng: &mut Xoshiro256PlusPlus,
    collect_telemetry: bool,
) -> SelfPlayAccum {
    let p = rules.p as usize;
    let mut acc = SelfPlayAccum::new(rules, collect_telemetry);
    let mut probs = [0.0f64; 256];

    for _ in 0..num_rounds {
        let deal = hands.deal_all(p, rng);
        let mut state = LiarsDiceState::new_round(deal);

        loop {
            match state.phase {
                Phase::Terminal {
                    loser,
                    caller,
                    guesser,
                    ..
                } => {
                    acc.rounds += 1;
                    acc.seat_losses[loser as usize] += 1;
                    let role = ((caller + rules.p - guesser) % rules.p) as usize;
                    acc.calls_by_role[role] += 1;
                    if state.pub_state.wild == WildState::Pure {
                        acc.wild_breaks += 1;
                    }
                    if loser == guesser {
                        acc.called_false_bids += 1;
                    }
                    let standing = state
                        .pub_state
                        .standing
                        .expect("terminal state must have a standing bid");
                    let freq_idx = (rules.bid_freq(standing) - rules.open_min) as usize;
                    acc.final_freq_counts[freq_idx] += 1;
                    break;
                }
                Phase::Opening | Phase::NextDecision | Phase::OotPolling { .. } => {
                    let seat = state.current_seat(rules);
                    let seat_idx = seat as usize;
                    let hand = deal[seat_idx];
                    let actions = legal_actions(rules, &state.pub_state, seat, action_modes[seat_idx]);
                    let n_act = actions.len();

                    let chosen = if n_act == 1 {
                        acc.total_decisions += 1;
                        if let (Some(tel), Some(standing)) =
                            (&mut acc.telemetry, state.pub_state.standing)
                        {
                            let role = state.pub_state.role_of(rules, seat);
                            if role >= 1 {
                                let st_rank = rules.bid_rank(standing);
                                let own_sup =
                                    hands.own_match_count(rules, hand, st_rank, state.pub_state.wild);
                                let sup = state
                                    .pub_state
                                    .support_count_other_than(st_rank, state.pub_state.guesser);
                                let call_p = if actions[0] == Action::Call { 1.0 } else { 0.0 };
                                tel.record_call_decision(
                                    standing,
                                    own_sup,
                                    sup,
                                    state.pub_state.wild,
                                    role,
                                    call_p,
                                );
                            }
                        }
                        actions[0]
                    } else {
                        let hit = policies[seat_idx].query_probs(
                            rules,
                            &state.pub_state,
                            Some(state.bid_mask),
                            seat,
                            hand,
                            actions.as_slice(),
                            &mut probs[..n_act],
                        );
                        acc.total_decisions += 1;
                        if !hit {
                            acc.fallback_decisions += 1;
                        }

                        if let (Some(tel), Some(standing)) =
                            (&mut acc.telemetry, state.pub_state.standing)
                        {
                            let role = state.pub_state.role_of(rules, seat);
                            if role >= 1 {
                                let st_rank = rules.bid_rank(standing);
                                let own_sup =
                                    hands.own_match_count(rules, hand, st_rank, state.pub_state.wild);
                                let sup = state
                                    .pub_state
                                    .support_count_other_than(st_rank, state.pub_state.guesser);
                                debug_assert_eq!(actions[0], Action::Call);
                                tel.record_call_decision(
                                    standing,
                                    own_sup,
                                    sup,
                                    state.pub_state.wild,
                                    role,
                                    probs[0],
                                );
                            }
                        }

                        let idx = rng.sample_categorical(&probs[..n_act]);
                        actions[idx]
                    };

                    if let (Some(tel), Phase::NextDecision, Action::Bid(raise_bid)) =
                        (&mut acc.telemetry, state.phase, chosen)
                    {
                        if let Some(standing) = state.pub_state.standing {
                            let st_rank = rules.bid_rank(standing);
                            let own_sup =
                                hands.own_match_count(rules, hand, st_rank, state.pub_state.wild);
                            tel.record_raise(standing, state.pub_state.wild, own_sup, raise_bid);
                        }
                    }

                    let prev_n_bids = state.pub_state.n_bids;
                    let next_state = step_state(&state, rules, hands, chosen);

                    // Record committed bids (including OpenCw raises once all OOT pass).
                    if next_state.pub_state.n_bids > prev_n_bids {
                        let bid = next_state
                            .pub_state
                            .standing
                            .expect("committed bid must set standing");
                        let freq = rules.bid_freq(bid);
                        let rank = rules.bid_rank(bid);
                        let actual =
                            total_match_count(rules, hands, &deal, rank, next_state.pub_state.wild);
                        acc.total_committed_bids += 1;
                        if actual < freq {
                            acc.total_false_bids += 1;
                        }
                    }

                    state = next_state;
                }
            }
        }
    }

    acc
}

/// Core parallel self-play driver parameterized over any `HitAwarePolicy`.
pub fn simulate_selfplay_hit_aware<P: HitAwarePolicy>(
    rules: &Rules,
    policies: &[P],
    action_modes: &[ActionMode],
    rounds: u64,
    num_threads: usize,
    seed: u64,
    collect_telemetry: bool,
) -> (SelfPlayStats, Option<TelemetryTables>) {
    rules.validate();
    let p = rules.p as usize;
    assert_eq!(
        policies.len(),
        p,
        "policies len ({}) must equal rules.p ({p})",
        policies.len()
    );
    assert_eq!(
        action_modes.len(),
        p,
        "action_modes len ({}) must equal rules.p ({p})",
        action_modes.len()
    );

    if rounds == 0 {
        return SelfPlayAccum::new(rules, collect_telemetry).into_stats(rules);
    }

    let hands = HandTable::new(rules.dice, rules.faces);
    let threads = clamp_solver_threads(num_threads);

    if threads == 1 || rounds < 64 {
        let mut rng = Xoshiro256PlusPlus::from_derived(seed, rules.p, 0, 1);
        let acc = run_selfplay_worker(
            rules,
            &hands,
            policies,
            action_modes,
            rounds,
            &mut rng,
            collect_telemetry,
        );
        return acc.into_stats(rules);
    }

    let pool = build_capped_pool(threads).expect("failed to build capped Rayon pool");
    let total = pool.install(|| {
        (0..threads)
            .into_par_iter()
            .map(|w| {
                let w_u64 = w as u64;
                let t_u64 = threads as u64;
                let start = ((w_u64 as u128 * rounds as u128) / t_u64 as u128) as u64;
                let end = (((w_u64 + 1) as u128 * rounds as u128) / t_u64 as u128) as u64;
                let mut rng = Xoshiro256PlusPlus::from_derived(seed, rules.p, w as u32, 1);
                run_selfplay_worker(
                    rules,
                    &hands,
                    policies,
                    action_modes,
                    end - start,
                    &mut rng,
                    collect_telemetry,
                )
            })
            .reduce(
                || SelfPlayAccum::new(rules, collect_telemetry),
                |mut a, b| {
                    a.merge_from(&b);
                    a
                },
            )
    });

    total.into_stats(rules)
}

/// Runs parallel self-play for `policies[0..P]` under `action_modes[0..P]` and returns `SelfPlayStats`.
pub fn simulate_selfplay(
    rules: &Rules,
    policies: &[&dyn Policy],
    action_modes: &[ActionMode],
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> SelfPlayStats {
    let wrapped: Vec<PlainPolicy<'_>> = policies.iter().copied().map(PlainPolicy).collect();
    simulate_selfplay_hit_aware(rules, &wrapped, action_modes, rounds, num_threads, seed, false).0
}

/// Runs parallel self-play while simultaneously aggregating call-curve and raise telemetry tables
/// in a single pass.
pub fn simulate_selfplay_with_telemetry(
    rules: &Rules,
    policies: &[&dyn Policy],
    action_modes: &[ActionMode],
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> (SelfPlayStats, TelemetryTables) {
    let wrapped: Vec<PlainPolicy<'_>> = policies.iter().copied().map(PlainPolicy).collect();
    let (stats, tel) = simulate_selfplay_hit_aware(
        rules,
        &wrapped,
        action_modes,
        rounds,
        num_threads,
        seed,
        true,
    );
    (stats, tel.expect("telemetry requested"))
}

/// Runs symmetric parallel self-play of a `BlueprintPolicy` across all seats while accurately
/// tracking `fallback_decision_rate` (and supporting `FullHistoryHash` blueprints).
pub fn simulate_blueprint_selfplay<B: StoreRef>(
    blueprint: &BlueprintPolicy<B>,
    action_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> SelfPlayStats {
    let rules = blueprint.rules();
    let policies: Vec<&BlueprintPolicy<B>> = vec![blueprint; rules.p as usize];
    let modes = vec![action_mode; rules.p as usize];
    simulate_selfplay_hit_aware(&rules, &policies, &modes, rounds, num_threads, seed, false).0
}

/// Runs symmetric parallel self-play of a `BlueprintPolicy` with full telemetry aggregation and
/// exact `fallback_decision_rate` tracking in a single pass.
pub fn simulate_blueprint_selfplay_with_telemetry<B: StoreRef>(
    blueprint: &BlueprintPolicy<B>,
    action_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> (SelfPlayStats, TelemetryTables) {
    let rules = blueprint.rules();
    let policies: Vec<&BlueprintPolicy<B>> = vec![blueprint; rules.p as usize];
    let modes = vec![action_mode; rules.p as usize];
    let (stats, tel) =
        simulate_selfplay_hit_aware(&rules, &policies, &modes, rounds, num_threads, seed, true);
    (stats, tel.expect("telemetry requested"))
}

impl<T: HitAwarePolicy + ?Sized> HitAwarePolicy for &T {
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
        (**self).query_probs(rules, pub_state, bid_mask, seat, hand, actions, out_probs)
    }
}

/// Plays a single round on `deal` with `seat_override` playing `cand` (if `Some(seat)`) and all
/// other seats playing `base`. Returns `(loser_seat, cand_decisions, cand_fallbacks)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn play_single_round<B: HitAwarePolicy, C: HitAwarePolicy>(
    rules: &Rules,
    hands: &HandTable,
    deal: &[HandId; 8],
    base: &B,
    base_mode: ActionMode,
    cand_override: Option<(u8, &C, ActionMode)>,
    rng: &mut Xoshiro256PlusPlus,
    probs: &mut [f64; 256],
) -> (u8, u64, u64) {
    let mut state = LiarsDiceState::new_round(*deal);
    let mut cand_decisions = 0u64;
    let mut cand_fallbacks = 0u64;

    loop {
        match state.phase {
            Phase::Terminal { loser, .. } => return (loser, cand_decisions, cand_fallbacks),
            Phase::Opening | Phase::NextDecision | Phase::OotPolling { .. } => {
                let seat = state.current_seat(rules);
                let hand = deal[seat as usize];

                let chosen = match cand_override {
                    Some((c_seat, cand, c_mode)) if seat == c_seat => {
                        let actions = legal_actions(rules, &state.pub_state, seat, c_mode);
                        let n_act = actions.len();
                        cand_decisions += 1;
                        if n_act == 1 {
                            actions[0]
                        } else {
                            let hit = cand.query_probs(
                                rules,
                                &state.pub_state,
                                Some(state.bid_mask),
                                seat,
                                hand,
                                actions.as_slice(),
                                &mut probs[..n_act],
                            );
                            if !hit {
                                cand_fallbacks += 1;
                            }
                            let idx = rng.sample_categorical(&probs[..n_act]);
                            actions[idx]
                        }
                    }
                    _ => {
                        let actions = legal_actions(rules, &state.pub_state, seat, base_mode);
                        let n_act = actions.len();
                        if n_act == 1 {
                            actions[0]
                        } else {
                            let _ = base.query_probs(
                                rules,
                                &state.pub_state,
                                Some(state.bid_mask),
                                seat,
                                hand,
                                actions.as_slice(),
                                &mut probs[..n_act],
                            );
                            let idx = rng.sample_categorical(&probs[..n_act]);
                            actions[idx]
                        }
                    }
                };

                state = step_state(&state, rules, hands, chosen);
            }
        }
    }
}

#[derive(Copy, Clone, Default)]
struct CrnAccum {
    rounds: u64,
    base_losses: u64,
    cand_losses: u64,
    /// Rounds where `base_lost == 1 && cand_lost == 0` (`diff = +1`).
    n_plus: u64,
    /// Rounds where `base_lost == 0 && cand_lost == 1` (`diff = -1`).
    n_minus: u64,
    cand_decisions: u64,
    cand_fallbacks: u64,
}

impl CrnAccum {
    #[inline]
    fn record(&mut self, base_lost: bool, cand_lost: bool, cand_dec: u64, cand_fb: u64) {
        self.rounds += 1;
        if base_lost {
            self.base_losses += 1;
        }
        if cand_lost {
            self.cand_losses += 1;
        }
        if base_lost && !cand_lost {
            self.n_plus += 1;
        } else if !base_lost && cand_lost {
            self.n_minus += 1;
        }
        self.cand_decisions += cand_dec;
        self.cand_fallbacks += cand_fb;
    }

    #[inline]
    fn merge_from(&mut self, other: &Self) {
        self.rounds += other.rounds;
        self.base_losses += other.base_losses;
        self.cand_losses += other.cand_losses;
        self.n_plus += other.n_plus;
        self.n_minus += other.n_minus;
        self.cand_decisions += other.cand_decisions;
        self.cand_fallbacks += other.cand_fallbacks;
    }

    fn finish(self) -> CrnComparison {
        if self.rounds == 0 {
            return CrnComparison {
                rounds: 0,
                baseline_loss: 0.0,
                candidate_loss: 0.0,
                gain: 0.0,
                gain_se: 0.0,
                gain_ci95: 0.0,
                candidate_fallback_rate: 0.0,
            };
        }

        let n = self.rounds as f64;
        let baseline_loss = (self.base_losses as f64) / n;
        let candidate_loss = (self.cand_losses as f64) / n;

        let sum_diff_i128 = (self.n_plus as i128) - (self.n_minus as i128);
        let gain = if sum_diff_i128 == 0 {
            0.0
        } else {
            (sum_diff_i128 as f64) / n
        };

        let gain_se = if self.rounds > 1 && (self.n_plus != 0 || self.n_minus != 0) {
            // Exact u128 numerator: n * sum(x^2) - (sum x)^2 >= 0, eliminating f64 cancellation.
            let n_u128 = self.rounds as u128;
            let sum_sq_u128 = (self.n_plus as u128) + (self.n_minus as u128);
            let abs_sum_u128 = self.n_plus.abs_diff(self.n_minus) as u128;
            let ss_num = (n_u128 * sum_sq_u128).saturating_sub(abs_sum_u128 * abs_sum_u128);
            let sample_var = (ss_num as f64) / (n * ((self.rounds - 1) as f64));
            (sample_var / n).sqrt()
        } else {
            0.0
        };

        let candidate_fallback_rate = if self.cand_decisions > 0 {
            (self.cand_fallbacks as f64) / (self.cand_decisions as f64)
        } else {
            0.0
        };

        CrnComparison {
            rounds: self.rounds,
            baseline_loss,
            candidate_loss,
            gain,
            gain_se,
            gain_ci95: Z_95 * gain_se,
            candidate_fallback_rate,
        }
    }
}

/// Paired CRN single-seat evaluator parameterized over `HitAwarePolicy` (tracks exact fallback rate).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_seat_crn_hit_aware<B: HitAwarePolicy, C: HitAwarePolicy>(
    rules: &Rules,
    seat: usize,
    baseline: &B,
    baseline_mode: ActionMode,
    candidate: &C,
    candidate_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> CrnComparison {
    rules.validate();
    let p = rules.p as usize;
    assert!(seat < p, "seat ({seat}) must be < rules.p ({p})");
    if rounds == 0 {
        return CrnAccum::default().finish();
    }

    let hands = HandTable::new(rules.dice, rules.faces);
    let threads = clamp_solver_threads(num_threads);
    let seat_u8 = seat as u8;

    let run_worker = |w: usize, count: u64| -> CrnAccum {
        let mut deal_rng = Xoshiro256PlusPlus::from_derived(seed, rules.p, w as u32, 0xC2A1);
        let mut probs = [0.0f64; 256];
        let mut acc = CrnAccum::default();

        for _ in 0..count {
            let deal = hands.deal_all(p, &mut deal_rng);
            let action_seed = deal_rng.next_u64();
            let mut rng_base = Xoshiro256PlusPlus::from_seed(action_seed);
            let mut rng_cand = rng_base.clone();

            let (loser_base, _, _) = play_single_round::<B, C>(
                rules,
                &hands,
                &deal,
                baseline,
                baseline_mode,
                None,
                &mut rng_base,
                &mut probs,
            );
            let (loser_cand, cand_dec, cand_fb) = play_single_round::<B, C>(
                rules,
                &hands,
                &deal,
                baseline,
                baseline_mode,
                Some((seat_u8, candidate, candidate_mode)),
                &mut rng_cand,
                &mut probs,
            );
            acc.record(loser_base == seat_u8, loser_cand == seat_u8, cand_dec, cand_fb);
        }

        acc
    };

    if threads == 1 || rounds < 64 {
        return run_worker(0, rounds).finish();
    }

    let pool = build_capped_pool(threads).expect("failed to build capped Rayon pool");
    let total = pool.install(|| {
        (0..threads)
            .into_par_iter()
            .map(|w| {
                let w_u64 = w as u64;
                let t_u64 = threads as u64;
                let start = ((w_u64 as u128 * rounds as u128) / t_u64 as u128) as u64;
                let end = (((w_u64 + 1) as u128 * rounds as u128) / t_u64 as u128) as u64;
                run_worker(w, end - start)
            })
            .reduce(CrnAccum::default, |mut a, b| {
                a.merge_from(&b);
                a
            })
    });

    total.finish()
}

/// Evaluates `candidate` at `seat` vs `baseline` at all other seats using identical dealt hands
/// and paired action RNG streams per round.
///
/// Guarantees `gain == 0.0` and `gain_se == 0.0` bit-for-bit when `baseline == candidate` with
/// identical `ActionMode`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_seat_crn(
    rules: &Rules,
    seat: usize,
    baseline: &dyn Policy,
    baseline_mode: ActionMode,
    candidate: &dyn Policy,
    candidate_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> CrnComparison {
    let b = PlainPolicy(baseline);
    let c = PlainPolicy(candidate);
    evaluate_seat_crn_hit_aware(
        rules,
        seat,
        &b,
        baseline_mode,
        &c,
        candidate_mode,
        rounds,
        num_threads,
        seed,
    )
}

#[derive(Clone)]
struct DuplicateAllSeatsAccum {
    deals: u64,
    per_seat: [CrnAccum; 8],
    /// Sum across deals of `D_d = (sum_{s=0..p-1} cand_lost_s) - 1`.
    sum_d: i128,
    /// Sum across deals of `D_d^2`.
    sum_d_sq: u128,
}

impl DuplicateAllSeatsAccum {
    fn new() -> Self {
        Self {
            deals: 0,
            per_seat: [CrnAccum::default(); 8],
            sum_d: 0,
            sum_d_sq: 0,
        }
    }

    fn merge_from(&mut self, other: &Self, p: usize) {
        self.deals += other.deals;
        for s in 0..p {
            self.per_seat[s].merge_from(&other.per_seat[s]);
        }
        self.sum_d += other.sum_d;
        self.sum_d_sq += other.sum_d_sq;
    }

    fn finish(self, rules: &Rules) -> AllSeatsCrnResult {
        let p = rules.p as usize;
        if self.deals == 0 {
            return AllSeatsCrnResult {
                p: rules.p,
                call_model: rules.call_model,
                rounds_per_seat: vec![0; p],
                total_rounds: 0,
                seat_comparisons: (0..p).map(|_| CrnAccum::default().finish()).collect(),
                baseline_seat_losses: vec![0.0; p],
                candidate_seat_losses: vec![0.0; p],
                mean_baseline_loss: 0.0,
                mean_candidate_loss: 0.0,
                ev_loss_vs_uniform: 0.0,
                mean_gain: 0.0,
                se: 0.0,
                gain_se: 0.0,
                gain_ci95: 0.0,
                candidate_fallback_rate: 0.0,
            };
        }

        let mut seat_comparisons = Vec::with_capacity(p);
        let mut baseline_seat_losses = Vec::with_capacity(p);
        let mut candidate_seat_losses = Vec::with_capacity(p);
        let mut rounds_per_seat = Vec::with_capacity(p);
        let mut total_cand_dec = 0u64;
        let mut total_cand_fb = 0u64;

        for seat_acc in self.per_seat.iter().take(p) {
            total_cand_dec += seat_acc.cand_decisions;
            total_cand_fb += seat_acc.cand_fallbacks;
            let cmp = seat_acc.finish();
            rounds_per_seat.push(cmp.rounds);
            baseline_seat_losses.push(cmp.baseline_loss);
            candidate_seat_losses.push(cmp.candidate_loss);
            seat_comparisons.push(cmp);
        }

        let p_f64 = p as f64;
        let n_deals = self.deals as f64;
        let mean_baseline_loss = 1.0 / p_f64;
        // On every duplicate deal, sum_s B_{d,s} == 1 exactly, so
        // mean_candidate_loss - 1/P == sum_d / (deals * P) with zero cancellation.
        let ev_loss_vs_uniform = if self.sum_d == 0 {
            0.0
        } else {
            (self.sum_d as f64) / (n_deals * p_f64)
        };
        let mean_candidate_loss = mean_baseline_loss + ev_loss_vs_uniform;
        let mean_gain = if self.sum_d == 0 {
            0.0
        } else {
            -ev_loss_vs_uniform
        };

        let se = if self.deals > 1 && self.sum_d_sq != 0 {
            // Exact u128 numerator: n * sum(D^2) - (sum D)^2 >= 0, eliminating f64 cancellation.
            let n_u128 = self.deals as u128;
            let abs_sum_u128 = self.sum_d.unsigned_abs();
            let ss = if let (Some(lhs), Some(rhs)) = (
                n_u128.checked_mul(self.sum_d_sq),
                abs_sum_u128.checked_mul(abs_sum_u128),
            ) {
                (lhs.saturating_sub(rhs) as f64) / n_deals
            } else {
                let sum_d_f = self.sum_d as f64;
                ((self.sum_d_sq as f64) - (sum_d_f * sum_d_f) / n_deals).max(0.0)
            };
            let sample_var_d = ss / ((self.deals - 1) as f64);
            (sample_var_d / n_deals).sqrt() / p_f64
        } else {
            0.0
        };

        let candidate_fallback_rate = if total_cand_dec > 0 {
            (total_cand_fb as f64) / (total_cand_dec as f64)
        } else {
            0.0
        };

        AllSeatsCrnResult {
            p: rules.p,
            call_model: rules.call_model,
            rounds_per_seat,
            total_rounds: self.deals * (p as u64),
            seat_comparisons,
            baseline_seat_losses,
            candidate_seat_losses,
            mean_baseline_loss,
            mean_candidate_loss,
            ev_loss_vs_uniform,
            mean_gain,
            se,
            gain_se: se,
            gain_ci95: Z_95 * se,
            candidate_fallback_rate,
        }
    }
}

/// Evaluates `candidate` in every seat `0..P` against `P - 1` copies of `field` using duplicate
/// deals (`rounds_per_seat` deals, each played once as baseline and once per seat for `candidate`).
///
/// Using duplicate deals yields:
/// - `P + 1` playouts per `P` seat-rounds instead of `2P` (up to 1.78x faster at `P = 8`),
/// - Exact `mean_baseline_loss == 1.0 / P` with zero Monte Carlo drift,
/// - Exact `ev_loss_vs_uniform == 0.0` and `se == 0.0` bit-for-bit when `candidate == field`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_one_vs_field_all_seats_crn_hit_aware<F: HitAwarePolicy, C: HitAwarePolicy>(
    rules: &Rules,
    field: &F,
    field_mode: ActionMode,
    candidate: &C,
    candidate_mode: ActionMode,
    rounds_per_seat: u64,
    num_threads: usize,
    seed: u64,
) -> AllSeatsCrnResult {
    rules.validate();
    let p = rules.p as usize;
    if rounds_per_seat == 0 {
        return DuplicateAllSeatsAccum::new().finish(rules);
    }

    let hands = HandTable::new(rules.dice, rules.faces);
    let threads = clamp_solver_threads(num_threads);

    let run_worker = |w: usize, num_deals: u64| -> DuplicateAllSeatsAccum {
        let mut deal_rng = Xoshiro256PlusPlus::from_derived(seed, rules.p, w as u32, 0xA115);
        let mut probs = [0.0f64; 256];
        let mut acc = DuplicateAllSeatsAccum::new();

        for _ in 0..num_deals {
            let deal = hands.deal_all(p, &mut deal_rng);
            let action_seed = deal_rng.next_u64();
            let template_rng = Xoshiro256PlusPlus::from_seed(action_seed);

            let mut rng_base = template_rng.clone();
            let (loser_base, _, _) = play_single_round::<F, C>(
                rules,
                &hands,
                &deal,
                field,
                field_mode,
                None,
                &mut rng_base,
                &mut probs,
            );

            let mut cand_losses_this_deal = 0i64;
            for (seat, seat_acc) in acc.per_seat.iter_mut().enumerate().take(p) {
                let seat_u8 = seat as u8;
                let mut rng_cand = template_rng.clone();
                let (loser_cand, cand_dec, cand_fb) = play_single_round::<F, C>(
                    rules,
                    &hands,
                    &deal,
                    field,
                    field_mode,
                    Some((seat_u8, candidate, candidate_mode)),
                    &mut rng_cand,
                    &mut probs,
                );
                let cand_lost = loser_cand == seat_u8;
                if cand_lost {
                    cand_losses_this_deal += 1;
                }
                seat_acc.record(loser_base == seat_u8, cand_lost, cand_dec, cand_fb);
            }

            let d = cand_losses_this_deal - 1;
            acc.deals += 1;
            acc.sum_d += d as i128;
            acc.sum_d_sq += (d * d) as u128;
        }

        acc
    };

    if threads == 1 || rounds_per_seat < 64 {
        return run_worker(0, rounds_per_seat).finish(rules);
    }

    let pool = build_capped_pool(threads).expect("failed to build capped Rayon pool");
    let total = pool.install(|| {
        (0..threads)
            .into_par_iter()
            .map(|w| {
                let w_u64 = w as u64;
                let t_u64 = threads as u64;
                let start = ((w_u64 as u128 * rounds_per_seat as u128) / t_u64 as u128) as u64;
                let end = (((w_u64 + 1) as u128 * rounds_per_seat as u128) / t_u64 as u128) as u64;
                run_worker(w, end - start)
            })
            .reduce(DuplicateAllSeatsAccum::new, |mut a, b| {
                a.merge_from(&b, p);
                a
            })
    });

    total.finish(rules)
}

/// Evaluates `candidate` in each seat `0..P` against `P - 1` copies of `field` with paired CRN
/// (`rounds_per_seat` deals per seat).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_one_vs_field_all_seats_crn(
    rules: &Rules,
    field: &dyn Policy,
    field_mode: ActionMode,
    candidate: &dyn Policy,
    candidate_mode: ActionMode,
    rounds_per_seat: u64,
    num_threads: usize,
    seed: u64,
) -> AllSeatsCrnResult {
    let f = PlainPolicy(field);
    let c = PlainPolicy(candidate);
    evaluate_one_vs_field_all_seats_crn_hit_aware(
        rules,
        &f,
        field_mode,
        &c,
        candidate_mode,
        rounds_per_seat,
        num_threads,
        seed,
    )
}

/// Fast single-batch paired CRN evaluator splitting `total_rounds` evenly across seats `0..P`
/// for coordinate search (e.g., `ld-human`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_candidate_vs_field_crn_fast(
    rules: &Rules,
    field: &dyn Policy,
    field_mode: ActionMode,
    candidate: &dyn Policy,
    candidate_mode: ActionMode,
    total_rounds: u64,
    num_threads: usize,
    seed: u64,
) -> AllSeatsCrnResult {
    rules.validate();
    if total_rounds == 0 {
        return evaluate_one_vs_field_all_seats_crn(
            rules,
            field,
            field_mode,
            candidate,
            candidate_mode,
            0,
            num_threads,
            seed,
        );
    }
    let rounds_per_seat = total_rounds.div_ceil(rules.p as u64);
    evaluate_one_vs_field_all_seats_crn(
        rules,
        field,
        field_mode,
        candidate,
        candidate_mode,
        rounds_per_seat,
        num_threads,
        seed,
    )
}
