//! Blueprint distillation / seeding for `HumanParams` via parallel self-play telemetry.

use ld_abs::{legal_actions, ActionMode};
use game_cfr::{build_capped_pool, clamp_solver_threads};
use ld_core::{
    Action, CallModel, FaceRank, HandTable, Policy, Rules, WildState, Xoshiro256PlusPlus,
};
use ld_game::{step_state, LiarsDiceState, Phase};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::family::{default_b_pure, default_b_wild, round_half, HumanLevel, HumanParams};

/// Half-integer histogram grid covering surplus `d in [-20.0, +40.0]` (121 bins of width `0.5`).
const HIST_MIN_HALF: i32 = -40;
const HIST_LEN: usize = 121;

/// Configuration for seeding `HumanParams` from blueprint self-play decisions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedConfig {
    pub sample_rounds: u64,
    pub num_threads: usize,
    pub seed: u64,
}

impl Default for SeedConfig {
    fn default() -> Self {
        Self {
            sample_rounds: 1_000_000,
            num_threads: 20,
            seed: 0x4855_4D41_4E5F_5345,
        }
    }
}

#[derive(Copy, Clone, Default)]
struct HistBin {
    count: u64,
    prob_sum: f64,
}

impl HistBin {
    #[inline]
    fn add(&mut self, weight: u64, prob: f64) {
        self.count += weight;
        self.prob_sum += prob;
    }

    #[inline]
    fn merge_from(&mut self, other: &Self) {
        self.count += other.count;
        self.prob_sum += other.prob_sum;
    }

    #[inline]
    fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.prob_sum / (self.count as f64)
        }
    }
}

#[inline]
fn surplus_to_bin(d: f64) -> usize {
    let half = (d * 2.0).round() as i32;
    (half - HIST_MIN_HALF).clamp(0, (HIST_LEN - 1) as i32) as usize
}

#[inline]
fn bin_to_surplus(bin: usize) -> f64 {
    ((bin as i32) + HIST_MIN_HALF) as f64 / 2.0
}

#[derive(Clone)]
struct SeedAccum {
    /// Next-Wild call histograms indexed by `claims_other` (`0, 1, 2`) and `d0 = f - (b_wild + mine)`.
    next_wild: [[HistBin; HIST_LEN]; 3],
    /// Next-Pure call histograms indexed by `claims_other` (`0, 1, 2`) and `d0 = f - (b_pure + mine)`.
    next_pure: [[HistBin; HIST_LEN]; 3],
    /// OOT call histograms indexed by `claims_other` (`0, 1, 2`) and `d0 = f - (B + mine)`.
    oot: [[HistBin; HIST_LEN]; 3],
    /// Opening surplus difference `E[f_open] - S(best_non1)` accumulated over non-1 openings.
    open_diff_weight: f64,
    open_diff_sum: f64,
    /// Jump surplus `f_raise - S(rank_raise)` for raises strictly above `f_min(rank_raise)`.
    jump_count: u64,
    jump_surplus_sum: f64,
    /// Wild-break telemetry indexed by `own_ones in 0..=5` and `d_pure` bin.
    ones_break: [[HistBin; HIST_LEN]; 6],
    ones_break_by_k: [HistBin; 6],
}

impl SeedAccum {
    fn new() -> Self {
        Self {
            next_wild: [[HistBin::default(); HIST_LEN]; 3],
            next_pure: [[HistBin::default(); HIST_LEN]; 3],
            oot: [[HistBin::default(); HIST_LEN]; 3],
            open_diff_weight: 0.0,
            open_diff_sum: 0.0,
            jump_count: 0,
            jump_surplus_sum: 0.0,
            ones_break: [[HistBin::default(); HIST_LEN]; 6],
            ones_break_by_k: [HistBin::default(); 6],
        }
    }

    fn merge_from(&mut self, other: &Self) {
        for c in 0..3 {
            for b in 0..HIST_LEN {
                self.next_wild[c][b].merge_from(&other.next_wild[c][b]);
                self.next_pure[c][b].merge_from(&other.next_pure[c][b]);
                self.oot[c][b].merge_from(&other.oot[c][b]);
            }
        }
        self.open_diff_weight += other.open_diff_weight;
        self.open_diff_sum += other.open_diff_sum;
        self.jump_count += other.jump_count;
        self.jump_surplus_sum += other.jump_surplus_sum;
        for k in 0..6 {
            self.ones_break_by_k[k].merge_from(&other.ones_break_by_k[k]);
            for b in 0..HIST_LEN {
                self.ones_break[k][b].merge_from(&other.ones_break[k][b]);
            }
        }
    }
}

fn run_seed_worker(
    rules: &Rules,
    hands: &HandTable,
    blueprint: &dyn Policy,
    action_mode: ActionMode,
    num_rounds: u64,
    rng: &mut Xoshiro256PlusPlus,
) -> SeedAccum {
    let p = rules.p as usize;
    let b_wild = default_b_wild(rules.p);
    let b_pure = default_b_pure(rules.p);
    let ones = rules.ones_rank();
    let mut acc = SeedAccum::new();
    let mut probs = [0.0f64; 256];

    for _ in 0..num_rounds {
        let deal = hands.deal_all(p, rng);
        let mut state = LiarsDiceState::new_round(deal);

        loop {
            match state.phase {
                Phase::Terminal { .. } => break,
                Phase::Opening | Phase::NextDecision | Phase::OotPolling { .. } => {
                    let seat = state.current_seat(rules);
                    let hand = deal[seat as usize];
                    let counts = hands.counts(hand);
                    let actions = legal_actions(rules, &state.pub_state, seat, action_mode);
                    let n_act = actions.len();

                    if n_act == 1 {
                        state = step_state(&state, rules, hands, actions[0]);
                        continue;
                    }

                    blueprint.action_probs(
                        rules,
                        &state.pub_state,
                        seat,
                        hand,
                        actions.as_slice(),
                        &mut probs[..n_act],
                    );

                    match state.phase {
                        Phase::Opening => {
                            // Best non-1 wild score under default base.
                            let mut best_s = f64::NEG_INFINITY;
                            for r in 0..(rules.faces - 1) {
                                let mine = counts[r as usize] + counts[ones.0 as usize];
                                let s = b_wild + (mine as f64);
                                if s > best_s {
                                    best_s = s;
                                }
                            }
                            let mut non1_prob = 0.0;
                            let mut non1_freq_sum = 0.0;
                            let mut ones_prob = 0.0;
                            for (&act, &pr) in actions.iter().zip(&probs[..n_act]) {
                                if pr > 0.0 {
                                    if let Action::Bid(b) = act {
                                        if rules.is_ones_bid(b) {
                                            ones_prob += pr;
                                        } else {
                                            non1_prob += pr;
                                            non1_freq_sum += pr * (rules.bid_freq(b) as f64);
                                        }
                                    }
                                }
                            }
                            if non1_prob > 0.0 {
                                acc.open_diff_weight += non1_prob;
                                acc.open_diff_sum += non1_freq_sum - non1_prob * best_s;
                            }
                            let own_ones = counts[ones.0 as usize].min(5) as usize;
                            let d_pure_open = (rules.open_min as f64) - (b_pure + own_ones as f64);
                            let bin = surplus_to_bin(d_pure_open);
                            acc.ones_break[own_ones][bin].add(1, ones_prob);
                            acc.ones_break_by_k[own_ones].add(1, ones_prob);
                        }
                        Phase::NextDecision => {
                            let standing = state
                                .pub_state
                                .standing
                                .expect("NextDecision must have standing bid");
                            let st_rank = rules.bid_rank(standing);
                            let st_freq = rules.bid_freq(standing);
                            let is_wild_st = state.pub_state.wild == WildState::Wild
                                && !rules.is_ones_rank(st_rank);
                            let base = if is_wild_st { b_wild } else { b_pure };
                            let mine =
                                hands.own_match_count(rules, hand, st_rank, state.pub_state.wild);
                            let d0 = (st_freq as f64) - (base + mine as f64);
                            let claims = state
                                .pub_state
                                .support_count_other_than(st_rank, seat)
                                .min(2) as usize;
                            let bin = surplus_to_bin(d0);
                            let p_call = actions
                                .iter()
                                .position(|&a| a == Action::Call)
                                .map(|i| probs[i])
                                .unwrap_or(0.0);

                            if is_wild_st {
                                acc.next_wild[claims][bin].add(1, p_call);
                            } else {
                                acc.next_pure[claims][bin].add(1, p_call);
                            }

                            // Wild-break trigger statistics (conditional on raising when Wild).
                            if state.pub_state.wild == WildState::Wild {
                                let p_raise = (1.0 - p_call).max(0.0);
                                if p_raise > 1e-6 {
                                    let mut min_ones_freq: Option<u8> = None;
                                    let mut p_ones = 0.0;
                                    for (&act, &pr) in actions.iter().zip(&probs[..n_act]) {
                                        if let Action::Bid(b) = act {
                                            if rules.is_ones_bid(b) {
                                                let f = rules.bid_freq(b);
                                                min_ones_freq = Some(
                                                    min_ones_freq.map_or(f, |cur| cur.min(f)),
                                                );
                                                p_ones += pr;
                                            }
                                        }
                                    }
                                    if let Some(f1) = min_ones_freq {
                                        let own_ones = counts[ones.0 as usize].min(5) as usize;
                                        let d_pure = (f1 as f64) - (b_pure + own_ones as f64);
                                        let obin = surplus_to_bin(d_pure);
                                        let cond_ones = (p_ones / p_raise).clamp(0.0, 1.0);
                                        acc.ones_break[own_ones][obin].add(1, cond_ones);
                                        acc.ones_break_by_k[own_ones].add(1, cond_ones);
                                    }
                                }
                            }
                        }
                        Phase::OotPolling { .. } => {
                            let standing = state
                                .pub_state
                                .standing
                                .expect("OotPolling must have standing bid");
                            let st_rank = rules.bid_rank(standing);
                            let st_freq = rules.bid_freq(standing);
                            let is_wild_st = state.pub_state.wild == WildState::Wild
                                && !rules.is_ones_rank(st_rank);
                            let base = if is_wild_st { b_wild } else { b_pure };
                            let mine =
                                hands.own_match_count(rules, hand, st_rank, state.pub_state.wild);
                            let d0 = (st_freq as f64) - (base + mine as f64);
                            let claims = state
                                .pub_state
                                .support_count_other_than(st_rank, seat)
                                .min(2) as usize;
                            let bin = surplus_to_bin(d0);
                            let p_call = actions
                                .iter()
                                .position(|&a| a == Action::Call)
                                .map(|i| probs[i])
                                .unwrap_or(0.0);
                            acc.oot[claims][bin].add(1, p_call);
                        }
                        Phase::Terminal { .. } => unreachable!(),
                    }

                    let chosen_idx = rng.sample_categorical(&probs[..n_act]);
                    let chosen = actions[chosen_idx];

                    // Record jump surplus when Next selects a non-1 (or Pure) bid strictly above
                    // the minimum legal frequency on that face.
                    if let (Phase::NextDecision, Action::Bid(raise_bid)) = (state.phase, chosen) {
                        if let Some(standing) = state.pub_state.standing {
                            let st_freq = rules.bid_freq(standing);
                            let st_rank = rules.bid_rank(standing);
                            let r_freq = rules.bid_freq(raise_bid);
                            let r_rank = rules.bid_rank(raise_bid);
                            let min_f_for_rank = if r_rank > st_rank {
                                st_freq
                            } else {
                                st_freq.saturating_add(1)
                            };
                            let is_wild_raise = state.pub_state.wild == WildState::Wild
                                && !rules.is_ones_rank(r_rank);
                            if r_freq > min_f_for_rank
                                && (state.pub_state.wild == WildState::Pure || is_wild_raise)
                            {
                                let base = if is_wild_raise { b_wild } else { b_pure };
                                let mine = hands.own_match_count(
                                    rules,
                                    hand,
                                    FaceRank(r_rank.0),
                                    state.pub_state.wild,
                                );
                                let d_jump = (r_freq as f64) - (base + mine as f64);
                                acc.jump_count += 1;
                                acc.jump_surplus_sum += d_jump;
                            }
                        }
                    }

                    state = step_state(&state, rules, hands, chosen);
                }
            }
        }
    }

    acc
}

/// Finds the half-integer `d` where empirical `P(call)` crosses `0.5`, using linear interpolation
/// between adjacent populated bins and falling back cleanly when sparse.
fn find_half_crossing(bins: &[HistBin; HIST_LEN], min_count: u64) -> Option<f64> {
    let mut prev: Option<(f64, f64)> = None;
    for (i, bin) in bins.iter().enumerate() {
        if bin.count < min_count {
            continue;
        }
        let d = bin_to_surplus(i);
        let p = bin.mean();
        if p >= 0.5 {
            if let Some((d0, p0)) = prev {
                let denom = (p - p0).max(1e-9);
                let frac = ((0.5 - p0) / denom).clamp(0.0, 1.0);
                return Some(round_half(d0 + frac * (d - d0)));
            }
            return Some(round_half(d));
        }
        prev = Some((d, p));
    }
    // Retry with min_count = 1 if thresholded scan found no crossing.
    if min_count > 1 {
        return find_half_crossing(bins, 1);
    }
    None
}

/// Combines `claims`-indexed histograms into a single `d = d0 - kappa * claims` histogram.
fn collapse_with_kappa(by_claims: &[[HistBin; HIST_LEN]; 3], kappa: f64) -> [HistBin; HIST_LEN] {
    let mut out = [HistBin::default(); HIST_LEN];
    for (c, row) in by_claims.iter().enumerate() {
        let shift = kappa * (c as f64);
        for (i, bin) in row.iter().enumerate() {
            if bin.count > 0 {
                let d = bin_to_surplus(i) - shift;
                let dst = surplus_to_bin(d);
                out[dst].merge_from(bin);
            }
        }
    }
    out
}

/// Seeds `HumanParams` for `level` from blueprint self-play decisions using a thread pool capped
/// at `<= 21` threads (`game_cfr::build_capped_pool`).
pub fn seed_from_blueprint(
    rules: &Rules,
    blueprint: &dyn Policy,
    action_mode: ActionMode,
    level: HumanLevel,
    cfg: &SeedConfig,
) -> HumanParams {
    rules.validate();
    let mut params = HumanParams::default_for_p(rules.p, level);
    if cfg.sample_rounds == 0 {
        return params;
    }

    let hands = HandTable::new(rules.dice, rules.faces);
    let threads = clamp_solver_threads(cfg.num_threads);

    let acc = if threads == 1 || cfg.sample_rounds < 64 {
        let mut rng = Xoshiro256PlusPlus::from_derived(cfg.seed, rules.p, 0, 0x5EED);
        run_seed_worker(rules, &hands, blueprint, action_mode, cfg.sample_rounds, &mut rng)
    } else {
        let pool = build_capped_pool(threads).expect("failed to build capped Rayon pool");
        pool.install(|| {
            (0..threads)
                .into_par_iter()
                .map(|w| {
                    let w_u64 = w as u64;
                    let t_u64 = threads as u64;
                    let start = ((w_u64 as u128 * cfg.sample_rounds as u128) / t_u64 as u128) as u64;
                    let end = (((w_u64 + 1) as u128 * cfg.sample_rounds as u128) / t_u64 as u128) as u64;
                    let mut rng =
                        Xoshiro256PlusPlus::from_derived(cfg.seed, rules.p, w as u32, 0x5EED);
                    run_seed_worker(rules, &hands, blueprint, action_mode, end - start, &mut rng)
                })
                .reduce(SeedAccum::new, |mut a, b| {
                    a.merge_from(&b);
                    a
                })
        })
    };

    // 1. Estimate `kappa` in H2/H3 from the shift between claims==1 and claims==2 crossings.
    let kappa = if level == HumanLevel::H1 {
        0.0
    } else {
        let c1 = find_half_crossing(&acc.next_wild[1], 10);
        let c2 = find_half_crossing(&acc.next_wild[2], 10);
        match (c1, c2) {
            (Some(d1), Some(d2)) => round_half((d2 - d1).clamp(0.0, 1.5)),
            _ => 0.5,
        }
    };
    params.kappa = kappa;

    // 2. Find `t_c_wild` and `t_c_pure` at the `P(call) = 0.5` crossing.
    let wild_hist = collapse_with_kappa(&acc.next_wild, kappa);
    let pure_hist = collapse_with_kappa(&acc.next_pure, kappa);
    let oot_hist = collapse_with_kappa(&acc.oot, kappa);

    if let Some(tc_w) = find_half_crossing(&wild_hist, 10) {
        params.t_c_wild = tc_w.clamp(-1.0, 5.0);
    }
    if let Some(tc_p) = find_half_crossing(&pure_hist, 10) {
        params.t_c_pure = tc_p.clamp(-1.0, 5.0);
    }

    // 3. Opening offset `t_o`.
    if acc.open_diff_weight > 0.0 {
        let mean_diff = acc.open_diff_sum / acc.open_diff_weight;
        // floor(S + t_o) averages ~ S + t_o - 0.25 over half-integer S.
        params.t_o = round_half((mean_diff + 0.25).clamp(-5.0, 2.0));
    }

    // 4. H2/H3 parameters: `t_j`, `t_r`, `k_ones`, `t_ones`, `t_x`.
    if level != HumanLevel::H1 {
        if acc.jump_count >= 10 {
            let mean_jump_d = acc.jump_surplus_sum / (acc.jump_count as f64);
            params.t_j = round_half(mean_jump_d.clamp(-6.0, 1.0));
        } else {
            params.t_j = -1.5;
        }
        params.t_r = round_half((params.t_c_wild - 0.5).clamp(0.5, 3.0));

        // Wild-break ones trigger.
        let mut chosen_k = 6u8;
        for (k, &b) in acc.ones_break_by_k.iter().enumerate().skip(1) {
            if b.count >= 20 && b.mean() >= 0.20 {
                chosen_k = k as u8;
                break;
            }
        }
        params.k_ones = chosen_k;
        if chosen_k <= 5 {
            // Highest d_pure bin where conditional break rate >= 0.25 across k >= chosen_k.
            let mut combined = [HistBin::default(); HIST_LEN];
            for row in acc.ones_break.iter().skip(chosen_k as usize) {
                for (dst, src) in combined.iter_mut().zip(row) {
                    dst.merge_from(src);
                }
            }
            let mut best_d: Option<f64> = None;
            for (i, b) in combined.iter().enumerate() {
                if b.count >= 5 && b.mean() >= 0.25 {
                    best_d = Some(bin_to_surplus(i));
                }
            }
            params.t_ones = best_d.map_or(0.0, |d| round_half(d.clamp(-2.0, 2.0)));
        } else {
            params.t_ones = 0.0;
        }

        // OOT threshold `t_x > max(t_c_wild, t_c_pure)`.
        let min_tx = params.t_c_wild.max(params.t_c_pure) + 0.5;
        if rules.call_model == CallModel::OpenCw {
            params.t_x = find_half_crossing(&oot_hist, 10)
                .map_or((min_tx + 1.5).min(6.0), |tx| tx.clamp(min_tx, 8.0));
        } else {
            params.t_x = (min_tx + 2.0).max(6.0);
        }
    }

    params.canonicalize();
    params
}

#[cfg(test)]
mod tests {
    use super::*;
    use ld_abs::FallbackPolicy;

    fn assert_half_integer(v: f64, name: &str) {
        assert!(v.is_finite(), "{name} must be finite, got {v}");
        let twice = v * 2.0;
        assert!(
            (twice - twice.round()).abs() < 1e-9,
            "{name} must be half-integer, got {v}"
        );
    }

    #[test]
    fn seed_from_fallback_p4_matches_call_behavior() {
        let rules = Rules::standard(4, CallModel::OpenCw);
        let fallback = FallbackPolicy::for_rules(&rules);
        let cfg = SeedConfig {
            sample_rounds: 20_000,
            num_threads: 4,
            seed: 42,
        };

        for level in HumanLevel::ALL {
            let seeded = seed_from_blueprint(
                &rules,
                &fallback,
                ActionMode::FullLegal,
                level,
                &cfg,
            );
            assert_eq!(seeded.level, level);
            assert_half_integer(seeded.b_wild, "b_wild");
            assert_half_integer(seeded.b_pure, "b_pure");
            assert_half_integer(seeded.t_c_wild, "t_c_wild");
            assert_half_integer(seeded.t_c_pure, "t_c_pure");
            assert_half_integer(seeded.t_o, "t_o");

            // At P=4, FallbackPolicy calls Next-Wild at d >= 2.0 (crossing ~ 1.5..2.0)
            // and Next-Pure at d >= 1.5 (crossing ~ 1.0..1.5).
            assert!(
                (1.0..=2.5).contains(&seeded.t_c_wild),
                "expected seeded t_c_wild near 1.5..2.0 for P=4 Fallback, got {}",
                seeded.t_c_wild
            );
            assert!(
                (0.5..=2.5).contains(&seeded.t_c_pure),
                "expected seeded t_c_pure near 1.0..1.5 for P=4 Fallback, got {}",
                seeded.t_c_pure
            );

            match level {
                HumanLevel::H1 => {
                    assert_eq!(seeded.kappa, 0.0);
                    assert_eq!(seeded.pi, 1.0);
                    assert_eq!(seeded.beta, 0.0);
                }
                HumanLevel::H2 => {
                    assert_half_integer(seeded.t_x, "t_x");
                    assert!(seeded.t_x > seeded.t_c_wild.max(seeded.t_c_pure));
                    assert_eq!(seeded.pi, 1.0);
                    assert_eq!(seeded.beta, 0.0);
                }
                HumanLevel::H3 => {
                    assert_half_integer(seeded.t_x, "t_x");
                    assert!(seeded.t_x > seeded.t_c_wild.max(seeded.t_c_pure));
                    assert!(seeded.pi > 0.0 && seeded.pi < 1.0);
                    assert!(seeded.beta > 0.0);
                }
            }
        }
    }
}

