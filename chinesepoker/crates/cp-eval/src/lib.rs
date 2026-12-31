//! Parallel self-play telemetry, paired CRN head-to-head evaluation, A2 FullPareto LBR
//! certification, exact per-hand card-removal BR oracle, and off-equilibrium cross-play.

#![forbid(unsafe_code)]

use cp_abs::{approx_16_ev, legal_settings, ActionMode};
use cp_core::{
    deal_hands, deal_opponent_hand_excluding, generate_pareto_candidates, hand_mask,
    rank_key_primary, score_pair, score_pair_detailed, Card, HandCategory, Policy, ScoringConfig,
    Setting, HAND_SIZE,
};
use cp_game::{BlueprintPolicy, KeyMode, LbrDeviatorGame};
use game_cfr::{build_capped_pool, clamp_solver_threads, run_es_mccfr, MccfrConfig};
use game_eval::{OnlineStats, PairedCrnSummary};
use game_rng::{derive_seed, Xoshiro256PlusPlus};
use game_store::{HashTable, InfoSetStore};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Comprehensive self-play telemetry across `P` seats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfPlayReport {
    pub num_players: usize,
    pub rounds: u64,
    pub seat_mean_ev: Vec<f64>,
    pub seat_ev_se: Vec<f64>,
    pub front_win_rate: f64,
    pub mid_win_rate: f64,
    pub back_win_rate: f64,
    pub front_tie_rate: f64,
    pub mid_tie_rate: f64,
    pub back_tie_rate: f64,
    /// Per-player probability of scooping a given opponent (ordered matchup, `~11.3%`).
    pub scoop_win_rate: f64,
    /// Fraction of unordered pairwise matchups that end in a 6-unit sweep by either player (`2 * scoop_win_rate`, `~22.5%`).
    pub scoop_rate_per_pair: f64,
    pub foul_rate: f64,
    /// Distribution of Front hand categories (`[HighCard, OnePair, Trips]`, sums to 1.0).
    pub front_cat_dist: [f64; 9],
    /// Distribution of Front sub-tiers (`[<=J-hi, Q-hi, K-hi, A-hi, 22-66, 77-JJ, QQ-AA, Trips]`).
    pub front_subtier_dist: [f64; 8],
    /// Distribution of Middle hand categories (`0..9`, sums to 1.0).
    pub mid_cat_dist: [f64; 9],
    /// Distribution of Back hand categories (`0..9`, sums to 1.0).
    pub back_cat_dist: [f64; 9],
    /// Mean number of Pareto-abstracted actions available per hand.
    pub mean_actions_per_hand: f64,
    /// Fraction of multi-option hands where the policy chose an action different from MaxBack (index 0).
    pub non_max_back_rate: f64,
}

#[derive(Clone, Default)]
struct SelfPlayAcc {
    rounds: u64,
    seat_stats: [OnlineStats; 4],
    pair_matchups: u64,
    front_wins: u64,
    mid_wins: u64,
    back_wins: u64,
    front_ties: u64,
    mid_ties: u64,
    back_ties: u64,
    scoops: u64,
    fouls: u64,
    total_hands: u64,
    front_cats: [u64; 9],
    front_subtiers: [u64; 8],
    mid_cats: [u64; 9],
    back_cats: [u64; 9],
    sum_actions: u64,
    multi_option_hands: u64,
    non_max_back_choices: u64,
}

impl SelfPlayAcc {
    fn merge(&mut self, other: &Self) {
        self.rounds += other.rounds;
        for (a, b) in self.seat_stats.iter_mut().zip(&other.seat_stats) {
            a.merge(b);
        }
        self.pair_matchups += other.pair_matchups;
        self.front_wins += other.front_wins;
        self.mid_wins += other.mid_wins;
        self.back_wins += other.back_wins;
        self.front_ties += other.front_ties;
        self.mid_ties += other.mid_ties;
        self.back_ties += other.back_ties;
        self.scoops += other.scoops;
        self.fouls += other.fouls;
        self.total_hands += other.total_hands;
        for i in 0..9 {
            self.front_cats[i] += other.front_cats[i];
            self.mid_cats[i] += other.mid_cats[i];
            self.back_cats[i] += other.back_cats[i];
        }
        for i in 0..8 {
            self.front_subtiers[i] += other.front_subtiers[i];
        }
        self.sum_actions += other.sum_actions;
        self.multi_option_hands += other.multi_option_hands;
        self.non_max_back_choices += other.non_max_back_choices;
    }
}

#[inline]
fn front_subtier_idx(front_rank: u32) -> usize {
    let cat = HandCategory::from_rank_key(front_rank);
    let p = rank_key_primary(front_rank); // 1..=13 (2..=A)
    match cat {
        HandCategory::HighCard => {
            if p >= 13 {
                3 // A-high
            } else if p == 12 {
                2 // K-high
            } else if p == 11 {
                1 // Q-high
            } else {
                0 // <= J-high
            }
        }
        HandCategory::OnePair => {
            if p >= 11 {
                6 // QQ-AA
            } else if p >= 6 {
                5 // 77-JJ
            } else {
                4 // 22-66
            }
        }
        _ => 7, // Trips
    }
}

/// Simulates `rounds` symmetric self-play hands of `policy` at `num_players` (`2..=4`).
pub fn simulate_selfplay(
    num_players: usize,
    scoring: ScoringConfig,
    policy: &dyn Policy,
    action_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> SelfPlayReport {
    assert!((2..=4).contains(&num_players));
    let threads = clamp_solver_threads(num_threads);
    let pool = build_capped_pool(threads).expect("build capped pool");

    let chunk_accs: Vec<SelfPlayAcc> = pool.install(|| {
        (0..threads)
            .into_par_iter()
            .map(|w| {
                let w_start = ((w as u128 * rounds as u128) / threads as u128) as u64;
                let w_end = (((w + 1) as u128 * rounds as u128) / threads as u128) as u64;
                let mut rng = Xoshiro256PlusPlus::from_derived(seed, num_players as u8, w as u32, 1);
                let mut acc = SelfPlayAcc::default();
                let mut cands = Vec::with_capacity(24);
                let mut probs = Vec::with_capacity(24);
                let mut chosen_settings = Vec::with_capacity(4);

                for _ in w_start..w_end {
                    let hands = deal_hands(num_players, &mut rng);
                    chosen_settings.clear();
                    for hand in hands.iter().take(num_players) {
                        legal_settings(hand, scoring, action_mode, &mut cands);
                        probs.resize(cands.len(), 0.0);
                        policy.action_probs(hand, &cands, &mut probs);
                        let idx = rng.sample_categorical(&probs);
                        let s = cands[idx];

                        acc.total_hands += 1;
                        acc.sum_actions += cands.len() as u64;
                        if cands.len() > 1 {
                            acc.multi_option_hands += 1;
                            let max_back = cands.iter().map(|c| c.back_rank).max().unwrap_or(0);
                            if s.back_rank < max_back {
                                acc.non_max_back_choices += 1;
                            }
                        }
                        if s.fouled {
                            acc.fouls += 1;
                        }
                        acc.front_cats[s.front_category() as usize] += 1;
                        acc.front_subtiers[front_subtier_idx(s.front_rank)] += 1;
                        acc.mid_cats[s.mid_category() as usize] += 1;
                        acc.back_cats[s.back_category() as usize] += 1;
                        chosen_settings.push(s);
                    }

                    let mut totals = [0i32; 4];
                    for i in 0..num_players {
                        for j in (i + 1)..num_players {
                            let out = score_pair_detailed(&chosen_settings[i], &chosen_settings[j], scoring);
                            totals[i] += out.total_units;
                            totals[j] -= out.total_units;

                            // Count both directions (2 ordered matchups per unordered pair).
                            acc.pair_matchups += 2;
                            if out.front == 0 {
                                acc.front_ties += 2;
                            } else {
                                acc.front_wins += 1;
                            }
                            if out.middle == 0 {
                                acc.mid_ties += 2;
                            } else {
                                acc.mid_wins += 1;
                            }
                            if out.back == 0 {
                                acc.back_ties += 2;
                            } else {
                                acc.back_wins += 1;
                            }
                            if out.scooped_by_a || out.scooped_by_b {
                                acc.scoops += 1;
                            }
                        }
                    }

                    for (stat, &total_u) in
                        acc.seat_stats.iter_mut().zip(totals.iter()).take(num_players)
                    {
                        stat.push(total_u as f64);
                    }
                    acc.rounds += 1;
                }
                acc
            })
            .collect()
    });

    let mut total = SelfPlayAcc::default();
    for a in &chunk_accs {
        total.merge(a);
    }

    let inv_h = 1.0 / (total.total_hands.max(1) as f64);
    let inv_m = 1.0 / (total.pair_matchups.max(1) as f64);

    let mut front_cat_dist = [0.0; 9];
    let mut mid_cat_dist = [0.0; 9];
    let mut back_cat_dist = [0.0; 9];
    for i in 0..9 {
        front_cat_dist[i] = (total.front_cats[i] as f64) * inv_h;
        mid_cat_dist[i] = (total.mid_cats[i] as f64) * inv_h;
        back_cat_dist[i] = (total.back_cats[i] as f64) * inv_h;
    }
    let mut front_subtier_dist = [0.0; 8];
    for (dst, &cnt) in front_subtier_dist.iter_mut().zip(&total.front_subtiers) {
        *dst = (cnt as f64) * inv_h;
    }

    let scoop_win_rate = (total.scoops as f64) * inv_m;
    SelfPlayReport {
        num_players,
        rounds: total.rounds,
        seat_mean_ev: (0..num_players)
            .map(|s| total.seat_stats[s].mean)
            .collect(),
        seat_ev_se: (0..num_players)
            .map(|s| total.seat_stats[s].std_error())
            .collect(),
        front_win_rate: (total.front_wins as f64) * inv_m,
        mid_win_rate: (total.mid_wins as f64) * inv_m,
        back_win_rate: (total.back_wins as f64) * inv_m,
        front_tie_rate: (total.front_ties as f64) * inv_m,
        mid_tie_rate: (total.mid_ties as f64) * inv_m,
        back_tie_rate: (total.back_ties as f64) * inv_m,
        scoop_win_rate,
        scoop_rate_per_pair: 2.0 * scoop_win_rate,
        foul_rate: (total.fouls as f64) * inv_h,
        front_cat_dist,
        front_subtier_dist,
        mid_cat_dist,
        back_cat_dist,
        mean_actions_per_hand: (total.sum_actions as f64) * inv_h,
        non_max_back_rate: if total.multi_option_hands > 0 {
            (total.non_max_back_choices as f64) / (total.multi_option_hands as f64)
        } else {
            0.0
        },
    }
}

/// Evaluates `candidate` in Seat 0 against `P - 1` copies of `field` using paired Common Random Numbers (CRN):
/// on every deal, computes `EV(candidate vs field) - EV(field vs field)` so the baseline mean is 0.0
/// with dramatically reduced variance!
#[allow(clippy::too_many_arguments)]
pub fn evaluate_crn_vs_field(
    num_players: usize,
    scoring: ScoringConfig,
    field: &dyn Policy,
    field_mode: ActionMode,
    candidate: &dyn Policy,
    candidate_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> PairedCrnSummary {
    assert!((2..=4).contains(&num_players));
    let threads = clamp_solver_threads(num_threads);
    let pool = build_capped_pool(threads).expect("build capped pool");

    let chunk_stats: Vec<OnlineStats> = pool.install(|| {
        (0..threads)
            .into_par_iter()
            .map(|w| {
                let w_start = ((w as u128 * rounds as u128) / threads as u128) as u64;
                let w_end = (((w + 1) as u128 * rounds as u128) / threads as u128) as u64;
                let mut rng = Xoshiro256PlusPlus::from_derived(seed, num_players as u8, w as u32, 2);
                let mut stats = OnlineStats::new();
                let mut cands_f = Vec::with_capacity(24);
                let mut cands_c = Vec::with_capacity(24);
                let mut probs_f = Vec::with_capacity(24);
                let mut probs_c = Vec::with_capacity(24);
                let mut opp_settings = Vec::with_capacity(3);

                for _ in w_start..w_end {
                    let hands = deal_hands(num_players, &mut rng);

                    // Sample opponent settings once (shared by both baseline and candidate!).
                    opp_settings.clear();
                    for hand in hands.iter().take(num_players).skip(1) {
                        legal_settings(hand, scoring, field_mode, &mut cands_f);
                        probs_f.resize(cands_f.len(), 0.0);
                        field.action_probs(hand, &cands_f, &mut probs_f);
                        let idx = rng.sample_categorical(&probs_f);
                        opp_settings.push(cands_f[idx]);
                    }

                    // Seat 0 under baseline `field` (exact expectation over Seat 0's action probs!).
                    legal_settings(&hands[0], scoring, field_mode, &mut cands_f);
                    probs_f.resize(cands_f.len(), 0.0);
                    field.action_probs(&hands[0], &cands_f, &mut probs_f);
                    let mut base_ev = 0.0;
                    for (s, &p) in cands_f.iter().zip(&probs_f) {
                        if p > 0.0 {
                            let mut u = 0i32;
                            for opp in &opp_settings {
                                u += score_pair(s, opp, scoring);
                            }
                            base_ev += p * (u as f64);
                        }
                    }

                    // Seat 0 under `candidate` (exact expectation over Seat 0's action probs!).
                    legal_settings(&hands[0], scoring, candidate_mode, &mut cands_c);
                    probs_c.resize(cands_c.len(), 0.0);
                    candidate.action_probs(&hands[0], &cands_c, &mut probs_c);
                    let mut cand_ev = 0.0;
                    for (s, &p) in cands_c.iter().zip(&probs_c) {
                        if p > 0.0 {
                            let mut u = 0i32;
                            for opp in &opp_settings {
                                u += score_pair(s, opp, scoring);
                            }
                            cand_ev += p * (u as f64);
                        }
                    }

                    stats.push(cand_ev - base_ev);
                }
                stats
            })
            .collect()
    });

    let mut merged = OnlineStats::new();
    for s in &chunk_stats {
        merged.merge(s);
    }
    PairedCrnSummary::from_stats(&merged)
}

/// Configuration for A2 + FullPareto Learned Best Response (LBR) certification.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LbrConfig {
    pub num_players: usize,
    pub scoring: ScoringConfig,
    pub train_iterations: u64,
    pub epochs: u32,
    pub eval_rounds: u64,
    pub num_threads: usize,
    pub seed: u64,
    pub max_rows: usize,
}

/// Result of A2 + FullPareto LBR certification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LbrReport {
    pub num_players: usize,
    pub train_iterations: u64,
    pub eval_rounds: u64,
    pub allocated_rows: usize,
    pub lbr_fallback_rate: f64,
    pub lbr_gain_units: f64,
    pub lbr_gain_se: f64,
    pub lbr_gain_ci95_low: f64,
    pub lbr_gain_ci95_high: f64,
    /// Per-opponent normalized gain (`lbr_gain_units / (P - 1)`).
    pub per_opponent_gain: f64,
}

/// Trains a single deviating seat using **A2 + FullPareto** against `P - 1` frozen copies of `field`,
/// then evaluates the learned best response with paired CRN.
pub fn certify_lbr(
    field: &dyn Policy,
    field_mode: ActionMode,
    cfg: &LbrConfig,
) -> LbrReport {
    let lbr_game = LbrDeviatorGame {
        num_players: cfg.num_players,
        scoring: cfg.scoring,
        dev_key_mode: KeyMode::A2Hash,
        dev_action_mode: ActionMode::FullPareto,
        field_policy: field,
        field_action_mode: field_mode,
    };

    let max_rows = cfg.max_rows.max(16_384);
    let store = HashTable::with_max_rows(max_rows, max_rows.saturating_mul(16));
    let mccfr_cfg = MccfrConfig {
        total_iterations: cfg.train_iterations,
        num_epochs: cfg.epochs,
        num_threads: cfg.num_threads,
        master_seed: derive_seed(cfg.seed, cfg.num_players as u8, 0, 0x1B12),
        p_tag: cfg.num_players as u8,
        single_traverser: Some(0),
        ..MccfrConfig::default()
    };

    let _ = run_es_mccfr(&lbr_game, &store, &mccfr_cfg, |_, _, _| {});
    let allocated_rows = store.stats().allocated_rows;
    let lbr_policy = BlueprintPolicy::new(store, KeyMode::A2Hash);

    let crn = evaluate_crn_vs_field(
        cfg.num_players,
        cfg.scoring,
        field,
        field_mode,
        &lbr_policy,
        ActionMode::FullPareto,
        cfg.eval_rounds,
        cfg.num_threads,
        derive_seed(cfg.seed, cfg.num_players as u8, 1, 0x1B12),
    );

    let lbr_fallback_rate = lbr_policy.fallback_rate();
    let mult = (cfg.num_players - 1) as f64;
    LbrReport {
        num_players: cfg.num_players,
        train_iterations: cfg.train_iterations,
        eval_rounds: cfg.eval_rounds,
        allocated_rows,
        lbr_fallback_rate,
        lbr_gain_units: crn.mean_diff,
        lbr_gain_se: crn.std_error,
        lbr_gain_ci95_low: crn.ci95_low,
        lbr_gain_ci95_high: crn.ci95_high,
        per_opponent_gain: crn.mean_diff / mult,
    }
}

/// Result of the unabstracted per-hand card-removal Best-Response Oracle check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CardRemovalBrReport {
    pub num_players: usize,
    pub sampled_hands: u64,
    pub opp_samples_per_hand: u64,
    pub br_gain_units: f64,
    pub br_gain_se: f64,
    pub br_gain_ci95_low: f64,
    pub br_gain_ci95_high: f64,
    pub per_opponent_gain: f64,
}

/// Unabstracted per-hand Best-Response Oracle (with exact 13-card removal):
///
/// For each of `sampled_hands` random 13-card hands `h`:
/// 1. Draws `opp_samples_per_hand` independent opponent hands from the remaining 39 cards (`Deck \ h`)
///    and evaluates the opponent's setting under `field`.
/// 2. Splits those opponent samples in half (split-sample / double-estimator to avoid selection bias!):
///    - First half selects the argmax setting `s*` from the **complete Pareto frontier** of `h`.
///    - Second half evaluates `EV(s*) - EV(field(h))` unbiasedly!
/// 3. Scales by `(P - 1)` via exact pairwise additivity!
#[allow(clippy::too_many_arguments)]
pub fn eval_card_removal_br(
    num_players: usize,
    scoring: ScoringConfig,
    field: &dyn Policy,
    field_mode: ActionMode,
    sampled_hands: u64,
    opp_samples_per_hand: u64,
    num_threads: usize,
    seed: u64,
) -> CardRemovalBrReport {
    assert!((2..=4).contains(&num_players));
    let half_opp = (opp_samples_per_hand / 2).max(16);
    let threads = clamp_solver_threads(num_threads);
    let pool = build_capped_pool(threads).expect("build capped pool");
    let mult = (num_players - 1) as f64;

    let chunk_stats: Vec<OnlineStats> = pool.install(|| {
        (0..threads)
            .into_par_iter()
            .map(|w| {
                let w_start = ((w as u128 * sampled_hands as u128) / threads as u128) as u64;
                let w_end = (((w + 1) as u128 * sampled_hands as u128) / threads as u128) as u64;
                let mut rng = Xoshiro256PlusPlus::from_derived(seed, num_players as u8, w as u32, 7);
                let mut stats = OnlineStats::new();
                let mut field_cands = Vec::with_capacity(24);
                let mut field_probs = Vec::with_capacity(24);
                let mut opp_cands = Vec::with_capacity(24);
                let mut opp_probs = Vec::with_capacity(24);
                let mut opp_settings_a = Vec::with_capacity(half_opp as usize);
                let mut opp_settings_b = Vec::with_capacity(half_opp as usize);

                for _ in w_start..w_end {
                    let hands = deal_hands(2, &mut rng);
                    let h = hands[0];
                    let hm = hand_mask(&h);

                    let full_pareto = generate_pareto_candidates(&h, scoring);
                    legal_settings(&h, scoring, field_mode, &mut field_cands);
                    field_probs.resize(field_cands.len(), 0.0);
                    field.action_probs(&h, &field_cands, &mut field_probs);

                    opp_settings_a.clear();
                    opp_settings_b.clear();
                    for batch in 0..2 {
                        let dst = if batch == 0 {
                            &mut opp_settings_a
                        } else {
                            &mut opp_settings_b
                        };
                        for _ in 0..half_opp {
                            let opp_h = deal_opponent_hand_excluding(hm, &mut rng);
                            legal_settings(&opp_h, scoring, field_mode, &mut opp_cands);
                            opp_probs.resize(opp_cands.len(), 0.0);
                            field.action_probs(&opp_h, &opp_cands, &mut opp_probs);
                            let idx = rng.sample_categorical(&opp_probs);
                            dst.push(opp_cands[idx]);
                        }
                    }

                    // Select best Pareto setting using batch A.
                    let mut best_idx = 0usize;
                    let mut best_score = i64::MIN;
                    for (i, s) in full_pareto.iter().enumerate() {
                        let mut sum = 0i64;
                        for opp in &opp_settings_a {
                            sum += score_pair(s, opp, scoring) as i64;
                        }
                        if sum > best_score {
                            best_score = sum;
                            best_idx = i;
                        }
                    }
                    let br_setting = full_pareto[best_idx];

                    // Evaluate unbiased gain on batch B!
                    let mut br_sum = 0.0;
                    for opp in &opp_settings_b {
                        br_sum += score_pair(&br_setting, opp, scoring) as f64;
                    }
                    let br_ev = br_sum / (half_opp as f64);

                    let mut field_ev = 0.0;
                    for (s, &p) in field_cands.iter().zip(&field_probs) {
                        if p > 0.0 {
                            let mut sum = 0.0;
                            for opp in &opp_settings_b {
                                sum += score_pair(s, opp, scoring) as f64;
                            }
                            field_ev += p * (sum / (half_opp as f64));
                        }
                    }

                    stats.push(mult * (br_ev - field_ev));
                }
                stats
            })
            .collect()
    });

    let mut merged = OnlineStats::new();
    for s in &chunk_stats {
        merged.merge(s);
    }
    let crn = PairedCrnSummary::from_stats(&merged);
    CardRemovalBrReport {
        num_players,
        sampled_hands,
        opp_samples_per_hand: half_opp * 2,
        br_gain_units: crn.mean_diff,
        br_gain_se: crn.std_error,
        br_gain_ci95_low: crn.ci95_low,
        br_gain_ci95_high: crn.ci95_high,
        per_opponent_gain: crn.mean_diff / mult,
    }
}

/// Off-equilibrium archetype: always maximizes Back (index 0 in Pareto frontier).
#[derive(Copy, Clone, Debug, Default)]
pub struct MaxBackOnlyPolicy;

impl Policy for MaxBackOnlyPolicy {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        let best = candidates
            .iter()
            .enumerate()
            .max_by_key(|(_, s)| (s.back_rank, s.mid_rank, s.front_rank))
            .map(|(i, _)| i)
            .unwrap_or(0);
        out_probs[best] = 1.0;
    }
}

/// Off-equilibrium archetype: always maximizes Front (subject to no foul).
#[derive(Copy, Clone, Debug, Default)]
pub struct MaxFrontOnlyPolicy;

impl Policy for MaxFrontOnlyPolicy {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        let best = candidates
            .iter()
            .enumerate()
            .max_by_key(|(_, s)| (s.front_rank, s.mid_rank, s.back_rank))
            .map(|(i, _)| i)
            .unwrap_or(0);
        out_probs[best] = 1.0;
    }
}

/// Off-equilibrium archetype: naive independent-line 1-6 proxy (`approx_16_ev`).
#[derive(Copy, Clone, Debug, Default)]
pub struct NaiveProxyPolicy;

impl Policy for NaiveProxyPolicy {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        let best = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| approx_16_ev(a).total_cmp(&approx_16_ev(b)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        out_probs[best] = 1.0;
    }
}

/// Off-equilibrium cross-play report comparing 3 archetype opponents against `P - 1` blueprint seats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossPlayEntry {
    pub opponent: String,
    pub ev_units_vs_blueprint: f64,
    pub se: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

pub fn run_crossplay(
    num_players: usize,
    scoring: ScoringConfig,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> Vec<CrossPlayEntry> {
    let opps: [(&str, &dyn Policy); 3] = [
        ("MaxBackOnly", &MaxBackOnlyPolicy),
        ("MaxFrontOnly", &MaxFrontOnlyPolicy),
        ("NaiveProxy", &NaiveProxyPolicy),
    ];

    opps.into_iter()
        .enumerate()
        .map(|(i, (name, opp))| {
            let crn = evaluate_crn_vs_field(
                num_players,
                scoring,
                blueprint,
                blueprint_mode,
                opp,
                ActionMode::FullPareto,
                rounds,
                num_threads,
                derive_seed(seed, num_players as u8, i as u32, 0xC205),
            );
            CrossPlayEntry {
                opponent: name.to_string(),
                ev_units_vs_blueprint: crn.mean_diff,
                se: crn.std_error,
                ci95_low: crn.ci95_low,
                ci95_high: crn.ci95_high,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selfplay_scoop_rate_per_pair_is_twice_ordered_scoop_win_rate() {
        let rep = simulate_selfplay(
            4,
            ScoringConfig::default(),
            &NaiveProxyPolicy,
            ActionMode::FullPareto,
            200,
            2,
            42,
        );
        assert!((rep.scoop_rate_per_pair - 2.0 * rep.scoop_win_rate).abs() < 1e-12);
        assert!(rep.scoop_win_rate > 0.05 && rep.scoop_win_rate < 0.25);
        assert_eq!(rep.foul_rate, 0.0);
    }
}
