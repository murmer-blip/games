//! Exact 2-player Markov-game solver, exact policy evaluation, exact best-response
//! exploitability certification, independent linear-system verification, and strategy
//! telemetry for Pig.

#![forbid(unsafe_code)]

use std::time::Instant;

use anyhow::Result;
use game_dp::{
    solve_linear_system, solve_value_iteration_ordered, verify_bellman_residual, SolveStats,
    ValueIterationConfig,
};
use pig_core::{
    PigAction, PigPolicy, PigRules, PigState, PigVariant, StateIndexer, TWO_DICE_SINGLE_ONE_PROB,
    TWO_DICE_SNAKE_EYES_PROB, TWO_DICE_SUM_WEIGHTS,
};
use serde::{Deserialize, Serialize};

/// Exact optimal solution of 2-player Pig under `rules`.
#[derive(Clone, Debug)]
pub struct OptimalSolution {
    pub rules: PigRules,
    pub indexer: StateIndexer,
    /// Exact win probability `P(i, j, k)` for the active player at every non-terminal state.
    pub values: Vec<f64>,
    /// Optimal action (`true` = `Hold`, `false` = `Roll`) at every non-terminal state.
    pub hold_action: Vec<bool>,
    /// Solver convergence statistics.
    pub stats: SolveStats,
    /// Independently verified `L_inf` Bellman residual across all states.
    pub bellman_residual: f64,
}

impl OptimalSolution {
    /// Win probability of the first player (Player 0) from `(0, 0, 0)`.
    #[inline]
    pub fn p0_win_prob(&self) -> f64 {
        self.values[self.indexer.encode(0, 0, 0)]
    }

    /// Win probability of the second player (Player 1) from `(0, 0, 0)`.
    #[inline]
    pub fn p1_win_prob(&self) -> f64 {
        1.0 - self.p0_win_prob()
    }

    /// Exact win probability at state `(i, j, k)`.
    #[inline]
    pub fn value(&self, i: u16, j: u16, k: u16) -> f64 {
        if i + k >= self.rules.target {
            1.0
        } else {
            self.values[self.indexer.encode(i, j, k)]
        }
    }

    /// Returns `(q_roll, q_hold)` at non-terminal state `(i, j, k)` with `k > 0`.
    pub fn q_values(&self, i: u16, j: u16, k: u16) -> (f64, f64) {
        let q_roll = backup_roll_symmetric(&self.rules, &self.indexer, &self.values, i, j, k);
        let q_hold = backup_hold_symmetric(&self.rules, &self.indexer, &self.values, i, j, k);
        (q_roll, q_hold)
    }

    /// Smallest positive `k` where `Hold` is optimal at banked scores `(i, j)`.
    /// Returns `target - i` if rolling all the way to the target is optimal.
    pub fn hold_threshold(&self, i: u16, j: u16) -> u16 {
        let max_k = self.rules.target - i;
        for k in 1..max_k {
            if self.hold_action[self.indexer.encode(i, j, k)] {
                return k;
            }
        }
        max_k
    }

    /// Counts how many `(i, j)` score pairs have a non-monotone optimal hold set
    /// (i.e., `Hold` at `k` followed by `Roll` at `k' > k`).
    pub fn count_non_monotone_pairs(&self) -> usize {
        let t = self.rules.target;
        let mut count = 0usize;
        for i in 0..t {
            let max_k = t - i;
            for j in 0..t {
                let mut seen_hold = false;
                let mut non_mono = false;
                for k in 1..max_k {
                    let h = self.hold_action[self.indexer.encode(i, j, k)];
                    if h {
                        seen_hold = true;
                    } else if seen_hold {
                        non_mono = true;
                        break;
                    }
                }
                if non_mono {
                    count += 1;
                }
            }
        }
        count
    }

    /// Computes exact hold-threshold summary statistics over all `(i, j)` score pairs.
    pub fn threshold_summary(&self) -> ThresholdSummary {
        let t = self.rules.target;
        let mut all_thresholds = Vec::with_capacity((t as usize) * (t as usize));
        let mut mid_thresholds = Vec::new();
        let mut roll_to_win_pairs = 0usize;
        let mut near_indifferent_states = 0usize;

        for i in 0..t {
            let max_k = t - i;
            for j in 0..t {
                let h = self.hold_threshold(i, j);
                all_thresholds.push(h);
                if h == max_k {
                    roll_to_win_pairs += 1;
                }
                if i < t / 2 && j < t / 2 {
                    mid_thresholds.push(h);
                }
                for k in 1..max_k {
                    let (qr, qh) = self.q_values(i, j, k);
                    if (qr - qh).abs() < 1e-4 {
                        near_indifferent_states += 1;
                    }
                }
            }
        }

        all_thresholds.sort_unstable();
        mid_thresholds.sort_unstable();
        let mean_all =
            all_thresholds.iter().map(|&x| x as f64).sum::<f64>() / (all_thresholds.len() as f64);
        let mean_mid = if mid_thresholds.is_empty() {
            0.0
        } else {
            mid_thresholds.iter().map(|&x| x as f64).sum::<f64>() / (mid_thresholds.len() as f64)
        };

        ThresholdSummary {
            opening_threshold_0_0: self.hold_threshold(0, 0),
            mean_threshold_all: mean_all,
            median_threshold_all: all_thresholds[all_thresholds.len() / 2],
            mean_threshold_early_half: mean_mid,
            median_threshold_early_half: if mid_thresholds.is_empty() {
                0
            } else {
                mid_thresholds[mid_thresholds.len() / 2]
            },
            roll_to_win_score_pairs: roll_to_win_pairs,
            total_score_pairs: (t as usize) * (t as usize),
            non_monotone_score_pairs: self.count_non_monotone_pairs(),
            near_indifferent_states,
        }
    }
}

impl PigPolicy for OptimalSolution {
    #[inline]
    fn hold_prob(&self, rules: &PigRules, state: PigState) -> f64 {
        debug_assert_eq!(*rules, self.rules);
        if state.turn_total == 0 {
            0.0
        } else if state.my_score + state.turn_total >= rules.target
            || self.hold_action[self.indexer.encode_state(state)]
        {
            1.0
        } else {
            0.0
        }
    }
}

/// Summary statistics of the optimal hold-threshold surface `H*(i, j)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThresholdSummary {
    pub opening_threshold_0_0: u16,
    pub mean_threshold_all: f64,
    pub median_threshold_all: u16,
    pub mean_threshold_early_half: f64,
    pub median_threshold_early_half: u16,
    pub roll_to_win_score_pairs: usize,
    pub total_score_pairs: usize,
    pub non_monotone_score_pairs: usize,
    pub near_indifferent_states: usize,
}

#[inline]
fn backup_hold_symmetric(
    rules: &PigRules,
    indexer: &StateIndexer,
    values: &[f64],
    i: u16,
    j: u16,
    k: u16,
) -> f64 {
    if i + k >= rules.target {
        1.0
    } else {
        1.0 - values[indexer.encode(j, i + k, 0)]
    }
}

#[inline]
fn backup_roll_symmetric(
    rules: &PigRules,
    indexer: &StateIndexer,
    values: &[f64],
    i: u16,
    j: u16,
    k: u16,
) -> f64 {
    let t = rules.target;
    match rules.variant {
        PigVariant::OneDie => {
            let mut acc = 1.0 - values[indexer.encode(j, i, 0)];
            for r in 2..=6u16 {
                let nk = k + r;
                if i + nk >= t {
                    acc += 1.0;
                } else {
                    acc += values[indexer.encode(i, j, nk)];
                }
            }
            acc / 6.0
        }
        PigVariant::TwoDice => {
            let mut acc = TWO_DICE_SNAKE_EYES_PROB * (1.0 - values[indexer.encode(j, 0, 0)])
                + TWO_DICE_SINGLE_ONE_PROB * (1.0 - values[indexer.encode(j, i, 0)]);
            for &(sum, prob) in &TWO_DICE_SUM_WEIGHTS {
                let nk = k + sum;
                if i + nk >= t {
                    acc += prob;
                } else {
                    acc += prob * values[indexer.encode(i, j, nk)];
                }
            }
            acc
        }
    }
}

#[inline]
fn backup_optimal_symmetric(
    rules: &PigRules,
    indexer: &StateIndexer,
    values: &[f64],
    i: u16,
    j: u16,
    k: u16,
) -> f64 {
    let q_roll = backup_roll_symmetric(rules, indexer, values, i, j, k);
    if k == 0 {
        q_roll
    } else {
        let q_hold = backup_hold_symmetric(rules, indexer, values, i, j, k);
        q_roll.max(q_hold)
    }
}

/// Solves 2-player Pig exactly to Bellman tolerance `tol`.
///
/// - For `PigVariant::OneDie`, exploits the reverse-score-sum (`s = i + j`) DAG decomposition
///   with exact inner fixed-point iteration on each `(i, j) <-> (j, i)` pair.
/// - For `PigVariant::TwoDice`, runs global reverse-ordered Gauss-Seidel value iteration
///   via `game_dp::solve_value_iteration_ordered` to handle snake-eyes score resets cleanly.
pub fn solve_optimal(rules: PigRules, tol: f64) -> OptimalSolution {
    let indexer = StateIndexer::new(rules.target);
    let n = indexer.num_states();
    let mut values = vec![0.5; n];

    let stats = match rules.variant {
        PigVariant::OneDie => solve_optimal_one_die_layered(rules, &indexer, &mut values, tol),
        PigVariant::TwoDice => solve_optimal_two_dice_global(rules, &indexer, &mut values, tol),
    };

    let mut hold_action = vec![false; n];
    let t = rules.target;
    for i in 0..t {
        for j in 0..t {
            for k in 1..(t - i) {
                let idx = indexer.encode(i, j, k);
                let q_roll = backup_roll_symmetric(&rules, &indexer, &values, i, j, k);
                let q_hold = backup_hold_symmetric(&rules, &indexer, &values, i, j, k);
                hold_action[idx] = q_hold >= q_roll;
            }
        }
    }

    let bellman_residual = verify_bellman_residual(&values, |idx, vals| {
        let s = indexer.decode(idx);
        backup_optimal_symmetric(&rules, &indexer, vals, s.my_score, s.opp_score, s.turn_total)
    });

    OptimalSolution {
        rules,
        indexer,
        values,
        hold_action,
        stats,
        bellman_residual,
    }
}

fn solve_optimal_one_die_layered(
    rules: PigRules,
    indexer: &StateIndexer,
    values: &mut [f64],
    tol: f64,
) -> SolveStats {
    let start = Instant::now();
    let t = rules.target;
    let max_sum = 2 * (t - 1);
    let mut total_inner_iters = 0usize;
    let mut max_layer_delta = 0.0f64;

    for s in (0..=max_sum).rev() {
        let i_min = s.saturating_sub(t - 1);
        let i_max = s.min(t - 1);
        // Process unordered pairs (i, j) with i <= j and i + j == s.
        for i in i_min..=i_max {
            let j = s - i;
            if i > j {
                continue;
            }

            let mut delta = f64::INFINITY;
            let mut inner = 0usize;
            while delta > tol && inner < 2_000 {
                inner += 1;
                delta = 0.0;

                // Sweep (i, j, k) backwards in k.
                for k in (0..(t - i)).rev() {
                    let idx = indexer.encode(i, j, k);
                    let old = values[idx];
                    let new_v = backup_optimal_symmetric(&rules, indexer, values, i, j, k);
                    let d = (new_v - old).abs();
                    if d > delta {
                        delta = d;
                    }
                    values[idx] = new_v;
                }

                // Sweep (j, i, k) backwards in k if i != j.
                if i != j {
                    for k in (0..(t - j)).rev() {
                        let idx = indexer.encode(j, i, k);
                        let old = values[idx];
                        let new_v = backup_optimal_symmetric(&rules, indexer, values, j, i, k);
                        let d = (new_v - old).abs();
                        if d > delta {
                            delta = d;
                        }
                        values[idx] = new_v;
                    }
                }
            }
            total_inner_iters += inner;
            if delta > max_layer_delta {
                max_layer_delta = delta;
            }
        }
    }

    SolveStats {
        iterations: total_inner_iters,
        max_delta: max_layer_delta,
        converged: max_layer_delta <= tol,
        elapsed_secs: start.elapsed().as_secs_f64(),
    }
}

fn build_reverse_sum_order(indexer: &StateIndexer) -> Vec<usize> {
    let t = indexer.target();
    let max_sum = 2 * (t - 1);
    let mut order = Vec::with_capacity(indexer.num_states());
    for s in (0..=max_sum).rev() {
        let i_min = s.saturating_sub(t - 1);
        let i_max = s.min(t - 1);
        for i in i_min..=i_max {
            let j = s - i;
            for k in (0..(t - i)).rev() {
                order.push(indexer.encode(i, j, k));
            }
        }
    }
    order
}

fn solve_optimal_two_dice_global(
    rules: PigRules,
    indexer: &StateIndexer,
    values: &mut [f64],
    tol: f64,
) -> SolveStats {
    let order = build_reverse_sum_order(indexer);
    // Pre-decode state tuples for zero-overhead lookup inside the inner loop.
    let states: Vec<PigState> = (0..indexer.num_states())
        .map(|idx| indexer.decode(idx))
        .collect();
    solve_value_iteration_ordered(
        values,
        &order,
        ValueIterationConfig {
            tol,
            max_iters: 2_000,
            gauss_seidel: true,
            damping: 1.0,
        },
        |idx, vals| {
            let s = states[idx];
            backup_optimal_symmetric(&rules, indexer, vals, s.my_score, s.opp_score, s.turn_total)
        },
    )
}

/// Exact head-to-head evaluation of `policy_a` against `policy_b`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyEvalResult {
    /// Exact win probability of `policy_a` going first (Player 0).
    pub a_win_as_p0: f64,
    /// Exact win probability of `policy_a` going second (Player 1).
    pub a_win_as_p1: f64,
    /// Average win probability over a fair coin flip / 2-game alternating match.
    pub a_win_avg: f64,
    /// Maximum Bellman residual across both players' value tables.
    pub max_residual: f64,
}

/// Fast exact symmetric win-rate evaluation of `policy_a` against `optimal` for parameter search.
/// Skips the post-solve residual sweep (convergence is guaranteed by `tol`).
pub fn evaluate_policy_vs_optimal_fast<PA: PigPolicy + ?Sized>(
    rules: PigRules,
    policy_a: &PA,
    optimal: &OptimalSolution,
    tol: f64,
) -> f64 {
    let indexer = &optimal.indexer;
    let n = indexer.num_states();
    let t = rules.target;

    let mut hold_a = vec![0.0f64; n];
    let mut hold_b = vec![0.0f64; n];
    for i in 0..t {
        for j in 0..t {
            for k in 1..(t - i) {
                let idx = indexer.encode(i, j, k);
                let st = PigState {
                    my_score: i,
                    opp_score: j,
                    turn_total: k,
                };
                hold_a[idx] = policy_a.hold_prob(&rules, st).clamp(0.0, 1.0);
                hold_b[idx] = if optimal.hold_action[idx] { 1.0 } else { 0.0 };
            }
        }
    }

    let mut v_a = vec![0.5f64; n];
    let mut v_b = vec![0.5f64; n];
    match rules.variant {
        PigVariant::OneDie => {
            solve_pair_one_die_layered(rules, indexer, &mut v_a, &mut v_b, Some(&hold_a), &hold_b, tol);
        }
        PigVariant::TwoDice => {
            solve_pair_two_dice_global(rules, indexer, &mut v_a, &mut v_b, Some(&hold_a), &hold_b, tol);
        }
    }
    let root = indexer.encode(0, 0, 0);
    0.5 * (v_a[root] + v_b[root])
}

/// Computes the exact win probability of `policy_a` vs `policy_b` (both going first and going second).
///
/// Internally solves the coupled 2-table linear system:
/// - `v_a[i, j, k]` = P(A wins | A's turn, A has `i`, B has `j`, turn total `k`)
/// - `v_b[j, i, k]` = P(A wins | B's turn, B has `j`, A has `i`, turn total `k`)
pub fn evaluate_policy_pair<PA: PigPolicy + ?Sized, PB: PigPolicy + ?Sized>(
    rules: PigRules,
    policy_a: &PA,
    policy_b: &PB,
    tol: f64,
) -> PolicyEvalResult {
    let indexer = StateIndexer::new(rules.target);
    let n = indexer.num_states();
    let t = rules.target;

    // Precompute hold probabilities for both policies so the inner loop is branch-free and fast.
    let mut hold_a = vec![0.0f64; n];
    let mut hold_b = vec![0.0f64; n];
    for i in 0..t {
        for j in 0..t {
            for k in 1..(t - i) {
                let idx = indexer.encode(i, j, k);
                let st = PigState {
                    my_score: i,
                    opp_score: j,
                    turn_total: k,
                };
                hold_a[idx] = policy_a.hold_prob(&rules, st).clamp(0.0, 1.0);
                hold_b[idx] = policy_b.hold_prob(&rules, st).clamp(0.0, 1.0);
            }
        }
    }

    let mut v_a = vec![0.5f64; n];
    let mut v_b = vec![0.5f64; n];

    match rules.variant {
        PigVariant::OneDie => {
            solve_pair_one_die_layered(
                rules,
                &indexer,
                &mut v_a,
                &mut v_b,
                Some(&hold_a),
                &hold_b,
                tol,
            );
        }
        PigVariant::TwoDice => {
            solve_pair_two_dice_global(
                rules,
                &indexer,
                &mut v_a,
                &mut v_b,
                Some(&hold_a),
                &hold_b,
                tol,
            );
        }
    }

    let max_residual = compute_pair_residual(rules, &indexer, &v_a, &v_b, Some(&hold_a), &hold_b);
    let a_win_as_p0 = v_a[indexer.encode(0, 0, 0)];
    let a_win_as_p1 = v_b[indexer.encode(0, 0, 0)];
    PolicyEvalResult {
        a_win_as_p0,
        a_win_as_p1,
        a_win_avg: 0.5 * (a_win_as_p0 + a_win_as_p1),
        max_residual,
    }
}

/// Exact Best-Response exploitability report for a fixed policy `target_policy`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExactBestResponseResult {
    /// Exact win probability of `target_policy` when going first against its exact Best Response.
    pub policy_win_as_p0_vs_br: f64,
    /// Exact win probability of `target_policy` when going second against its exact Best Response.
    pub policy_win_as_p1_vs_br: f64,
    /// Symmetric average win rate of `target_policy` against its exact Best Response.
    pub policy_win_avg_vs_br: f64,
    /// Exact exploitability (`0.50 - policy_win_avg_vs_br`, >= 0.0; `0.0` iff optimal).
    pub exploitability: f64,
    /// Maximum Bellman residual across both value tables.
    pub max_residual: f64,
}

/// Computes the exact Best Response against `fixed_policy` and returns `fixed_policy`'s
/// exact exploitability (`0.50 - worst_case_symmetric_win_rate`).
pub fn compute_exact_best_response<P: PigPolicy + ?Sized>(
    rules: PigRules,
    fixed_policy: &P,
    tol: f64,
) -> ExactBestResponseResult {
    let indexer = StateIndexer::new(rules.target);
    let n = indexer.num_states();
    let t = rules.target;

    let mut hold_b = vec![0.0f64; n];
    for i in 0..t {
        for j in 0..t {
            for k in 1..(t - i) {
                let idx = indexer.encode(i, j, k);
                let st = PigState {
                    my_score: i,
                    opp_score: j,
                    turn_total: k,
                };
                hold_b[idx] = fixed_policy.hold_prob(&rules, st).clamp(0.0, 1.0);
            }
        }
    }

    let mut v_a = vec![0.5f64; n];
    let mut v_b = vec![0.5f64; n];

    match rules.variant {
        PigVariant::OneDie => {
            solve_pair_one_die_layered(rules, &indexer, &mut v_a, &mut v_b, None, &hold_b, tol);
        }
        PigVariant::TwoDice => {
            solve_pair_two_dice_global(rules, &indexer, &mut v_a, &mut v_b, None, &hold_b, tol);
        }
    }

    let max_residual = compute_pair_residual(rules, &indexer, &v_a, &v_b, None, &hold_b);
    // v_a(0,0,0) = P(BR wins | BR goes first) => target_policy is P1.
    // v_b(0,0,0) = P(BR wins | target_policy goes first) => target_policy is P0.
    let br_as_p0 = v_a[indexer.encode(0, 0, 0)];
    let br_as_p1 = v_b[indexer.encode(0, 0, 0)];
    let policy_win_as_p0_vs_br = 1.0 - br_as_p1;
    let policy_win_as_p1_vs_br = 1.0 - br_as_p0;
    let policy_win_avg_vs_br = 0.5 * (policy_win_as_p0_vs_br + policy_win_as_p1_vs_br);
    ExactBestResponseResult {
        policy_win_as_p0_vs_br,
        policy_win_as_p1_vs_br,
        policy_win_avg_vs_br,
        exploitability: (0.5 - policy_win_avg_vs_br).max(0.0),
        max_residual,
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn backup_a_turn(
    rules: PigRules,
    indexer: &StateIndexer,
    v_a: &[f64],
    v_b: &[f64],
    hold_a: Option<&[f64]>,
    i: u16,
    j: u16,
    k: u16,
) -> f64 {
    let t = rules.target;
    let q_roll = match rules.variant {
        PigVariant::OneDie => {
            let mut acc = v_b[indexer.encode(j, i, 0)];
            for r in 2..=6u16 {
                let nk = k + r;
                if i + nk >= t {
                    acc += 1.0;
                } else {
                    acc += v_a[indexer.encode(i, j, nk)];
                }
            }
            acc / 6.0
        }
        PigVariant::TwoDice => {
            let mut acc = TWO_DICE_SNAKE_EYES_PROB * v_b[indexer.encode(j, 0, 0)]
                + TWO_DICE_SINGLE_ONE_PROB * v_b[indexer.encode(j, i, 0)];
            for &(sum, prob) in &TWO_DICE_SUM_WEIGHTS {
                let nk = k + sum;
                if i + nk >= t {
                    acc += prob;
                } else {
                    acc += prob * v_a[indexer.encode(i, j, nk)];
                }
            }
            acc
        }
    };

    if k == 0 {
        return q_roll;
    }
    let q_hold = if i + k >= t {
        1.0
    } else {
        v_b[indexer.encode(j, i + k, 0)]
    };

    match hold_a {
        Some(ha) => {
            let p = ha[indexer.encode(i, j, k)];
            p * q_hold + (1.0 - p) * q_roll
        }
        None => q_roll.max(q_hold),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn backup_b_turn(
    rules: PigRules,
    indexer: &StateIndexer,
    v_a: &[f64],
    v_b: &[f64],
    hold_b: &[f64],
    j: u16,
    i: u16,
    k: u16,
) -> f64 {
    let t = rules.target;
    let q_roll = match rules.variant {
        PigVariant::OneDie => {
            let mut acc = v_a[indexer.encode(i, j, 0)];
            for r in 2..=6u16 {
                let nk = k + r;
                if j + nk >= t {
                    // B reaches target and wins => A's win prob is 0.0.
                } else {
                    acc += v_b[indexer.encode(j, i, nk)];
                }
            }
            acc / 6.0
        }
        PigVariant::TwoDice => {
            let mut acc = TWO_DICE_SNAKE_EYES_PROB * v_a[indexer.encode(i, 0, 0)]
                + TWO_DICE_SINGLE_ONE_PROB * v_a[indexer.encode(i, j, 0)];
            for &(sum, prob) in &TWO_DICE_SUM_WEIGHTS {
                let nk = k + sum;
                if j + nk < t {
                    acc += prob * v_b[indexer.encode(j, i, nk)];
                }
            }
            acc
        }
    };

    if k == 0 {
        return q_roll;
    }
    let q_hold = if j + k >= t {
        0.0
    } else {
        v_a[indexer.encode(i, j + k, 0)]
    };

    let p = hold_b[indexer.encode(j, i, k)];
    p * q_hold + (1.0 - p) * q_roll
}

fn solve_pair_one_die_layered(
    rules: PigRules,
    indexer: &StateIndexer,
    v_a: &mut [f64],
    v_b: &mut [f64],
    hold_a: Option<&[f64]>,
    hold_b: &[f64],
    _tol: f64,
) {
    let t = rules.target;
    let tu = t as usize;
    let max_sum = 2 * (t - 1);

    // Reusable per-turn-total affine coefficient buffers:
    //   v_a(i, j, k) = c_a[k] + d_a[k] * v_b(j, i, 0)
    //   v_b(j, i, k) = c_b[k] + d_b[k] * v_a(i, j, 0)
    let mut c_a = vec![0.0f64; tu];
    let mut d_a = vec![0.0f64; tu];
    let mut c_b = vec![0.0f64; tu];
    let mut d_b = vec![0.0f64; tu];
    let mut br_hold = vec![false; tu];

    for s in (0..=max_sum).rev() {
        let i_min = s.saturating_sub(t - 1);
        let i_max = s.min(t - 1);
        for i in i_min..=i_max {
            let j = s - i;
            let k_len_a = (t - i) as usize;
            let k_len_b = (t - j) as usize;

            // 1. B always plays a fixed policy `hold_b`, so compute B's exact affine
            //    representation `v_b(j, i, k) = c_b[k] + d_b[k] * x` in a single backwards pass.
            for k in (0..k_len_b).rev() {
                let ku = k as u16;
                let mut c_roll = 0.0f64;
                let mut d_roll = 1.0f64; // roll 1 -> v_a(i, j, 0) = x
                for r in 2..=6u16 {
                    let nk = ku + r;
                    if j + nk < t {
                        let nku = nk as usize;
                        c_roll += c_b[nku];
                        d_roll += d_b[nku];
                    }
                    // If j + nk >= t, B wins immediately => A's win prob is 0.0.
                }
                c_roll /= 6.0;
                d_roll /= 6.0;

                if k == 0 {
                    c_b[0] = c_roll;
                    d_b[0] = d_roll;
                } else {
                    let q_hold = if j + ku >= t {
                        0.0
                    } else {
                        v_a[indexer.encode(i, j + ku, 0)]
                    };
                    let p = hold_b[indexer.encode(j, i, ku)];
                    c_b[k] = p * q_hold + (1.0 - p) * c_roll;
                    d_b[k] = (1.0 - p) * d_roll;
                }
            }

            let cb0 = c_b[0];
            let db0 = d_b[0];

            // 2. Solve A's turn at `(i, j, *)` coupled with `y = cb0 + db0 * x`.
            let (x, y) = match hold_a {
                Some(ha) => {
                    // Fixed policy pair: single backwards pass + exact 2x2 linear solve.
                    for k in (0..k_len_a).rev() {
                        let ku = k as u16;
                        let mut c_roll = 0.0f64;
                        let mut d_roll = 1.0f64; // roll 1 -> v_b(j, i, 0) = y
                        for r in 2..=6u16 {
                            let nk = ku + r;
                            if i + nk >= t {
                                c_roll += 1.0;
                            } else {
                                let nku = nk as usize;
                                c_roll += c_a[nku];
                                d_roll += d_a[nku];
                            }
                        }
                        c_roll /= 6.0;
                        d_roll /= 6.0;

                        if k == 0 {
                            c_a[0] = c_roll;
                            d_a[0] = d_roll;
                        } else {
                            let q_hold = if i + ku >= t {
                                1.0
                            } else {
                                v_b[indexer.encode(j, i + ku, 0)]
                            };
                            let p = ha[indexer.encode(i, j, ku)];
                            c_a[k] = p * q_hold + (1.0 - p) * c_roll;
                            d_a[k] = (1.0 - p) * d_roll;
                        }
                    }
                    let denom = 1.0 - d_a[0] * db0;
                    let x = (c_a[0] + d_a[0] * cb0) / denom;
                    let y = cb0 + db0 * x;
                    (x, y)
                }
                None => {
                    // Exact Best Response for A via Howard Policy Iteration on the 1D fixed point:
                    // each policy step solves the exact 2x2 linear system, converging in ~2-4 steps
                    // to machine precision even when B plays extreme high-cycle policies (e.g. RollToWin).
                    for slot in &mut br_hold[..k_len_a] {
                        *slot = false;
                    }
                    let mut x;
                    let mut y;
                    let mut iter = 0usize;
                    loop {
                        iter += 1;
                        // Policy evaluation: exact affine pass for current `br_hold`.
                        for k in (0..k_len_a).rev() {
                            let ku = k as u16;
                            if k > 0 && br_hold[k] {
                                c_a[k] = if i + ku >= t {
                                    1.0
                                } else {
                                    v_b[indexer.encode(j, i + ku, 0)]
                                };
                                d_a[k] = 0.0;
                            } else {
                                let mut c_roll = 0.0f64;
                                let mut d_roll = 1.0f64;
                                for r in 2..=6u16 {
                                    let nk = ku + r;
                                    if i + nk >= t {
                                        c_roll += 1.0;
                                    } else {
                                        let nku = nk as usize;
                                        c_roll += c_a[nku];
                                        d_roll += d_a[nku];
                                    }
                                }
                                c_a[k] = c_roll / 6.0;
                                d_a[k] = d_roll / 6.0;
                            }
                        }
                        let denom = 1.0 - d_a[0] * db0;
                        x = (c_a[0] + d_a[0] * cb0) / denom;
                        y = cb0 + db0 * x;

                        // Policy improvement: check if greedy Bellman action changes at any k > 0.
                        let mut changed = false;
                        for k in (1..k_len_a).rev() {
                            let ku = k as u16;
                            let mut q_roll = y;
                            for r in 2..=6u16 {
                                let nk = ku + r;
                                if i + nk >= t {
                                    q_roll += 1.0;
                                } else {
                                    let nku = nk as usize;
                                    q_roll += c_a[nku] + d_a[nku] * y;
                                }
                            }
                            q_roll /= 6.0;
                            let q_hold = if i + ku >= t {
                                1.0
                            } else {
                                v_b[indexer.encode(j, i + ku, 0)]
                            };
                            let old_h = br_hold[k];
                            let new_h = if old_h {
                                q_hold + 1e-15 >= q_roll
                            } else {
                                q_hold > q_roll + 1e-15
                            };
                            if new_h != old_h {
                                br_hold[k] = new_h;
                                changed = true;
                            }
                        }
                        if !changed || iter >= 64 {
                            break;
                        }
                    }
                    (x, y)
                }
            };

            // 3. Materialize exact state values for `(i, j, *)` and `(j, i, *)`.
            for k in 0..k_len_a {
                v_a[indexer.encode(i, j, k as u16)] = c_a[k] + d_a[k] * y;
            }
            for k in 0..k_len_b {
                v_b[indexer.encode(j, i, k as u16)] = c_b[k] + d_b[k] * x;
            }
        }
    }
}

fn solve_pair_two_dice_global(
    rules: PigRules,
    indexer: &StateIndexer,
    v_a: &mut [f64],
    v_b: &mut [f64],
    hold_a: Option<&[f64]>,
    hold_b: &[f64],
    tol: f64,
) {
    let t = rules.target;
    let max_sum = 2 * (t - 1);
    for _ in 0..2_000 {
        let mut max_delta = 0.0f64;
        for s in (0..=max_sum).rev() {
            let i_min = s.saturating_sub(t - 1);
            let i_max = s.min(t - 1);
            for i in i_min..=i_max {
                let j = s - i;
                for k in (0..(t - i)).rev() {
                    let idx = indexer.encode(i, j, k);
                    let old = v_a[idx];
                    let new_v = backup_a_turn(rules, indexer, v_a, v_b, hold_a, i, j, k);
                    let d = (new_v - old).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                    v_a[idx] = new_v;
                }
                for k in (0..(t - j)).rev() {
                    let idx = indexer.encode(j, i, k);
                    let old = v_b[idx];
                    let new_v = backup_b_turn(rules, indexer, v_a, v_b, hold_b, j, i, k);
                    let d = (new_v - old).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                    v_b[idx] = new_v;
                }
            }
        }
        if max_delta <= tol {
            break;
        }
    }
}

fn compute_pair_residual(
    rules: PigRules,
    indexer: &StateIndexer,
    v_a: &[f64],
    v_b: &[f64],
    hold_a: Option<&[f64]>,
    hold_b: &[f64],
) -> f64 {
    let t = rules.target;
    let mut max_res = 0.0f64;
    for i in 0..t {
        for j in 0..t {
            for k in 0..(t - i) {
                let idx = indexer.encode(i, j, k);
                let target_a = backup_a_turn(rules, indexer, v_a, v_b, hold_a, i, j, k);
                let ra = (v_a[idx] - target_a).abs();
                if ra > max_res {
                    max_res = ra;
                }
            }
            for k in 0..(t - j) {
                let idx = indexer.encode(j, i, k);
                let target_b = backup_b_turn(rules, indexer, v_a, v_b, hold_b, j, i, k);
                let rb = (v_b[idx] - target_b).abs();
                if rb > max_res {
                    max_res = rb;
                }
            }
        }
    }
    max_res
}

/// Result of cross-checking the DP solver against an independent dense linear system solver
/// (`game_dp::solve_linear_system`) on a scaled-down Pig instance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearSystemCheck {
    pub rules: PigRules,
    pub num_states: usize,
    pub p0_win_dp: f64,
    pub p0_win_linear: f64,
    pub max_abs_diff: f64,
    pub bellman_residual: f64,
    pub passed: bool,
}

/// Verifies `solve_optimal(rules)` by fixing the derived optimal policy, building the exact
/// linear system `(I - P) v = r` over all `num_states` states, solving it via Gaussian
/// elimination, and comparing every single state value against the DP solution.
pub fn verify_against_linear_system(rules: PigRules, tol: f64) -> Result<LinearSystemCheck> {
    let sol = solve_optimal(rules, tol);
    let n = sol.indexer.num_states();
    let t = rules.target;

    let mut a = vec![vec![0.0f64; n]; n];
    let mut b = vec![0.0f64; n];

    for idx in 0..n {
        let s = sol.indexer.decode(idx);
        let (i, j, k) = (s.my_score, s.opp_score, s.turn_total);
        a[idx][idx] = 1.0;

        let do_hold = k > 0 && sol.hold_action[idx];
        if do_hold {
            // V(i, j, k) = 1 - V(j, i + k, 0)  =>  V(i, j, k) + V(j, i + k, 0) = 1
            if i + k >= t {
                b[idx] += 1.0;
            } else {
                let opp_idx = sol.indexer.encode(j, i + k, 0);
                a[idx][opp_idx] += 1.0;
                b[idx] += 1.0;
            }
        } else {
            match rules.variant {
                PigVariant::OneDie => {
                    // Roll 1: (1/6) * (1 - V(j, i, 0))
                    let opp_idx = sol.indexer.encode(j, i, 0);
                    a[idx][opp_idx] += 1.0 / 6.0;
                    b[idx] += 1.0 / 6.0;
                    for r in 2..=6u16 {
                        let nk = k + r;
                        if i + nk >= t {
                            b[idx] += 1.0 / 6.0;
                        } else {
                            let next_idx = sol.indexer.encode(i, j, nk);
                            a[idx][next_idx] -= 1.0 / 6.0;
                        }
                    }
                }
                PigVariant::TwoDice => {
                    // Snake eyes: (1/36) * (1 - V(j, 0, 0))
                    let opp_reset = sol.indexer.encode(j, 0, 0);
                    a[idx][opp_reset] += TWO_DICE_SNAKE_EYES_PROB;
                    b[idx] += TWO_DICE_SNAKE_EYES_PROB;
                    // Single 1: (10/36) * (1 - V(j, i, 0))
                    let opp_same = sol.indexer.encode(j, i, 0);
                    a[idx][opp_same] += TWO_DICE_SINGLE_ONE_PROB;
                    b[idx] += TWO_DICE_SINGLE_ONE_PROB;
                    for &(sum, prob) in &TWO_DICE_SUM_WEIGHTS {
                        let nk = k + sum;
                        if i + nk >= t {
                            b[idx] += prob;
                        } else {
                            let next_idx = sol.indexer.encode(i, j, nk);
                            a[idx][next_idx] -= prob;
                        }
                    }
                }
            }
        }
    }

    let exact_v = solve_linear_system(a, b)?;
    let max_diff = sol
        .values
        .iter()
        .zip(exact_v.iter())
        .map(|(&v_dp, &v_ex)| (v_dp - v_ex).abs())
        .fold(0.0f64, f64::max);
    let root = sol.indexer.encode(0, 0, 0);
    Ok(LinearSystemCheck {
        rules,
        num_states: n,
        p0_win_dp: sol.values[root],
        p0_win_linear: exact_v[root],
        max_abs_diff: max_diff,
        bellman_residual: sol.bellman_residual,
        passed: max_diff < 1e-10 && sol.bellman_residual < 1e-10,
    })
}

/// Convenience helper returning `PigAction` from `OptimalSolution`.
#[inline]
pub fn optimal_action(sol: &OptimalSolution, state: PigState) -> PigAction {
    sol.action(&sol.rules, state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pig_core::HoldAtPolicy;

    #[test]
    fn small_one_die_and_two_dice_match_exact_linear_system() {
        for rules in [
            PigRules::one_die(6),
            PigRules::one_die(10),
            PigRules::two_dice(6),
            PigRules::two_dice(10),
        ] {
            let check = verify_against_linear_system(rules, 1e-13).expect("linear check");
            assert!(
                check.passed,
                "linear check failed for {:?}: diff={}, res={}",
                rules, check.max_abs_diff, check.bellman_residual
            );
        }
    }

    #[test]
    fn standard_pig_100_matches_known_neller_presser_value_and_zero_exploitability() {
        let rules = PigRules::standard();
        let sol = solve_optimal(rules, 1e-13);
        assert!(sol.bellman_residual < 1e-12);
        // Exact standard 2-player Pig (T=100) first-player win probability is 0.530592725273746...
        let p0 = sol.p0_win_prob();
        assert!(
            (p0 - 0.530_592_725_274).abs() < 1e-10,
            "unexpected standard Pig P0 win prob: {p0}"
        );

        // Optimal vs Optimal must match p0 and 1-p0, and have 0 exploitability.
        let self_eval = evaluate_policy_pair(rules, &sol, &sol, 1e-12);
        assert!((self_eval.a_win_as_p0 - p0).abs() < 1e-11);
        assert!((self_eval.a_win_as_p1 - (1.0 - p0)).abs() < 1e-11);
        assert!((self_eval.a_win_avg - 0.5).abs() < 1e-11);

        let br = compute_exact_best_response(rules, &sol, 1e-12);
        assert!(
            br.exploitability < 1e-11,
            "optimal policy exploitability should be 0, got {}",
            br.exploitability
        );
    }

    #[test]
    fn hold_at_20_loses_to_optimal_and_is_more_exploitable_by_br() {
        let rules = PigRules::standard();
        let sol = solve_optimal(rules, 1e-12);
        let h20 = HoldAtPolicy::new(20);
        let vs_opt = evaluate_policy_pair(rules, &h20, &sol, 1e-12);
        let vs_br = compute_exact_best_response(rules, &h20, 1e-12);
        assert!(vs_opt.a_win_avg < 0.5);
        assert!(vs_br.policy_win_avg_vs_br <= vs_opt.a_win_avg + 1e-11);
        assert!(vs_br.exploitability > 0.005);
    }

    #[test]
    fn roll_to_win_vs_roll_to_win_converges_to_machine_precision() {
        for target in [100u16, 150] {
            let rules = PigRules::one_die(target);
            let rtw = HoldAtPolicy::new(target);
            let ev = evaluate_policy_pair(rules, &rtw, &rtw, 1e-12);
            assert!(
                ev.max_residual < 1e-12,
                "RollToWin vs RollToWin (T={target}) residual too large: {}",
                ev.max_residual
            );
            assert!(
                (ev.a_win_avg - 0.5).abs() < 1e-12,
                "Symmetric RollToWin avg win rate must be 0.5, got {}",
                ev.a_win_avg
            );
            let br = compute_exact_best_response(rules, &rtw, 1e-12);
            assert!(
                br.max_residual < 1e-12,
                "BR vs RollToWin (T={target}) residual too large: {}",
                br.max_residual
            );
        }
    }
}
