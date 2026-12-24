//! `continuation` subcommand: Fable §3.3 / §5.3 Loser-Opens Seat-Continuation Fixed-Point Experiment.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use ld_abs::{legal_actions, ActionMode};
use ld_cfr::{clamp_solver_threads, run_es_mccfr, MccfrConfig};
use ld_core::{
    derive_seed, CallModel, HandTable, Policy, PubState, Rules, Xoshiro256PlusPlus,
};
use ld_eval::{simulate_blueprint_selfplay, SummaryExport};
use ld_game::{
    create_a1_dense_table, recommended_a1_capacity, step_state, BlueprintPolicy,
    ContinuationPayoff, LiarsDiceGame, LiarsDiceState, Phase,
};
use ld_store::HashTable;
use serde::{Deserialize, Serialize};

use crate::io::{
    default_a2_capacity, validate_epochs, write_json_atomic, AbstractionArg, CallModelArg,
    LoadedBlueprint,
};

#[derive(Args, Debug, Clone)]
pub struct ContinuationArgs {
    /// Number of players (4..=8).
    #[arg(long, value_parser = clap::value_parser!(u8).range(4..=8))]
    pub p: u8,

    /// Calling rule model (`open` = OpenCw, `next` = NextOnly).
    #[arg(long, value_enum, default_value_t = CallModelArg::Open)]
    pub call_model: CallModelArg,

    /// Blueprint infoset abstraction (`a1` or `a2`).
    #[arg(long, value_enum, default_value_t = AbstractionArg::A1)]
    pub abstraction: AbstractionArg,

    /// Path to baseline single-round blueprint checkpoint `.bin`.
    #[arg(long)]
    pub baseline_blueprint: PathBuf,

    /// Path to baseline `SummaryExport` JSON containing baseline seat losses `L`.
    #[arg(long)]
    pub baseline_summary: PathBuf,

    /// Continuation discount factor `delta in [0, 1)`.
    #[arg(long, default_value_t = 0.99)]
    pub discount: f64,

    /// Number of fixed-point re-solve iterations.
    #[arg(long, default_value_t = 2)]
    pub fp_iters: usize,

    /// Wall-clock solve budget per fixed-point iteration in seconds.
    #[arg(long, default_value_t = 600.0)]
    pub solve_secs: f64,

    /// Self-play evaluation rounds per fixed-point iteration.
    #[arg(long, default_value_t = 20_000_000)]
    pub eval_rounds: u64,

    /// Worker threads (clamped strictly to <= 21).
    #[arg(long, default_value_t = 20)]
    pub threads: usize,

    /// Master RNG seed.
    #[arg(long, default_value_t = 8001)]
    pub seed: u64,

    /// Output path for `continuation_P{P}.json`.
    #[arg(long)]
    pub out: PathBuf,

    /// Optional max iterations per fixed-point solve (default 400_000_000).
    #[arg(long, default_value_t = 400_000_000)]
    pub solve_iterations: u64,

    /// Optional Linear-CFR epochs per fixed-point solve (default 200).
    #[arg(long, default_value_t = 200)]
    pub epochs: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyShiftMetrics {
    /// Hand-probability-weighted L1 distance across all canonical opening hands.
    pub opening_l1_shift: f64,
    /// Half of `opening_l1_shift` (total variation distance).
    pub opening_tv_shift: f64,
    /// Worst-case per-hand opening L1 distance.
    pub opening_max_hand_l1: f64,
    /// On-policy expected `|P_cont(Call | s) - P_base(Call | s)|` over all calling decisions.
    pub calling_l1_shift: f64,
    /// On-policy expected `|P_cont(Call | s) - P_base(Call | s)|` over Next-seat decisions (`role == 1`).
    pub next_calling_l1_shift: f64,
    /// On-policy expected `|P_cont(Call | s) - P_base(Call | s)|` over OOT decisions (`role >= 2`).
    pub oot_calling_l1_shift: f64,
    /// On-policy expected full-action-distribution L1 distance over all calling/raising decisions.
    pub calling_full_dist_l1_shift: f64,
    /// Number of sampled decision nodes used to estimate calling shifts.
    pub sampled_calling_decisions: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinuationIterResult {
    pub iter: usize,
    pub input_seat_losses: Vec<f64>,
    pub seat_values_v: Vec<f64>,
    pub seat_values_sum: f64,
    pub solve_iterations_done: u64,
    pub solve_elapsed_secs: f64,
    pub updated_seat_losses: Vec<f64>,
    pub updated_seat_loss_se: Vec<f64>,
    pub updated_seat_values_v: Vec<f64>,
    pub max_v_fixed_point_diff: f64,
    pub max_seat_loss_shift_vs_baseline: f64,
    pub max_seat_loss_shift_vs_prev: f64,
    pub strategy_shift: StrategyShiftMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContinuationReport {
    pub p: u8,
    pub call_model: CallModel,
    pub discount: f64,
    pub fp_iters: usize,
    pub baseline_seat_losses: Vec<f64>,
    pub baseline_seat_values_v: Vec<f64>,
    pub iterations: Vec<ContinuationIterResult>,
}

/// Solves the exact loser-opens circulant linear system `(I - delta * C) V = L - 1/P`
/// via Gaussian elimination with partial pivoting, where `C[s][r] = L[(s + P - r) % P]`.
///
/// Asserts that `|sum(V)| < 1e-10`.
pub fn solve_continuation_values(seat_losses: &[f64], discount: f64) -> Result<Vec<f64>> {
    let p = seat_losses.len();
    if !(2..=8).contains(&p) {
        bail!("seat_losses length ({p}) must be in 2..=8");
    }
    if !discount.is_finite() || !(0.0..1.0).contains(&discount) {
        bail!("discount ({discount}) must be finite and in [0.0, 1.0)");
    }

    let loss_sum: f64 = seat_losses.iter().copied().sum();
    if !loss_sum.is_finite() || loss_sum <= 0.0 {
        bail!("seat_losses must have finite positive sum, got {loss_sum}");
    }
    for (s, &l) in seat_losses.iter().enumerate() {
        if !l.is_finite() || l < 0.0 {
            bail!("seat_losses[{s}] ({l}) must be finite and non-negative");
        }
    }

    // Normalize `L` to exact probability simplex so tiny JSON/MC drift does not amplify by 1/(1-delta).
    let l_norm: Vec<f64> = seat_losses.iter().map(|&l| l / loss_sum).collect();
    let inv_p = 1.0 / (p as f64);
    let mut eps: Vec<f64> = l_norm.iter().map(|&l| l - inv_p).collect();
    let eps_mean = eps.iter().sum::<f64>() / (p as f64);
    for e in &mut eps {
        *e -= eps_mean;
    }

    // Build augmented matrix [I - delta * C | eps], with C[s][r] = L[(s + P - r) % P].
    let mut aug = vec![vec![0.0f64; p + 1]; p];
    for (s, row) in aug.iter_mut().enumerate() {
        for (r, cell) in row.iter_mut().enumerate().take(p) {
            let idx = (s + p - r) % p;
            let eye = if s == r { 1.0 } else { 0.0 };
            *cell = eye - discount * l_norm[idx];
        }
        row[p] = eps[s];
    }

    // Gaussian elimination with partial pivoting.
    for col in 0..p {
        let mut piv_row = col;
        let mut piv_abs = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let cand = row[col].abs();
            if cand > piv_abs {
                piv_abs = cand;
                piv_row = r;
            }
        }
        if piv_abs < 1e-15 {
            bail!(
                "singular circulant continuation system at column {col} (pivot={piv_abs:.3e}, discount={discount})"
            );
        }
        if piv_row != col {
            aug.swap(col, piv_row);
        }

        let piv = aug[col][col];
        let (head, tail) = aug.split_at_mut(col + 1);
        let pivot_row = &head[col];
        for row in tail.iter_mut() {
            let factor = row[col] / piv;
            row[col] = 0.0;
            for (dst, &above) in row[(col + 1)..=p].iter_mut().zip(&pivot_row[(col + 1)..=p]) {
                *dst -= factor * above;
            }
        }
    }

    // Back-substitution.
    let mut v = vec![0.0f64; p];
    for r in (0..p).rev() {
        let mut rhs = aug[r][p];
        for c in (r + 1)..p {
            rhs -= aug[r][c] * v[c];
        }
        v[r] = rhs / aug[r][r];
    }

    let v_sum: f64 = v.iter().sum();
    if v_sum.abs() >= 1e-10 {
        bail!(
            "continuation value vector failed zero-sum invariant: sum(V) = {v_sum:.3e} >= 1e-10 (V={v:?})"
        );
    }

    Ok(v)
}

fn measure_strategy_shift(
    rules: &Rules,
    baseline: &dyn Policy,
    cont: &dyn Policy,
    sample_rounds: u64,
    seed: u64,
) -> StrategyShiftMetrics {
    let hands = HandTable::new(rules.dice, rules.faces);

    // 1. Exact weighted opening L1 shift over all canonical hand classes.
    let open_pub = PubState::new_round();
    let open_actions = legal_actions(rules, &open_pub, 0, ActionMode::Abstract);
    let n_open = open_actions.len();
    let mut p_base = vec![0.0f64; n_open];
    let mut p_cont = vec![0.0f64; n_open];

    let mut opening_l1_shift = 0.0;
    let mut opening_max_hand_l1 = 0.0f64;

    for hc in hands.classes() {
        baseline.action_probs(
            rules,
            &open_pub,
            0,
            hc.id,
            open_actions.as_slice(),
            &mut p_base,
        );
        cont.action_probs(
            rules,
            &open_pub,
            0,
            hc.id,
            open_actions.as_slice(),
            &mut p_cont,
        );
        let hand_l1: f64 = p_base
            .iter()
            .zip(&p_cont)
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        opening_l1_shift += hc.prob * hand_l1;
        if hand_l1 > opening_max_hand_l1 {
            opening_max_hand_l1 = hand_l1;
        }
    }

    // 2. On-policy calling/raising L1 shift evaluated on identical states sampled under baseline play.
    let mut rng = Xoshiro256PlusPlus::from_derived(seed, rules.p, 0, 0xC071);
    let mut base_buf = [0.0f64; 256];
    let mut cont_buf = [0.0f64; 256];

    let mut total_call_l1 = 0.0;
    let mut total_full_l1 = 0.0;
    let mut total_call_decisions = 0u64;

    let mut next_call_l1 = 0.0;
    let mut next_decisions = 0u64;

    let mut oot_call_l1 = 0.0;
    let mut oot_decisions = 0u64;

    let p_usize = rules.p as usize;
    for _ in 0..sample_rounds {
        let deal = hands.deal_all(p_usize, &mut rng);
        let mut state = LiarsDiceState::new_round(deal);
        loop {
            match state.phase {
                Phase::Terminal { .. } => break,
                Phase::Opening | Phase::NextDecision | Phase::OotPolling { .. } => {
                    let seat = state.current_seat(rules);
                    let hand = deal[seat as usize];
                    let actions = legal_actions(rules, &state.pub_state, seat, ActionMode::Abstract);
                    let n_act = actions.len();
                    let chosen = if n_act == 1 {
                        actions[0]
                    } else {
                        baseline.action_probs(
                            rules,
                            &state.pub_state,
                            seat,
                            hand,
                            actions.as_slice(),
                            &mut base_buf[..n_act],
                        );
                        if state.pub_state.standing.is_some() {
                            cont.action_probs(
                                rules,
                                &state.pub_state,
                                seat,
                                hand,
                                actions.as_slice(),
                                &mut cont_buf[..n_act],
                            );
                            // Action index 0 is always Action::Call when standing.is_some().
                            let call_diff = (cont_buf[0] - base_buf[0]).abs();
                            let full_l1: f64 = base_buf[..n_act]
                                .iter()
                                .zip(&cont_buf[..n_act])
                                .map(|(&a, &b)| (a - b).abs())
                                .sum();
                            total_call_l1 += call_diff;
                            total_full_l1 += full_l1;
                            total_call_decisions += 1;

                            let role = state.pub_state.role_of(rules, seat);
                            if role == 1 {
                                next_call_l1 += call_diff;
                                next_decisions += 1;
                            } else if role >= 2 {
                                oot_call_l1 += call_diff;
                                oot_decisions += 1;
                            }
                        }
                        let idx = rng.sample_categorical(&base_buf[..n_act]);
                        actions[idx]
                    };
                    state = step_state(&state, rules, &hands, chosen);
                }
            }
        }
    }

    let safe_div = |num: f64, den: u64| -> f64 {
        if den == 0 {
            0.0
        } else {
            num / (den as f64)
        }
    };

    StrategyShiftMetrics {
        opening_l1_shift,
        opening_tv_shift: 0.5 * opening_l1_shift,
        opening_max_hand_l1,
        calling_l1_shift: safe_div(total_call_l1, total_call_decisions),
        next_calling_l1_shift: safe_div(next_call_l1, next_decisions),
        oot_calling_l1_shift: safe_div(oot_call_l1, oot_decisions),
        calling_full_dist_l1_shift: safe_div(total_full_l1, total_call_decisions),
        sampled_calling_decisions: total_call_decisions,
    }
}

pub fn run_continuation(args: &ContinuationArgs) -> Result<()> {
    validate_epochs(args.epochs)?;
    let call_model = args.call_model.to_call_model();
    let rules = Rules::standard(args.p, call_model);
    let threads = clamp_solver_threads(args.threads);

    let baseline_bp = LoadedBlueprint::load(&args.baseline_blueprint, rules, args.abstraction)?;

    let summary_raw = fs::read_to_string(&args.baseline_summary).with_context(|| {
        format!(
            "failed to read baseline summary {}",
            args.baseline_summary.display()
        )
    })?;
    let baseline_summary: SummaryExport =
        serde_json::from_str(&summary_raw).with_context(|| {
            format!(
                "failed to parse baseline summary {}",
                args.baseline_summary.display()
            )
        })?;

    if baseline_summary.p != args.p || baseline_summary.call_model != call_model {
        bail!(
            "baseline summary {} has (P={}, {:?}), expected (P={}, {:?})",
            args.baseline_summary.display(),
            baseline_summary.p,
            baseline_summary.call_model,
            args.p,
            call_model
        );
    }
    if baseline_summary.selfplay.seat_losses.len() != args.p as usize {
        bail!(
            "baseline summary seat_losses length ({}) != P ({})",
            baseline_summary.selfplay.seat_losses.len(),
            args.p
        );
    }

    let baseline_losses = baseline_summary.selfplay.seat_losses.clone();
    let baseline_v = solve_continuation_values(&baseline_losses, args.discount)?;

    let mut current_losses = baseline_losses.clone();
    let mut iterations = Vec::with_capacity(args.fp_iters);
    let shift_sample_rounds = args.eval_rounds.clamp(1_000, 200_000);

    for k in 1..=args.fp_iters {
        let v = solve_continuation_values(&current_losses, args.discount)?;
        let v_sum: f64 = v.iter().sum();
        let cont = ContinuationPayoff::from_slice(args.discount, &v);

        let key_mode = args.abstraction.to_key_mode();
        let game = LiarsDiceGame::new(rules, key_mode, ActionMode::Abstract).with_continuation(cont);

        let solve_cfg = MccfrConfig {
            total_iterations: args.solve_iterations,
            num_epochs: args.epochs,
            num_threads: threads,
            master_seed: derive_seed(args.seed, args.p, k as u32, 0xC072),
            p_tag: args.p,
            time_limit_secs: if args.solve_secs.is_finite() && args.solve_secs > 0.0 {
                Some(args.solve_secs)
            } else {
                None
            },
            ..MccfrConfig::default()
        };

        let eval_seed = derive_seed(args.seed, args.p, k as u32, 0xC073);
        let shift_seed = derive_seed(args.seed, args.p, k as u32, 0xC074);

        let (solve_stats, sp_stats, strategy_shift) = match args.abstraction {
            AbstractionArg::A1 => {
                let (max_rows, cap_floats) = recommended_a1_capacity(&rules);
                let table = create_a1_dense_table(&rules, max_rows, cap_floats);
                let run = run_es_mccfr(&game, &table, &solve_cfg, |_, _, _| {});
                let cont_bp = BlueprintPolicy::from_game(table, &game);
                let sp = simulate_blueprint_selfplay(
                    &cont_bp,
                    ActionMode::Abstract,
                    args.eval_rounds,
                    threads,
                    eval_seed,
                );
                let shift = measure_strategy_shift(
                    &rules,
                    baseline_bp.as_policy(),
                    &cont_bp,
                    shift_sample_rounds,
                    shift_seed,
                );
                (run, sp, shift)
            }
            AbstractionArg::A2 => {
                let (buckets, max_rows, cap_floats) = default_a2_capacity(args.p);
                let table = HashTable::new(buckets, max_rows, cap_floats);
                let run = run_es_mccfr(&game, &table, &solve_cfg, |_, _, _| {});
                let cont_bp = BlueprintPolicy::from_game(table, &game);
                let sp = simulate_blueprint_selfplay(
                    &cont_bp,
                    ActionMode::Abstract,
                    args.eval_rounds,
                    threads,
                    eval_seed,
                );
                let shift = measure_strategy_shift(
                    &rules,
                    baseline_bp.as_policy(),
                    &cont_bp,
                    shift_sample_rounds,
                    shift_seed,
                );
                (run, sp, shift)
            }
        };

        let updated_v = solve_continuation_values(&sp_stats.seat_losses, args.discount)?;
        let max_v_diff = v
            .iter()
            .zip(&updated_v)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_loss_shift_base = sp_stats
            .seat_losses
            .iter()
            .zip(&baseline_losses)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_loss_shift_prev = sp_stats
            .seat_losses
            .iter()
            .zip(&current_losses)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        println!(
            "Continuation FP iter {k}/{}: iters={}, secs={:.2}, max_loss_shift_base={:.5}, max_v_diff={:.5}, open_L1={:.5}, call_L1={:.5}",
            args.fp_iters,
            solve_stats.iterations_done,
            solve_stats.elapsed_secs,
            max_loss_shift_base,
            max_v_diff,
            strategy_shift.opening_l1_shift,
            strategy_shift.calling_l1_shift
        );

        let iter_res = ContinuationIterResult {
            iter: k,
            input_seat_losses: current_losses,
            seat_values_v: v,
            seat_values_sum: v_sum,
            solve_iterations_done: solve_stats.iterations_done,
            solve_elapsed_secs: solve_stats.elapsed_secs,
            updated_seat_losses: sp_stats.seat_losses.clone(),
            updated_seat_loss_se: sp_stats.seat_loss_se,
            updated_seat_values_v: updated_v,
            max_v_fixed_point_diff: max_v_diff,
            max_seat_loss_shift_vs_baseline: max_loss_shift_base,
            max_seat_loss_shift_vs_prev: max_loss_shift_prev,
            strategy_shift,
        };
        current_losses = sp_stats.seat_losses;
        iterations.push(iter_res);
    }

    let report = ContinuationReport {
        p: args.p,
        call_model,
        discount: args.discount,
        fp_iters: args.fp_iters,
        baseline_seat_losses: baseline_losses,
        baseline_seat_values_v: baseline_v,
        iterations,
    };

    write_json_atomic(&args.out, &report)?;
    println!("Wrote continuation report to {}", args.out.display());

    Ok(())
}
