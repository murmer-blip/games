//! `tiny` verification subcommand: Kuhn poker ES-MCCFR, Tiny T2 exact CFR+ & ES-MCCFR,
//! and Tiny T3 (`OpenCw` & `NextOnly`) exact CFR+, ES-MCCFR, and LBR vs Exact BR.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use clap::Args;
use ld_abs::{ActionMode, FallbackPolicy};
use game_cfr::{
    clamp_solver_threads, evaluate_kuhn, extract_kuhn_strategy, run_es_mccfr, Game, KuhnPoker,
    MccfrConfig, KUHN_GAME_VALUE_P0,
};
use ld_core::{CallModel, HandId, Rules};
use ld_eval::{train_lbr_seat, LbrConfig};
use ld_exact::{
    eval_call_rates, eval_exact_strategy, eval_seat_policy_against_exact,
    exact_strategy_from_policy, solve_cfr_plus_detailed, ExactGame, ExactStrategy,
};
use ld_game::{BlueprintPolicy, KeyMode, LiarsDiceGame, StoreRef};
use game_store::HashTable;
use serde::{Deserialize, Serialize};

use crate::io::write_json_atomic;

/// Exact LP equilibrium P0 loss for Tiny T2 (`38 / 81`).
const TINY_T2_EXACT_P0_LOSS: f64 = 38.0 / 81.0;

/// Exact & MCCFR verification acceptance thresholds.
const KUHN_EXPLOIT_BAR: f64 = 1e-3;
const KUHN_EV_ERR_BAR: f64 = 1e-3;
const T2_CFR_PLUS_BAR: f64 = 1e-4;
const T2_MCCFR_BAR: f64 = 2e-3;
const T3_NASH_CONV_BAR: f64 = 0.01;
const T3_LBR_RECOVERY_BAR: f64 = 0.90;

#[derive(Args, Debug, Clone)]
pub struct TinyArgs {
    /// Worker threads for ES-MCCFR & LBR (clamped strictly to <= 21).
    #[arg(long, default_value_t = 8)]
    pub threads: usize,

    /// Base master RNG seed.
    #[arg(long, default_value_t = 2026)]
    pub seed: u64,

    /// Optional path to write the JSON verification report.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KuhnSummary {
    pub iterations: u64,
    pub ev_p0: f64,
    pub exact_ev_p0: f64,
    pub ev_p0_abs_err: f64,
    pub nash_conv: f64,
    pub exploitability: f64,
    pub elapsed_secs: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyT2Summary {
    pub exact_lp_p0_loss: f64,
    pub cfr_plus_iters: usize,
    pub cfr_plus_p0_loss: f64,
    pub cfr_plus_exploitability: f64,
    pub cfr_plus_nash_conv: f64,
    pub cfr_plus_secs: f64,
    pub mccfr_iters: u64,
    pub mccfr_p0_loss: f64,
    pub mccfr_exploitability: f64,
    pub mccfr_nash_conv: f64,
    pub mccfr_secs: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyT3LbrSeatCheck {
    pub seat: u8,
    pub exact_br_gain: f64,
    pub lbr_exact_gain: f64,
    pub lbr_crn_gain: f64,
    pub lbr_crn_se: f64,
    pub recovery_fraction: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyT3Summary {
    pub call_model: CallModel,
    pub cfr_plus_iters: usize,
    pub cfr_plus_seat_losses: Vec<f64>,
    pub cfr_plus_nash_conv: f64,
    pub cfr_plus_oot_call_rate: f64,
    pub cfr_plus_secs: f64,
    pub mccfr_iters: u64,
    pub mccfr_seat_losses: Vec<f64>,
    pub mccfr_nash_conv: f64,
    pub mccfr_oot_call_rate: f64,
    pub mccfr_secs: f64,
    pub lbr_vs_exact_seats: Vec<TinyT3LbrSeatCheck>,
    pub min_lbr_recovery_fraction: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TinyVerificationReport {
    pub threads_used: usize,
    pub kuhn: KuhnSummary,
    pub tiny_t2: TinyT2Summary,
    pub tiny_t3_open: TinyT3Summary,
    pub tiny_t3_next: TinyT3Summary,
    pub all_passed: bool,
    pub failures: Vec<String>,
}

fn exact_strategy_from_blueprint<B: StoreRef>(
    exact_game: &ExactGame,
    policy: &BlueprintPolicy<B>,
) -> ExactStrategy {
    let num_hands = exact_game.num_hands();
    let mut probs = vec![0.0f64; exact_game.total_strategy_entries];

    for node in &exact_game.decision_nodes {
        let k = node.actions.len();
        for h in 0..num_hands {
            let start = node.prob_offset + h * k;
            let dst = &mut probs[start..start + k];
            policy.action_probs_with_hit(
                &node.pub_state,
                Some(node.bid_mask as u16),
                node.seat,
                HandId(h as u8),
                &node.actions,
                dst,
            );
        }
    }

    ExactStrategy::from_raw(exact_game, probs)
}

fn run_kuhn_check(_threads: usize, seed: u64) -> KuhnSummary {
    let t0 = Instant::now();
    let store = HashTable::with_max_rows(64, 64 * 4);
    // Kuhn has only 12 infosets; running 1M single-threaded iterations takes ~40ms with zero
    // Hogwild contention and guarantees deterministic bit-reproducible convergence (< 5e-4).
    let cfg = MccfrConfig {
        total_iterations: 1_000_000,
        num_epochs: 200,
        num_threads: 1,
        master_seed: seed,
        p_tag: 0,
        ..MccfrConfig::default()
    };
    let stats = run_es_mccfr(&KuhnPoker, &store, &cfg, |_, _, _| {});
    let strat = extract_kuhn_strategy(&store);
    let eval = evaluate_kuhn(&strat);
    let ev_p0_abs_err = (eval.ev_p0 - KUHN_GAME_VALUE_P0).abs();
    let passed = eval.exploitability < KUHN_EXPLOIT_BAR && ev_p0_abs_err < KUHN_EV_ERR_BAR;

    KuhnSummary {
        iterations: stats.iterations_done,
        ev_p0: eval.ev_p0,
        exact_ev_p0: KUHN_GAME_VALUE_P0,
        ev_p0_abs_err,
        nash_conv: eval.nash_conv,
        exploitability: eval.exploitability,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        passed,
    }
}

fn run_tiny_t2_check(threads: usize, seed: u64) -> TinyT2Summary {
    let rules = Rules::tiny_t2();
    let exact_game = ExactGame::new(rules);

    // 1. Exact CFR+
    let t_cfr = Instant::now();
    let cfr_iters = 1_000usize;
    let cfr_res = solve_cfr_plus_detailed(&exact_game, cfr_iters);
    let cfr_secs = t_cfr.elapsed().as_secs_f64();
    let cfr_exploit = cfr_res.nash_conv * 0.5;

    // 2. Full-history ES-MCCFR
    let t_mc = Instant::now();
    let game = LiarsDiceGame::new(rules, KeyMode::FullHistoryHash, ActionMode::FullLegal);
    let max_rows = exact_game.num_infosets() + 64;
    let store = Arc::new(HashTable::with_max_rows(
        max_rows,
        max_rows * game.max_actions() * 2,
    ));
    let mc_cfg = MccfrConfig {
        total_iterations: 2_000_000,
        num_epochs: 200,
        num_threads: threads,
        master_seed: seed.wrapping_add(202_602),
        p_tag: 2,
        ..MccfrConfig::default()
    };
    let mc_stats = run_es_mccfr(&game, store.as_ref(), &mc_cfg, |_, _, _| {});
    let bp = BlueprintPolicy::from_game(Arc::clone(&store), &game);
    let exact_strat = exact_strategy_from_blueprint(&exact_game, &bp);
    let mc_eval = eval_exact_strategy(&exact_game, &exact_strat);
    let mc_secs = t_mc.elapsed().as_secs_f64();
    let mc_exploit = mc_eval.nash_conv * 0.5;

    let passed = cfr_exploit < T2_CFR_PLUS_BAR
        && (cfr_res.seat_losses[0] - TINY_T2_EXACT_P0_LOSS).abs() < T2_CFR_PLUS_BAR
        && mc_exploit < T2_MCCFR_BAR
        && (mc_eval.seat_losses[0] - TINY_T2_EXACT_P0_LOSS).abs() < T2_MCCFR_BAR;

    TinyT2Summary {
        exact_lp_p0_loss: TINY_T2_EXACT_P0_LOSS,
        cfr_plus_iters: cfr_iters,
        cfr_plus_p0_loss: cfr_res.seat_losses[0],
        cfr_plus_exploitability: cfr_exploit,
        cfr_plus_nash_conv: cfr_res.nash_conv,
        cfr_plus_secs: cfr_secs,
        mccfr_iters: mc_stats.iterations_done,
        mccfr_p0_loss: mc_eval.seat_losses[0],
        mccfr_exploitability: mc_exploit,
        mccfr_nash_conv: mc_eval.nash_conv,
        mccfr_secs: mc_secs,
        passed,
    }
}

fn run_tiny_t3_check(call_model: CallModel, threads: usize, seed: u64) -> TinyT3Summary {
    let rules = Rules::tiny_t3(call_model);
    let exact_game = ExactGame::new(rules);

    // 1. Exact CFR+
    let t_cfr = Instant::now();
    let cfr_iters = 1_500usize;
    let cfr_res = solve_cfr_plus_detailed(&exact_game, cfr_iters);
    let (_, cfr_oot_rate) = eval_call_rates(&exact_game, &cfr_res.strategy);
    let cfr_secs = t_cfr.elapsed().as_secs_f64();

    // 2. Full-history ES-MCCFR
    let t_mc = Instant::now();
    let game = LiarsDiceGame::new(rules, KeyMode::FullHistoryHash, ActionMode::FullLegal);
    let max_rows = exact_game.num_infosets() + 64;
    let store = Arc::new(HashTable::with_max_rows(
        max_rows,
        max_rows * game.max_actions() * 2,
    ));
    let mc_cfg = MccfrConfig {
        total_iterations: 600_000,
        num_epochs: 150,
        num_threads: threads,
        master_seed: seed,
        p_tag: 3,
        ..MccfrConfig::default()
    };
    let mc_stats = run_es_mccfr(&game, store.as_ref(), &mc_cfg, |_, _, _| {});
    let bp = BlueprintPolicy::from_game(Arc::clone(&store), &game);
    let mc_strat = exact_strategy_from_blueprint(&exact_game, &bp);
    let mc_eval = eval_exact_strategy(&exact_game, &mc_strat);
    let (_, mc_oot_rate) = eval_call_rates(&exact_game, &mc_strat);
    let mc_secs = t_mc.elapsed().as_secs_f64();

    // 3. LBR vs Exact BR validation (on FallbackPolicy so exact BR gains are large & well-conditioned).
    let fallback = FallbackPolicy::for_rules(&rules);
    let fb_exact_strat = exact_strategy_from_policy(&exact_game, &fallback);
    let fb_exact_eval = eval_exact_strategy(&exact_game, &fb_exact_strat);

    let lbr_cfg = LbrConfig {
        key_mode: KeyMode::FullHistoryHash,
        deviator_action_mode: ActionMode::FullLegal,
        opponent_action_mode: ActionMode::FullLegal,
        train_iterations: 200_000,
        time_limit_secs: None,
        num_epochs: 100,
        eval_rounds: 300_000,
        num_threads: threads,
        master_seed: seed.wrapping_add(0x7777_0001),
        hash_buckets: 1 << 16,
        max_rows: 32_768,
        capacity_floats: 1_000_000,
    };

    let mut lbr_seats = Vec::with_capacity(3);
    let mut min_recovery = f64::INFINITY;
    let mut all_lbr_passed = true;

    for seat in 0..3usize {
        let exact_br_gain = fb_exact_eval.br_gains[seat];
        let (lbr_policy, lbr_res) = train_lbr_seat(&rules, seat as u8, &fallback, &lbr_cfg);
        let lbr_exact_loss =
            eval_seat_policy_against_exact(&exact_game, seat, &lbr_policy, &fallback);
        let lbr_exact_gain = fb_exact_eval.seat_losses[seat] - lbr_exact_loss;
        let recovery = if exact_br_gain > 1e-12 {
            lbr_exact_gain / exact_br_gain
        } else {
            1.0
        };
        if recovery < min_recovery {
            min_recovery = recovery;
        }
        let seat_passed =
            recovery >= T3_LBR_RECOVERY_BAR && lbr_exact_gain <= exact_br_gain + 1e-9;
        if !seat_passed {
            all_lbr_passed = false;
        }
        lbr_seats.push(TinyT3LbrSeatCheck {
            seat: seat as u8,
            exact_br_gain,
            lbr_exact_gain,
            lbr_crn_gain: lbr_res.gain,
            lbr_crn_se: lbr_res.gain_se,
            recovery_fraction: recovery,
            passed: seat_passed,
        });
    }

    let passed = cfr_res.nash_conv < T3_NASH_CONV_BAR
        && mc_eval.nash_conv < T3_NASH_CONV_BAR
        && all_lbr_passed;

    TinyT3Summary {
        call_model,
        cfr_plus_iters: cfr_iters,
        cfr_plus_seat_losses: cfr_res.seat_losses,
        cfr_plus_nash_conv: cfr_res.nash_conv,
        cfr_plus_oot_call_rate: cfr_oot_rate,
        cfr_plus_secs: cfr_secs,
        mccfr_iters: mc_stats.iterations_done,
        mccfr_seat_losses: mc_eval.seat_losses,
        mccfr_nash_conv: mc_eval.nash_conv,
        mccfr_oot_call_rate: mc_oot_rate,
        mccfr_secs: mc_secs,
        lbr_vs_exact_seats: lbr_seats,
        min_lbr_recovery_fraction: min_recovery,
        passed,
    }
}

pub fn run_tiny(args: &TinyArgs) -> Result<()> {
    let threads = clamp_solver_threads(args.threads);
    let kuhn = run_kuhn_check(threads, args.seed);
    let tiny_t2 = run_tiny_t2_check(threads, args.seed);
    let tiny_t3_open = run_tiny_t3_check(
        CallModel::OpenCw,
        threads,
        args.seed.wrapping_add(2_026_031),
    );
    let tiny_t3_next = run_tiny_t3_check(
        CallModel::NextOnly,
        threads,
        args.seed.wrapping_add(2_026_032),
    );

    let mut failures = Vec::new();
    if !kuhn.passed {
        failures.push(format!(
            "Kuhn ES-MCCFR failed: exploit={:.6} (bar < {KUHN_EXPLOIT_BAR}), ev_p0_err={:.6} (bar < {KUHN_EV_ERR_BAR})",
            kuhn.exploitability, kuhn.ev_p0_abs_err
        ));
    }
    if !tiny_t2.passed {
        failures.push(format!(
            "Tiny T2 failed: cfr_exploit={:.6}, cfr_p0_err={:.6} (bar < {T2_CFR_PLUS_BAR}), mccfr_exploit={:.6}, mccfr_p0_err={:.6} (bar < {T2_MCCFR_BAR})",
            tiny_t2.cfr_plus_exploitability,
            (tiny_t2.cfr_plus_p0_loss - TINY_T2_EXACT_P0_LOSS).abs(),
            tiny_t2.mccfr_exploitability,
            (tiny_t2.mccfr_p0_loss - TINY_T2_EXACT_P0_LOSS).abs()
        ));
    }
    if !tiny_t3_open.passed {
        failures.push(format!(
            "Tiny T3 OpenCw failed: cfr_nc={:.6}, mccfr_nc={:.6} (bar < {T3_NASH_CONV_BAR}), min_lbr_rec={:.2}% (bar >= 90%)",
            tiny_t3_open.cfr_plus_nash_conv,
            tiny_t3_open.mccfr_nash_conv,
            tiny_t3_open.min_lbr_recovery_fraction * 100.0
        ));
    }
    if !tiny_t3_next.passed {
        failures.push(format!(
            "Tiny T3 NextOnly failed: cfr_nc={:.6}, mccfr_nc={:.6} (bar < {T3_NASH_CONV_BAR}), min_lbr_rec={:.2}% (bar >= 90%)",
            tiny_t3_next.cfr_plus_nash_conv,
            tiny_t3_next.mccfr_nash_conv,
            tiny_t3_next.min_lbr_recovery_fraction * 100.0
        ));
    }

    let report = TinyVerificationReport {
        threads_used: threads,
        kuhn,
        tiny_t2,
        tiny_t3_open,
        tiny_t3_next,
        all_passed: failures.is_empty(),
        failures,
    };

    // Clean summary table
    println!("=== Phase 0 Tiny Verification Summary (threads={threads}) ===");
    println!(
        "{:<26} | {:<18} | {:<18} | {:<10} | Status",
        "Benchmark", "Primary Metric", "Secondary", "Time (s)"
    );
    println!("{}", "-".repeat(86));
    println!(
        "{:<26} | exploit={:<10.6} | ev_err={:<11.6} | {:<10.3} | {}",
        "Kuhn ES-MCCFR",
        report.kuhn.exploitability,
        report.kuhn.ev_p0_abs_err,
        report.kuhn.elapsed_secs,
        if report.kuhn.passed { "PASS" } else { "FAIL" }
    );
    let t2_cfr_passed = report.tiny_t2.cfr_plus_exploitability < T2_CFR_PLUS_BAR
        && (report.tiny_t2.cfr_plus_p0_loss - TINY_T2_EXACT_P0_LOSS).abs() < T2_CFR_PLUS_BAR;
    let t2_mc_passed = report.tiny_t2.mccfr_exploitability < T2_MCCFR_BAR
        && (report.tiny_t2.mccfr_p0_loss - TINY_T2_EXACT_P0_LOSS).abs() < T2_MCCFR_BAR;
    println!(
        "{:<26} | exploit={:<10.6} | p0_loss={:<10.6} | {:<10.3} | {}",
        "Tiny T2 Exact CFR+",
        report.tiny_t2.cfr_plus_exploitability,
        report.tiny_t2.cfr_plus_p0_loss,
        report.tiny_t2.cfr_plus_secs,
        if t2_cfr_passed { "PASS" } else { "FAIL" }
    );
    println!(
        "{:<26} | exploit={:<10.6} | p0_loss={:<10.6} | {:<10.3} | {}",
        "Tiny T2 ES-MCCFR",
        report.tiny_t2.mccfr_exploitability,
        report.tiny_t2.mccfr_p0_loss,
        report.tiny_t2.mccfr_secs,
        if t2_mc_passed { "PASS" } else { "FAIL" }
    );
    for (label, t3) in [
        ("Tiny T3 OpenCw", &report.tiny_t3_open),
        ("Tiny T3 NextOnly", &report.tiny_t3_next),
    ] {
        println!(
            "{:<26} | nc={:<15.6} | oot_call={:<9.4} | {:<10.3} | {}",
            format!("{label} CFR+"),
            t3.cfr_plus_nash_conv,
            t3.cfr_plus_oot_call_rate,
            t3.cfr_plus_secs,
            if t3.cfr_plus_nash_conv < T3_NASH_CONV_BAR {
                "PASS"
            } else {
                "FAIL"
            }
        );
        println!(
            "{:<26} | nc={:<15.6} | oot_call={:<9.4} | {:<10.3} | {}",
            format!("{label} ES-MCCFR"),
            t3.mccfr_nash_conv,
            t3.mccfr_oot_call_rate,
            t3.mccfr_secs,
            if t3.mccfr_nash_conv < T3_NASH_CONV_BAR {
                "PASS"
            } else {
                "FAIL"
            }
        );
        println!(
            "{:<26} | min_rec={:<9.2}% | seats=3            | {:<10} | {}",
            format!("{label} LBR/Exact"),
            t3.min_lbr_recovery_fraction * 100.0,
            "-",
            if t3.min_lbr_recovery_fraction >= T3_LBR_RECOVERY_BAR {
                "PASS"
            } else {
                "FAIL"
            }
        );
    }

    if let Some(ref out_path) = args.out {
        write_json_atomic(out_path, &report)?;
    }

    println!("\n{}", serde_json::to_string_pretty(&report)?);

    if !report.all_passed {
        bail!(
            "tiny verification failed ({} check(s)): {}",
            report.failures.len(),
            report.failures.join("; ")
        );
    }

    Ok(())
}
