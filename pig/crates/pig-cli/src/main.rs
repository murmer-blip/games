//! Unified CLI for Pig exact solving, linear-system verification, Monte Carlo CRN evaluation,
//! human-memorizable strategy distillation, and rule-variant analysis.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use game_eval::{
    build_capped_pool, clamp_solver_threads, read_process_rss_mb, write_json_atomic,
    PairedCrnSummary,
};
use pig_core::{HoldAtPolicy, PigRules, PigVariant};
use pig_eval::{
    compare_policies_crn, run_classic_baselines, simulate_head_to_head, BaselineBenchmark,
    SimulationReport,
};
use pig_human::{distill_human_strategies, DistillationBundle, Tier2PaceRaceRule};
use pig_solver::{
    compute_exact_best_response, solve_optimal, verify_against_linear_system, LinearSystemCheck,
    ThresholdSummary,
};
use serde::Serialize;

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum VariantArg {
    OneDie,
    TwoDice,
}

impl VariantArg {
    fn to_variant(self) -> PigVariant {
        match self {
            Self::OneDie => PigVariant::OneDie,
            Self::TwoDice => PigVariant::TwoDice,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "pig-cli",
    about = "Exact solver, simulator, and human-strategy distiller for Pig"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

fn parse_target(s: &str) -> Result<u16, String> {
    let val: u16 = s
        .parse()
        .map_err(|_| format!("invalid target score '{s}'"))?;
    if val < 2 {
        return Err(format!("target score must be >= 2 (got {val})"));
    }
    Ok(val)
}

#[derive(Subcommand)]
enum Commands {
    /// Cross-check DP solver against independent exact Gaussian elimination on small instances
    /// and verify standard target=100 Bellman residual & zero exploitability.
    Verify {
        #[arg(long, default_value_t = 1e-13)]
        tol: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Solve Pig exactly for the specified ruleset and print the hold-threshold grid.
    Solve {
        #[arg(long, default_value_t = 100, value_parser = parse_target)]
        target: u16,
        #[arg(long, value_enum, default_value_t = VariantArg::OneDie)]
        variant: VariantArg,
        #[arg(long, default_value_t = 1e-13)]
        tol: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run Monte Carlo self-play verification, paired CRN checks, and classic baseline cross-play.
    Eval {
        #[arg(long, default_value_t = 100, value_parser = parse_target)]
        target: u16,
        #[arg(long, value_enum, default_value_t = VariantArg::OneDie)]
        variant: VariantArg,
        #[arg(long, default_value_t = 200_000)]
        games_per_seat: u64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 20260401)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Distill tiered human-memorizable strategies (H1/H2/H3) with exact loss & exploitability.
    Human {
        #[arg(long, default_value_t = 100, value_parser = parse_target)]
        target: u16,
        #[arg(long, value_enum, default_value_t = VariantArg::OneDie)]
        variant: VariantArg,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Solve and summarize optional non-default variants (target-score scaling & Two-Dice Pig).
    Variants {
        #[arg(long, default_value_t = 100_000)]
        mc_games_per_seat: u64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Serialize)]
struct VerifyReport {
    linear_checks: Vec<LinearSystemCheck>,
    standard_p0_win: f64,
    standard_bellman_residual: f64,
    standard_exploitability: f64,
    all_passed: bool,
}

#[derive(Serialize)]
struct SolveReport {
    rules: PigRules,
    num_states: usize,
    p0_win_prob: f64,
    p1_win_prob: f64,
    first_mover_edge_pct: f64,
    bellman_residual: f64,
    iterations: usize,
    elapsed_secs: f64,
    thresholds: ThresholdSummary,
    /// Sampled 10x10 hold-threshold grid `H*(i, j)` for `i, j in {0, 10, ..., 90}` (when target == 100).
    grid_rows: Vec<(u16, Vec<(u16, u16)>)>,
    rss_mb: Option<f64>,
}

#[derive(Serialize)]
struct EvalReport {
    rules: PigRules,
    exact_p0_win: f64,
    optimal_selfplay: SimulationReport,
    crn_h2_vs_hold20_against_opt: PairedCrnSummary,
    baselines: Vec<BaselineBenchmark>,
}

#[derive(Serialize)]
struct TargetScalingRow {
    target: u16,
    p0_win_prob: f64,
    opening_threshold_0_0: u16,
    mean_threshold_early_half: f64,
    h1_hold_at: u16,
    h1_loss_vs_opt: f64,
    h2_base: i32,
    h2_pace_div: i32,
    h2_race_at: u16,
    h2_loss_vs_opt: f64,
    h2_exploitability: f64,
}

#[derive(Serialize)]
struct VariantsReport {
    one_die_target_scaling: Vec<TargetScalingRow>,
    two_dice_100_p0_win: f64,
    two_dice_100_bellman_residual: f64,
    two_dice_100_solve_secs: f64,
    two_dice_100_thresholds: ThresholdSummary,
    two_dice_100_selfplay: SimulationReport,
    two_dice_100_human: DistillationBundle,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Verify { tol, out } => run_verify(tol, out),
        Commands::Solve {
            target,
            variant,
            tol,
            out,
        } => run_solve(PigRules {
            target,
            variant: variant.to_variant(),
        }, tol, out),
        Commands::Eval {
            target,
            variant,
            games_per_seat,
            threads,
            seed,
            out,
        } => run_eval(
            PigRules {
                target,
                variant: variant.to_variant(),
            },
            games_per_seat,
            threads,
            seed,
            out,
        ),
        Commands::Human {
            target,
            variant,
            threads,
            out,
        } => run_human(
            PigRules {
                target,
                variant: variant.to_variant(),
            },
            threads,
            out,
        ),
        Commands::Variants {
            mc_games_per_seat,
            threads,
            out,
        } => run_variants(mc_games_per_seat, threads, out),
    }
}

fn run_verify(tol: f64, out: Option<PathBuf>) -> Result<()> {
    let test_cases = [
        PigRules::one_die(6),
        PigRules::one_die(10),
        PigRules::one_die(12),
        PigRules::two_dice(6),
        PigRules::two_dice(10),
    ];

    let mut checks = Vec::new();
    for rules in test_cases {
        let c = verify_against_linear_system(rules, tol)?;
        println!(
            "Linear check {:?} (T={}, states={}): p0_dp={:.12} p0_lin={:.12} max_diff={:.3e} res={:.3e} [{}]",
            rules.variant,
            rules.target,
            c.num_states,
            c.p0_win_dp,
            c.p0_win_linear,
            c.max_abs_diff,
            c.bellman_residual,
            if c.passed { "PASS" } else { "FAIL" }
        );
        checks.push(c);
    }

    let std_rules = PigRules::standard();
    let sol = solve_optimal(std_rules, tol);
    let br = compute_exact_best_response(std_rules, &sol, 1e-12);
    let std_ok = sol.bellman_residual < 1e-11 && br.exploitability < 1e-11;
    println!(
        "Standard Pig (T=100): p0={:.8} bellman_res={:.3e} exact_exploitability={:.3e} [{}]",
        sol.p0_win_prob(),
        sol.bellman_residual,
        br.exploitability,
        if std_ok { "PASS" } else { "FAIL" }
    );

    let all_passed = checks.iter().all(|c| c.passed) && std_ok;
    let report = VerifyReport {
        linear_checks: checks,
        standard_p0_win: sol.p0_win_prob(),
        standard_bellman_residual: sol.bellman_residual,
        standard_exploitability: br.exploitability,
        all_passed,
    };
    if let Some(path) = out {
        write_json_atomic(&path, &report)?;
    }
    anyhow::ensure!(all_passed, "one or more verification checks failed");
    Ok(())
}

fn run_solve(rules: PigRules, tol: f64, out: Option<PathBuf>) -> Result<()> {
    let sol = solve_optimal(rules, tol);
    let summary = sol.threshold_summary();
    let (rss_mb, _) = read_process_rss_mb();

    println!(
        "Solved Pig ({:?}, T={}, {} states) in {:.3}s (iters={}, residual={:.3e})",
        rules.variant,
        rules.target,
        sol.indexer.num_states(),
        sol.stats.elapsed_secs,
        sol.stats.iterations,
        sol.bellman_residual
    );
    println!(
        "  P0 win prob = {:.6} ({:.3}%), P1 win prob = {:.6} ({:.3}%), 1st-mover edge = +{:.3} pp",
        sol.p0_win_prob(),
        sol.p0_win_prob() * 100.0,
        sol.p1_win_prob(),
        sol.p1_win_prob() * 100.0,
        (sol.p0_win_prob() - 0.5) * 100.0
    );
    println!(
        "  Opening H*(0,0) = {}, median early-half H* = {}, roll-to-win pairs = {}/{}, non-monotone pairs = {}",
        summary.opening_threshold_0_0,
        summary.median_threshold_early_half,
        summary.roll_to_win_score_pairs,
        summary.total_score_pairs,
        summary.non_monotone_score_pairs
    );

    let step = (rules.target / 10).max(1);
    let mut grid_rows = Vec::new();
    print!("\nHold threshold grid H*(my_score=row, opp_score=col):\n     ");
    let cols: Vec<u16> = (0..rules.target).step_by(step as usize).collect();
    for &j in &cols {
        print!("{j:>4}");
    }
    println!();
    for &i in &cols {
        let mut row = Vec::new();
        print!("{i:>4}:");
        for &j in &cols {
            let h = sol.hold_threshold(i, j);
            row.push((j, h));
            if h == rules.target - i {
                print!(" WIN");
            } else {
                print!("{h:>4}");
            }
        }
        println!();
        grid_rows.push((i, row));
    }

    let report = SolveReport {
        rules,
        num_states: sol.indexer.num_states(),
        p0_win_prob: sol.p0_win_prob(),
        p1_win_prob: sol.p1_win_prob(),
        first_mover_edge_pct: (sol.p0_win_prob() - 0.5) * 100.0,
        bellman_residual: sol.bellman_residual,
        iterations: sol.stats.iterations,
        elapsed_secs: sol.stats.elapsed_secs,
        thresholds: summary,
        grid_rows,
        rss_mb,
    };
    if let Some(path) = out {
        write_json_atomic(&path, &report)?;
    }
    Ok(())
}

fn run_eval(
    rules: PigRules,
    games_per_seat: u64,
    threads: usize,
    seed: u64,
    out: Option<PathBuf>,
) -> Result<()> {
    let sol = solve_optimal(rules, 1e-13);
    let sp = simulate_head_to_head(rules, &sol, &sol, games_per_seat, threads, seed);
    println!(
        "Optimal self-play ({} games): P0={:.5} [95% CI {:.5}..{:.5}] (exact {:.5}), turns={:.2}, rolls={:.2}, pig_out/turn={:.3}",
        sp.total_games,
        sp.a_as_p0.win_rate,
        sp.a_as_p0.wilson_ci95_low,
        sp.a_as_p0.wilson_ci95_high,
        sol.p0_win_prob(),
        sp.mean_turns,
        sp.mean_rolls,
        sp.pig_out_rate_per_turn
    );

    let h2 = Tier2PaceRaceRule::neller_presser_classic();
    let h20 = HoldAtPolicy::new(20);
    let crn = compare_policies_crn(
        rules,
        &h2,
        &h20,
        &sol,
        games_per_seat / 2,
        threads,
        seed ^ 0x55aa_55aa,
    );
    println!(
        "Paired CRN (H2 vs HoldAt20 against Optimal, {} pairs): diff={:+.5} [95% CI {:+.5}..{:+.5}]",
        crn.samples, crn.mean_diff, crn.ci95_low, crn.ci95_high
    );

    let baselines = run_classic_baselines(
        rules,
        &sol,
        (games_per_seat / 4).max(20_000),
        threads,
        seed ^ 0x1234_5678,
    );
    println!("\nClassic Baselines vs. Optimal & Exact BR:");
    for b in &baselines {
        println!(
            "  {:<12} | exact_vs_opt={:.4} (loss={:.3} pp) | exact_vs_br={:.4} (expl={:.3} pp) | mc_vs_opt={:.4}",
            b.name,
            b.exact_win_avg_vs_opt,
            b.exact_loss_vs_opt * 100.0,
            b.exact_win_avg_vs_br,
            b.exact_exploitability * 100.0,
            b.mc_win_avg_vs_opt
        );
    }

    let report = EvalReport {
        rules,
        exact_p0_win: sol.p0_win_prob(),
        optimal_selfplay: sp,
        crn_h2_vs_hold20_against_opt: crn,
        baselines,
    };
    if let Some(path) = out {
        write_json_atomic(&path, &report)?;
    }
    Ok(())
}

fn run_human(rules: PigRules, threads: usize, out: Option<PathBuf>) -> Result<()> {
    let sol = solve_optimal(rules, 1e-13);
    let bundle = distill_human_strategies(rules, &sol, threads);
    println!(
        "Human-Memorizable Strategy Distillation ({:?}, T={}):",
        rules.variant, rules.target
    );
    for r in &bundle.reports {
        println!(
            "  {:<18} | vs_opt={:.5} (loss={:.3} pp) | vs_br={:.5} (expl={:.3} pp) | agree={:.2}% | {}",
            r.name,
            r.win_avg_vs_opt,
            r.loss_vs_opt * 100.0,
            r.win_avg_vs_br,
            r.exact_exploitability * 100.0,
            r.action_agreement_rate * 100.0,
            r.description
        );
    }
    if let Some(path) = out {
        write_json_atomic(&path, &bundle)?;
    }
    Ok(())
}

fn run_variants(mc_games_per_seat: u64, threads: usize, out: Option<PathBuf>) -> Result<()> {
    println!("=== Variant 1: 1-Die Configurable Target Scaling ===");
    let mut scaling = Vec::new();
    for target in [25u16, 50, 100, 150, 200] {
        let rules = PigRules::one_die(target);
        let sol = solve_optimal(rules, 1e-12);
        let sum = sol.threshold_summary();
        let (h1_hold, h1_loss, h2_rule, h2_loss, h2_expl) = if target <= 100 {
            let dist = distill_human_strategies(rules, &sol, threads);
            let h1_rep = dist
                .reports
                .iter()
                .find(|r| r.name == "H1_OptimalFixed")
                .unwrap();
            let h2_rep = dist
                .reports
                .iter()
                .find(|r| r.name == "H2_PaceRace")
                .unwrap();
            (
                dist.best_h1.hold_at,
                h1_rep.loss_vs_opt,
                dist.best_h2,
                h2_rep.loss_vs_opt,
                h2_rep.exact_exploitability,
            )
        } else {
            // For large targets (150, 200), run a parallel H1 scan (20..=28) and scaled H2 directly.
            let pool = build_capped_pool(clamp_solver_threads(threads))
                .expect("build capped pool");
            let (best_h, best_w) = pool.install(|| {
                use rayon::prelude::*;
                (20..=28u16)
                    .into_par_iter()
                    .map(|h| {
                        let w = pig_solver::evaluate_policy_vs_optimal_fast(
                            rules,
                            &HoldAtPolicy::new(h),
                            &sol,
                            1e-7,
                        );
                        (h, w)
                    })
                    .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
                    .unwrap_or((25, 0.48))
            });
            let h2_cand = Tier2PaceRaceRule {
                base: 21,
                pace_div: ((target as i32) * 8 / 100).max(4),
                race_at: target - 29,
            };
            let h2_vs_opt = pig_solver::evaluate_policy_pair(rules, &h2_cand, &sol, 1e-9);
            let h2_vs_br = compute_exact_best_response(rules, &h2_cand, 1e-9);
            (
                best_h,
                0.5 - best_w,
                h2_cand,
                0.5 - h2_vs_opt.a_win_avg,
                h2_vs_br.exploitability,
            )
        };
        println!(
            "  T={:<3}: P0={:.5}, H*(0,0)={:<2}, H1={} (loss={:.3} pp), H2=({}/{}/race {}) (loss={:.3} pp, expl={:.3} pp)",
            target,
            sol.p0_win_prob(),
            sum.opening_threshold_0_0,
            h1_hold,
            h1_loss * 100.0,
            h2_rule.base,
            h2_rule.pace_div,
            h2_rule.race_at,
            h2_loss * 100.0,
            h2_expl * 100.0
        );
        scaling.push(TargetScalingRow {
            target,
            p0_win_prob: sol.p0_win_prob(),
            opening_threshold_0_0: sum.opening_threshold_0_0,
            mean_threshold_early_half: sum.mean_threshold_early_half,
            h1_hold_at: h1_hold,
            h1_loss_vs_opt: h1_loss,
            h2_base: h2_rule.base,
            h2_pace_div: h2_rule.pace_div,
            h2_race_at: h2_rule.race_at,
            h2_loss_vs_opt: h2_loss,
            h2_exploitability: h2_expl,
        });
    }

    println!("\n=== Variant 2: Two-Dice Pig (T=100, snake eyes resets banked score to 0) ===");
    let td_rules = PigRules::two_dice(100);
    let td_sol = solve_optimal(td_rules, 1e-12);
    let td_sum = td_sol.threshold_summary();
    let td_sp = simulate_head_to_head(td_rules, &td_sol, &td_sol, mc_games_per_seat, threads, 999);
    // Focused parallel evaluation of fixed-hold H1 (12..=30) and widened Two-Dice pace-race H2
    // with neighborhood polish so the optimum is strictly interior.
    let td_pool = build_capped_pool(clamp_solver_threads(threads))
        .expect("build capped pool");
    let td_best_h1 = td_pool.install(|| {
        use rayon::prelude::*;
        (12..=30u16)
            .into_par_iter()
            .map(|h| {
                let w = pig_solver::evaluate_policy_vs_optimal_fast(
                    td_rules,
                    &HoldAtPolicy::new(h),
                    &td_sol,
                    1e-7,
                );
                (h, w)
            })
            .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
            .map(|(h, _)| pig_human::Tier1Rule { hold_at: h })
            .unwrap_or(pig_human::Tier1Rule { hold_at: 23 })
    });
    let td_h2_cands: Vec<Tier2PaceRaceRule> = [15, 17, 19, 21, 23]
        .into_iter()
        .flat_map(|base| {
            [6, 8, 10, 12, 16].into_iter().flat_map(move |pace_div| {
                [60, 64, 68, 72, 76, 80]
                    .into_iter()
                    .map(move |race_at| Tier2PaceRaceRule {
                        base,
                        pace_div,
                        race_at,
                    })
            })
        })
        .collect();
    let (mut td_best_h2, td_best_h2_win) = td_pool.install(|| {
        use rayon::prelude::*;
        td_h2_cands
            .into_par_iter()
            .map(|cand| {
                let w = pig_solver::evaluate_policy_vs_optimal_fast(td_rules, &cand, &td_sol, 1e-7);
                (cand, w)
            })
            .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
            .unwrap_or((
                Tier2PaceRaceRule {
                    base: 19,
                    pace_div: 10,
                    race_at: 72,
                },
                0.0,
            ))
    });
    let td_h2_polish: Vec<Tier2PaceRaceRule> = (-1..=1)
        .flat_map(|db| {
            let base = (td_best_h2.base + db).clamp(10, 35);
            [
                (td_best_h2.pace_div - 1).max(4),
                td_best_h2.pace_div,
                td_best_h2.pace_div + 1,
            ]
            .into_iter()
            .flat_map(move |pace_div| {
                (-2i32..=2).map(move |dr| {
                    let race_at = (td_best_h2.race_at as i32 + dr).clamp(40, 95) as u16;
                    Tier2PaceRaceRule {
                        base,
                        pace_div,
                        race_at,
                    }
                })
            })
        })
        .collect();
    if let Some((cand, w)) = td_pool.install(|| {
        use rayon::prelude::*;
        td_h2_polish
            .into_par_iter()
            .map(|cand| {
                let w = pig_solver::evaluate_policy_vs_optimal_fast(td_rules, &cand, &td_sol, 1e-7);
                (cand, w)
            })
            .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
    }) {
        if w > td_best_h2_win {
            td_best_h2 = cand;
        }
    }
    let td_reports = vec![
        pig_human::evaluate_human_policy(
            "HoldAt20",
            "Fixed Hold at 20",
            td_rules,
            &td_sol,
            &HoldAtPolicy::new(20),
        ),
        pig_human::evaluate_human_policy(
            "H1_OptimalFixed",
            format!("Tier 1 (Two-Dice): Hold at {}", td_best_h1.hold_at),
            td_rules,
            &td_sol,
            &td_best_h1,
        ),
        pig_human::evaluate_human_policy(
            "H2_PaceRace",
            format!(
                "Tier 2 (Two-Dice): Hold at {} + round((j-i)/{}), race if i>={} or j>={}",
                td_best_h2.base, td_best_h2.pace_div, td_best_h2.race_at, td_best_h2.race_at
            ),
            td_rules,
            &td_sol,
            &td_best_h2,
        ),
    ];
    let td_human = DistillationBundle {
        rules: td_rules,
        best_h1: td_best_h1,
        best_h2: td_best_h2,
        best_h3: pig_human::Tier3RefinedRule {
            base: td_best_h2.base,
            trail_div: td_best_h2.pace_div,
            lead_div: td_best_h2.pace_div,
            self_race_at: td_best_h2.race_at,
            opp_race_at: td_best_h2.race_at,
            danger_at: 60,
            danger_bonus: 0,
        },
        reports: td_reports,
    };
    println!(
        "  Two-Dice (T=100): P0={:.5} (res={:.3e}, {:.2}s), H*(0,0)={}, median_early={}, mean_turns={:.2}, snake_eyes/game={:.2}",
        td_sol.p0_win_prob(),
        td_sol.bellman_residual,
        td_sol.stats.elapsed_secs,
        td_sum.opening_threshold_0_0,
        td_sum.median_threshold_early_half,
        td_sp.mean_turns,
        td_sp.mean_snake_eyes
    );
    for r in &td_human.reports {
        println!(
            "    {:<18} | vs_opt={:.5} (loss={:.3} pp) | vs_br={:.5} (expl={:.3} pp) | {}",
            r.name,
            r.win_avg_vs_opt,
            r.loss_vs_opt * 100.0,
            r.win_avg_vs_br,
            r.exact_exploitability * 100.0,
            r.description
        );
    }

    let report = VariantsReport {
        one_die_target_scaling: scaling,
        two_dice_100_p0_win: td_sol.p0_win_prob(),
        two_dice_100_bellman_residual: td_sol.bellman_residual,
        two_dice_100_solve_secs: td_sol.stats.elapsed_secs,
        two_dice_100_thresholds: td_sum,
        two_dice_100_selfplay: td_sp,
        two_dice_100_human: td_human,
    };
    if let Some(path) = out {
        write_json_atomic(&path, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_target_rejects_below_two() {
        assert!(parse_target("0").is_err());
        assert!(parse_target("1").is_err());
        assert_eq!(parse_target("2"), Ok(2));
        assert_eq!(parse_target("100"), Ok(100));
    }
}
