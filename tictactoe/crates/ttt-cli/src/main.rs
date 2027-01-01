//! Unified CLI for 3x3 Tic-Tac-Toe exact solving, independent verification,
//! human-memorizable strategy distillation, and optional variant comparison.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use game_eval::write_json_atomic;
use game_search::{
    count_raw_states, solve_alphabeta, solve_exact, verify_policy, verify_policy_both_sides,
    ExactSolution, OutcomeDistribution, PerfectInfoGame, PolicyVerification, RawStateCounts,
    SolveStats,
};
use serde::Serialize;
use ttt_core::{Action, Board, Mark, SquareClass, TicTacToeGame, Variant, CENTER};
use ttt_human::{
    policy_h1_minimal, policy_h2_compact, policy_h2_newell_simon, policy_h3_corner_trap,
    policy_misere_mirror_x, policy_wild_center_mirror_p0, ExactTrapMaximizer,
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum VariantArg {
    Standard,
    Misere,
    Wild,
}

impl From<VariantArg> for Variant {
    fn from(v: VariantArg) -> Self {
        match v {
            VariantArg::Standard => Variant::Standard,
            VariantArg::Misere => Variant::Misere,
            VariantArg::Wild => Variant::Wild,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "ttt-cli",
    about = "Exact solver, verifier, and human-strategy distiller for 3x3 Tic-Tac-Toe"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Solve 3x3 Tic-Tac-Toe completely and exactly (defaults to standard ruleset).
    Solve {
        #[arg(long, value_enum, default_value = "standard")]
        variant: VariantArg,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run independent verification checks (alpha-beta, raw vs canonical symmetry, Bellman).
    Verify {
        #[arg(long, value_enum, default_value = "standard")]
        variant: VariantArg,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Exhaustively verify tiered human-memorizable strategies (H1, H2, H2-compact, H3)
    /// and compare against the exact trap-maximizing optimal benchmark.
    Human {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Solve and compare standard, misere, and wild variants with their human strategies.
    Variants {
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Serialize)]
struct OpeningSummary {
    square: u8,
    class: SquareClass,
    mark: Mark,
    exact_value_for_p0: i32,
    exact_dtm: u16,
    optimal_p1_reply_count: usize,
    total_p1_reply_count: usize,
    losing_p1_reply_count: usize,
    vs_random_under_trap_max: OutcomeDistribution,
}

#[derive(Serialize)]
struct SolveReport {
    variant: Variant,
    elapsed_ms: f64,
    solve_stats: SolveStats,
    raw_counts: RawStateCounts,
    symmetry_reduction_factor: f64,
    optimal_opening_count: usize,
    openings: Vec<OpeningSummary>,
}

#[derive(Serialize)]
struct VerifyReport {
    variant: Variant,
    bellman_sym_ok: bool,
    bellman_raw_ok: bool,
    raw_vs_sym_states_checked: usize,
    raw_vs_sym_exact_match: bool,
    alphabeta_root_value: i32,
    alphabeta_nodes: u64,
    alphabeta_matches_exact: bool,
    all_passed: bool,
}

#[derive(Serialize)]
struct NamedPolicyReport {
    name: String,
    description: String,
    as_x: PolicyVerification,
    as_o: PolicyVerification,
}

#[derive(Serialize)]
struct HumanReport {
    variant: Variant,
    policies: Vec<NamedPolicyReport>,
}

#[derive(Serialize)]
struct VariantComparisonEntry {
    variant: Variant,
    root_value_p0: i32,
    root_dtm: u16,
    raw_states: usize,
    canonical_states: usize,
    symmetry_reduction_factor: f64,
    optimal_opening_count: usize,
    optimal_opening_squares: Vec<u8>,
    human_p0_name: Option<String>,
    human_p0_report: Option<PolicyVerification>,
}

#[derive(Serialize)]
struct VariantsReport {
    entries: Vec<VariantComparisonEntry>,
}

fn evaluate_opening_vs_random(
    game: &TicTacToeGame,
    solution: &ExactSolution<Board>,
    trap_max: &ExactTrapMaximizer<Board, Action>,
    opening: Action,
) -> OutcomeDistribution {
    // Evaluate playing `opening` on ply 0 and then `trap_max` thereafter.
    let rep = verify_policy(game, solution, 0, |b| {
        if b.ply() == 0 {
            opening
        } else {
            trap_max.choose(b)
        }
    });
    rep.vs_random
}

fn build_solve_report(variant: Variant) -> SolveReport {
    let t0 = Instant::now();
    let game = TicTacToeGame::new(variant);
    let sol = solve_exact(&game);
    let raw = count_raw_states(&game);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let opt_openings = sol.optimal_actions(&game, &Board::EMPTY);
    let trap_max = ExactTrapMaximizer::build(&game, &sol, 0);

    // Inspect one representative opening per square class (Corner=0, Center=4, Edge=1) with Mark::X.
    let reps = [
        Action::new(0, Mark::X),
        Action::new(CENTER, Mark::X),
        Action::new(1, Mark::X),
    ];
    let mut openings = Vec::new();
    for open in reps {
        let after = game.apply_action(&Board::EMPTY, open);
        let child_score = sol.score(&game, &after).expect("child solved");
        let p0_val = -child_score.value;
        let dtm = child_score.dtm + 1;

        let mut replies = Vec::new();
        game.legal_actions(&after, &mut replies);
        let opt_replies = sol.optimal_actions(&game, &after);
        let mut losing_replies = 0usize;
        for &r in &replies {
            let after_r = game.apply_action(&after, r);
            let s = sol.score(&game, &after_r).expect("reply solved");
            // s.value is from P0's perspective; s.value > 0 means P1's reply loses!
            if s.value > 0 {
                losing_replies += 1;
            }
        }

        let vs_random = evaluate_opening_vs_random(&game, &sol, &trap_max, open);

        openings.push(OpeningSummary {
            square: open.sq,
            class: SquareClass::of(open.sq),
            mark: open.mark,
            exact_value_for_p0: p0_val,
            exact_dtm: dtm,
            optimal_p1_reply_count: opt_replies.len(),
            total_p1_reply_count: replies.len(),
            losing_p1_reply_count: losing_replies,
            vs_random_under_trap_max: vs_random,
        });
    }

    SolveReport {
        variant,
        elapsed_ms,
        solve_stats: sol.stats,
        raw_counts: raw,
        symmetry_reduction_factor: (raw.total_states as f64) / (sol.stats.canonical_states as f64),
        optimal_opening_count: opt_openings.len(),
        openings,
    }
}

fn run_verify(variant: Variant) -> VerifyReport {
    let sym_game = TicTacToeGame::new(variant).with_symmetry(true);
    let raw_game = TicTacToeGame::new(variant).with_symmetry(false);

    let sym_sol = solve_exact(&sym_game);
    let raw_sol = solve_exact(&raw_game);

    let bellman_sym_ok = sym_sol.verify_bellman_consistency(&sym_game).is_ok();
    let bellman_raw_ok = raw_sol.verify_bellman_consistency(&raw_game).is_ok();

    let mut raw_vs_sym_exact_match = true;
    for (&state, &raw_score) in &raw_sol.table {
        if sym_sol.score(&sym_game, &state) != Some(raw_score) {
            raw_vs_sym_exact_match = false;
            break;
        }
    }

    let (ab_val, ab_nodes) = solve_alphabeta(&raw_game, Board::EMPTY);
    let alphabeta_matches_exact = ab_val == sym_sol.stats.root_value;

    let all_passed =
        bellman_sym_ok && bellman_raw_ok && raw_vs_sym_exact_match && alphabeta_matches_exact;

    VerifyReport {
        variant,
        bellman_sym_ok,
        bellman_raw_ok,
        raw_vs_sym_states_checked: raw_sol.table.len(),
        raw_vs_sym_exact_match,
        alphabeta_root_value: ab_val,
        alphabeta_nodes: ab_nodes,
        alphabeta_matches_exact,
        all_passed,
    }
}

fn run_human() -> HumanReport {
    let game = TicTacToeGame::standard();
    let sol = solve_exact(&game);

    let trap_x = ExactTrapMaximizer::build(&game, &sol, 0);
    let trap_o = ExactTrapMaximizer::build(&game, &sol, 1);

    let (h1_x, h1_o) = verify_policy_both_sides(&game, &sol, policy_h1_minimal);
    let (h2c_x, h2c_o) = verify_policy_both_sides(&game, &sol, policy_h2_compact);
    let (h2_x, h2_o) = verify_policy_both_sides(&game, &sol, policy_h2_newell_simon);
    let (h3_x, h3_o) = verify_policy_both_sides(&game, &sol, policy_h3_corner_trap);
    let ex_x = verify_policy(&game, &sol, 0, |b| trap_x.choose(b));
    let ex_o = verify_policy(&game, &sol, 1, |b| trap_o.choose(b));

    let policies = vec![
        NamedPolicyReport {
            name: "H1".to_string(),
            description: "5-rule minimal priority list (Win, Block, Center, Corner, Edge)"
                .to_string(),
            as_x: h1_x,
            as_o: h1_o,
        },
        NamedPolicyReport {
            name: "H2-compact".to_string(),
            description:
                "6-rule zero-loss priority list (Win, Block, Fork, Block Fork, Center, Corner/Edge)"
                    .to_string(),
            as_x: h2c_x,
            as_o: h2c_o,
        },
        NamedPolicyReport {
            name: "H2".to_string(),
            description: "8-rule Newell-Simon priority list (adds Opposite Corner)".to_string(),
            as_x: h2_x,
            as_o: h2_o,
        },
        NamedPolicyReport {
            name: "H3".to_string(),
            description: "Trap-maximizing optimal human policy (Corner opening + H2-compact)"
                .to_string(),
            as_x: h3_x,
            as_o: h3_o,
        },
        NamedPolicyReport {
            name: "ExactTrapMax".to_string(),
            description: "Exact optimal policy maximizing win rate vs uniform-random opponent"
                .to_string(),
            as_x: ex_x,
            as_o: ex_o,
        },
    ];

    HumanReport {
        variant: Variant::Standard,
        policies,
    }
}

fn run_variants() -> VariantsReport {
    let mut entries = Vec::new();
    for variant in [Variant::Standard, Variant::Misere, Variant::Wild] {
        let game = TicTacToeGame::new(variant);
        let sol = solve_exact(&game);
        let raw = count_raw_states(&game);
        let opt_openings = sol.optimal_actions(&game, &Board::EMPTY);
        let mut squares: Vec<u8> = opt_openings.iter().map(|a| a.sq).collect();
        squares.sort_unstable();
        squares.dedup();

        let (human_p0_name, human_p0_report) = match variant {
            Variant::Standard => (
                Some("H3 (Corner + H2-compact)".to_string()),
                Some(verify_policy(&game, &sol, 0, policy_h3_corner_trap)),
            ),
            Variant::Misere => (
                Some("MisereMirror (Center + Mirror)".to_string()),
                Some(verify_policy(&game, &sol, 0, policy_misere_mirror_x)),
            ),
            Variant::Wild => (
                Some("WildCenterMirror (Center X + Same-Mark Mirror)".to_string()),
                Some(verify_policy(&game, &sol, 0, policy_wild_center_mirror_p0)),
            ),
        };

        entries.push(VariantComparisonEntry {
            variant,
            root_value_p0: sol.stats.root_value,
            root_dtm: sol.stats.root_dtm,
            raw_states: raw.total_states,
            canonical_states: sol.stats.canonical_states,
            symmetry_reduction_factor: (raw.total_states as f64)
                / (sol.stats.canonical_states as f64),
            optimal_opening_count: opt_openings.len(),
            optimal_opening_squares: squares,
            human_p0_name,
            human_p0_report,
        });
    }

    VariantsReport { entries }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Solve { variant, out } => {
            let report = build_solve_report(variant.into());
            println!(
                "Solved {} in {:.2} ms | value={} (dtm={}) | raw={} canonical={} ({:.2}x reduction)",
                report.variant.as_str(),
                report.elapsed_ms,
                report.solve_stats.root_value,
                report.solve_stats.root_dtm,
                report.raw_counts.total_states,
                report.solve_stats.canonical_states,
                report.symmetry_reduction_factor
            );
            for o in &report.openings {
                println!(
                    "  Opening {:?} (sq {}): val={} dtm={} | P1 opt replies={}/{} (losing={}) | vs_rand W={:.2}% D={:.2}% L={:.2}%",
                    o.class,
                    o.square,
                    o.exact_value_for_p0,
                    o.exact_dtm,
                    o.optimal_p1_reply_count,
                    o.total_p1_reply_count,
                    o.losing_p1_reply_count,
                    o.vs_random_under_trap_max.win_prob * 100.0,
                    o.vs_random_under_trap_max.draw_prob * 100.0,
                    o.vs_random_under_trap_max.loss_prob * 100.0,
                );
            }
            if let Some(path) = out {
                write_json_atomic(&path, &report)?;
            }
        }
        Commands::Verify { variant, out } => {
            let report = run_verify(variant.into());
            println!(
                "Verify {}: all_passed={} | raw_vs_sym={} ({} states) | alphabeta={} ({} nodes)",
                report.variant.as_str(),
                report.all_passed,
                report.raw_vs_sym_exact_match,
                report.raw_vs_sym_states_checked,
                report.alphabeta_matches_exact,
                report.alphabeta_nodes
            );
            if let Some(path) = out {
                write_json_atomic(&path, &report)?;
            }
            if !report.all_passed {
                anyhow::bail!("verification failed for {}", report.variant.as_str());
            }
        }
        Commands::Human { out } => {
            let report = run_human();
            println!("=== Standard 3x3 Human Strategy Exhaustive Verification ===");
            for p in &report.policies {
                println!(
                    "{:12} | X: expl={} subopt={:3}/{:4} vs_rand W={:5.2}% D={:5.2}% L={:5.2}% | O: expl={} subopt={:3}/{:4} vs_rand W={:5.2}% D={:5.2}% L={:5.2}%",
                    p.name,
                    p.as_x.exact_exploitability,
                    p.as_x.suboptimal_moves,
                    p.as_x.reachable_decision_states,
                    p.as_x.vs_random.win_prob * 100.0,
                    p.as_x.vs_random.draw_prob * 100.0,
                    p.as_x.vs_random.loss_prob * 100.0,
                    p.as_o.exact_exploitability,
                    p.as_o.suboptimal_moves,
                    p.as_o.reachable_decision_states,
                    p.as_o.vs_random.win_prob * 100.0,
                    p.as_o.vs_random.draw_prob * 100.0,
                    p.as_o.vs_random.loss_prob * 100.0,
                );
            }
            if let Some(path) = out {
                write_json_atomic(&path, &report)?;
            }
        }
        Commands::Variants { out } => {
            let report = run_variants();
            println!("=== 3x3 Tic-Tac-Toe Variants Comparison ===");
            for e in &report.entries {
                let h_str = match (&e.human_p0_name, &e.human_p0_report) {
                    (Some(name), Some(r)) => format!(
                        "{}: expl={} worst={} vs_rand W={:.2}% D={:.2}% L={:.2}%",
                        name,
                        r.exact_exploitability,
                        r.worst_case_value,
                        r.vs_random.win_prob * 100.0,
                        r.vs_random.draw_prob * 100.0,
                        r.vs_random.loss_prob * 100.0,
                    ),
                    _ => "-".to_string(),
                };
                println!(
                    "{:8} | val={:+2} dtm={} | raw={:5} canon={:4} ({:.2}x) | opt_open={:?} | {}",
                    e.variant.as_str(),
                    e.root_value_p0,
                    e.root_dtm,
                    e.raw_states,
                    e.canonical_states,
                    e.symmetry_reduction_factor,
                    e.optimal_opening_squares,
                    h_str,
                );
            }
            if let Some(path) = out {
                write_json_atomic(&path, &report)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_solve_and_verify_succeed_for_all_variants() {
        for variant in [Variant::Standard, Variant::Misere, Variant::Wild] {
            let solve = build_solve_report(variant);
            assert_eq!(solve.openings.len(), 3);
            let verify = run_verify(variant);
            assert!(verify.all_passed, "verify failed for {variant:?}");
        }
        let human = run_human();
        assert_eq!(human.policies.len(), 5);
        let variants = run_variants();
        assert_eq!(variants.entries.len(), 3);
    }
}
