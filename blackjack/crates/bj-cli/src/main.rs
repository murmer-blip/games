//! Unified CLI for Blackjack exact solving, Monte Carlo verification, variant analysis,
//! and human-memorizable strategy distillation.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use anyhow::Result;
use bj_core::{val_label, Rules, UPCARD_DISPLAY_ORDER};
use bj_human::{
    benchmark_policy, H1Minimal, H2Compact, H3Complete6dS17, MimicDealer, NeverBust,
    PolicyBenchmark,
};
use bj_sim::{simulate, DealMode, SimReport};
use bj_solver::{diff_strategies, solve_with_threads, SolveResult, VariantComparison};
use clap::{Args, Parser, Subcommand};
use game_eval::{write_json_atomic, Z_95};
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(
    name = "bj-cli",
    about = "Exact DP solver, full-shoe Monte Carlo verifier, and human-strategy distiller for Blackjack"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct RuleArgs {
    /// Number of 52-card decks (default: 6; use 0 for infinite-deck stationary model).
    #[arg(long, default_value_t = 6)]
    decks: u8,
    /// Dealer hits soft 17 (H17) instead of standing on all 17s (S17).
    #[arg(long, default_value_t = false)]
    h17: bool,
    /// Enable late surrender on initial 2-card hands after dealer peek.
    #[arg(long, default_value_t = false)]
    late_surrender: bool,
    /// Disable double after split (No-DAS).
    #[arg(long, default_value_t = false)]
    no_das: bool,
    /// Pay 6:5 instead of 3:2 on natural Blackjack.
    #[arg(long, default_value_t = false)]
    bj_payout_6to5: bool,
    /// Allow resplitting Aces up to max-split-hands.
    #[arg(long, default_value_t = false)]
    resplit_aces: bool,
    /// European No Hole Card (ENHC): dealer does not peek for natural Blackjack.
    #[arg(long, default_value_t = false)]
    enhc: bool,
    /// Maximum total hands from splitting (default: 4).
    #[arg(long, default_value_t = 4)]
    max_split_hands: u8,
}

impl RuleArgs {
    fn to_rules(&self) -> Rules {
        let mut r = Rules::standard_6d().with_decks(self.decks);
        r.max_split_hands = self.max_split_hands;
        if self.h17 {
            r = r.with_h17();
        }
        if self.late_surrender {
            r = r.with_late_surrender();
        }
        if self.no_das {
            r = r.with_no_das();
        }
        if self.bj_payout_6to5 {
            r = r.with_6to5();
        }
        if self.resplit_aces {
            r = r.with_resplit_aces();
        }
        if self.enhc {
            r = r.with_enhc();
        }
        r
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Solve exact basic strategy and print Hard/Soft/Pair charts, EV, and CD exceptions.
    Solve {
        #[command(flatten)]
        rules: RuleArgs,
        /// Worker thread count.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Optional path to save JSON result.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Verify exact solver against parallel full-shoe Monte Carlo simulation.
    Verify {
        #[command(flatten)]
        rules: RuleArgs,
        /// Number of simulated hands per mode (default: 10,000,000).
        #[arg(long, default_value_t = 10_000_000)]
        hands: u64,
        /// Worker thread count.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// RNG seed.
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Optional path to save JSON report.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compare optional rule variants (H17, LS, 1D, 2D, 8D, No-DAS, RSA, ENHC, 6:5) against standard 6D S17 DAS.
    Variants {
        /// Worker thread count.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Optional path to save JSON comparisons.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Benchmark human-memorizable strategies (H1, H2, H3) and naive baselines via paired CRN.
    Human {
        /// Number of paired CRN hands per policy (default: 5,000,000).
        #[arg(long, default_value_t = 5_000_000)]
        hands: u64,
        /// Worker thread count.
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// RNG seed.
        #[arg(long, default_value_t = 20260)]
        seed: u64,
        /// Optional path to save JSON benchmarks.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run full pipeline (solve + verify + variants + human) and write JSON outputs under out_dir.
    All {
        /// Output directory (default: out).
        #[arg(long, default_value = "out")]
        out_dir: PathBuf,
        /// Hands for Monte Carlo verification (default: 10,000,000).
        #[arg(long, default_value_t = 10_000_000)]
        verify_hands: u64,
        /// Hands for paired CRN human strategy benchmarks (default: 5,000,000).
        #[arg(long, default_value_t = 5_000_000)]
        human_hands: u64,
        /// Worker thread count.
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
}

#[derive(Serialize)]
struct VerifySummary {
    rules_label: String,
    exact_td_ev: f64,
    exact_cd_ev: f64,
    exact_infinite_ev: f64,
    fresh_shoe_sim: SimReport,
    cut_card_75pct_sim: SimReport,
    fresh_z_score: f64,
    cut_card_z_score: f64,
}

fn run_solve(rules: &Rules, threads: usize, out: Option<&PathBuf>) -> Result<SolveResult> {
    let res = solve_with_threads(rules, threads);
    println!("{}", res.table.format_markdown_charts());
    println!(
        "Total-Dependent (TD) EV:       {:+.4}% (House Edge: {:.4}%)",
        res.table.overall_ev * 100.0,
        -res.table.overall_ev * 100.0
    );
    println!(
        "Composition-Dependent (CD) EV: {:+.4}% (CD gain over TD: {:+.4}%)",
        res.cd_ev * 100.0,
        (res.cd_ev - res.table.overall_ev) * 100.0
    );
    println!(
        "Insurance EV (dealer shows A): {:+.4}%",
        res.table.insurance_ev * 100.0
    );

    println!("\nFresh-Shoe Dealer Terminal Probabilities (conditioned on no dealer BJ):");
    println!("| Upcard |   17   |   18   |   19   |   20   |   21   |  Bust  |");
    println!("|:------:|-------:|-------:|-------:|-------:|-------:|-------:|");
    for &u in &UPCARD_DISPLAY_ORDER {
        let d = res.fresh_dealer_outcomes[(u - 1) as usize];
        println!(
            "|   {}    | {:5.2}% | {:5.2}% | {:5.2}% | {:5.2}% | {:5.2}% | {:5.2}% |",
            val_label(u),
            d.probs[0] * 100.0,
            d.probs[1] * 100.0,
            d.probs[2] * 100.0,
            d.probs[3] * 100.0,
            d.probs[4] * 100.0,
            d.probs[5] * 100.0,
        );
    }

    if !res.cd_exceptions.is_empty() {
        println!("\nTop 2-Card Composition-Dependent Exceptions:");
        for ex in res.cd_exceptions.iter().take(10) {
            println!(
                "  ({}, {}) vs {}: TD={} -> CD={} (hand gain {:+.4}%, weighted {:+.5}%)",
                val_label(ex.card1),
                val_label(ex.card2),
                val_label(ex.dealer_upcard),
                ex.td_action,
                ex.cd_action,
                ex.ev_gain_hand * 100.0,
                ex.ev_gain_hand * ex.hand_probability * 100.0
            );
        }
    }

    if let Some(path) = out {
        write_json_atomic(path, &res)?;
    }
    Ok(res)
}

fn run_verify(
    rules: &Rules,
    hands: u64,
    threads: usize,
    seed: u64,
    out: Option<&PathBuf>,
) -> Result<VerifySummary> {
    let res = solve_with_threads(rules, threads);
    let inf = solve_with_threads(&rules.with_decks(0), threads);
    let fresh = simulate(&res.table, rules, DealMode::FreshShoe, hands, seed, threads);
    let cut_rem = ((rules.num_decks.max(1) as usize * 52) as f64 * 0.25).round() as usize;
    let cut = simulate(
        &res.table,
        rules,
        DealMode::CutCardShoe {
            cut_card_remaining: cut_rem,
        },
        hands,
        seed + 101,
        threads,
    );

    let fresh_z = (fresh.mean_ev - res.table.overall_ev) / fresh.std_error.max(1e-12);
    let cut_z = (cut.mean_ev - res.table.overall_ev) / cut.std_error.max(1e-12);

    println!("=== Verification ({}) ===", rules.short_label());
    println!(
        "Exact TD EV:           {:+.4}% (Infinite-deck: {:+.4}%)",
        res.table.overall_ev * 100.0,
        inf.table.overall_ev * 100.0
    );
    println!(
        "Fresh-shoe MC ({} hands): {:+.4}% ± {:.4}% (95% CI [{:+.4}%, {:+.4}%], z = {:+.2})",
        fresh.hands,
        fresh.mean_ev * 100.0,
        fresh.std_error * Z_95 * 100.0,
        fresh.ci95_low * 100.0,
        fresh.ci95_high * 100.0,
        fresh_z
    );
    println!(
        "Cut-card 75%  ({} hands): {:+.4}% ± {:.4}% (95% CI [{:+.4}%, {:+.4}%], z = {:+.2})",
        cut.hands,
        cut.mean_ev * 100.0,
        cut.std_error * Z_95 * 100.0,
        cut.ci95_low * 100.0,
        cut.ci95_high * 100.0,
        cut_z
    );
    println!(
        "Rates (fresh): Win {:.2}%, Push {:.2}%, Loss {:.2}%, BJ {:.2}%, Double {:.2}%, Split {:.2}%, AvgWager {:.4}, SD {:.4}",
        fresh.win_rate * 100.0,
        fresh.push_rate * 100.0,
        fresh.loss_rate * 100.0,
        fresh.blackjack_rate * 100.0,
        fresh.double_rate * 100.0,
        fresh.split_rate * 100.0,
        fresh.avg_wager,
        fresh.std_dev
    );

    let summary = VerifySummary {
        rules_label: rules.short_label(),
        exact_td_ev: res.table.overall_ev,
        exact_cd_ev: res.cd_ev,
        exact_infinite_ev: inf.table.overall_ev,
        fresh_shoe_sim: fresh,
        cut_card_75pct_sim: cut,
        fresh_z_score: fresh_z,
        cut_card_z_score: cut_z,
    };
    if let Some(path) = out {
        write_json_atomic(path, &summary)?;
    }
    Ok(summary)
}

fn run_variants(threads: usize, out: Option<&PathBuf>) -> Result<Vec<VariantComparison>> {
    let base_rules = Rules::standard_6d();
    let base = solve_with_threads(&base_rules, threads);

    let cases: Vec<(&str, Rules)> = vec![
        ("H17 (Dealer Hits Soft 17)", base_rules.with_h17()),
        ("Late Surrender (LS)", base_rules.with_late_surrender()),
        ("H17 + Late Surrender", base_rules.with_h17().with_late_surrender()),
        ("Single-Deck (1D S17 DAS)", base_rules.with_decks(1)),
        ("Double-Deck (2D S17 DAS)", base_rules.with_decks(2)),
        ("Eight-Deck (8D S17 DAS)", base_rules.with_decks(8)),
        ("Infinite-Deck (InfD S17 DAS)", base_rules.with_decks(0)),
        ("No Double After Split (NDAS)", base_rules.with_no_das()),
        ("Resplit Aces (RSA)", base_rules.with_resplit_aces()),
        ("No-Peek / ENHC", base_rules.with_enhc()),
        ("6:5 Blackjack Payout", base_rules.with_6to5()),
    ];

    println!("=== Rule Variants vs Standard ({}) ===", base_rules.short_label());
    println!("Baseline EV: {:+.4}%\n", base.table.overall_ev * 100.0);

    let mut results = Vec::new();
    for (name, rules) in cases {
        let v = solve_with_threads(&rules, threads);
        let cmp = diff_strategies(name, &base.table, &v.table);
        println!(
            "- {:<30} | EV: {:+.4}% | Delta: {:+.4}% | Changed cells: {}",
            cmp.name,
            cmp.variant_ev * 100.0,
            cmp.ev_delta * 100.0,
            cmp.diffs.len()
        );
        for d in &cmp.diffs {
            println!(
                "    {} vs {}: {} -> {}",
                d.hand_label,
                val_label(d.dealer_upcard),
                d.base_code,
                d.variant_code
            );
        }
        results.push(cmp);
    }

    if let Some(path) = out {
        write_json_atomic(path, &results)?;
    }
    Ok(results)
}

fn run_human(
    hands: u64,
    threads: usize,
    seed: u64,
    out: Option<&PathBuf>,
) -> Result<Vec<PolicyBenchmark>> {
    let rules = Rules::standard_6d();
    let optimal = solve_with_threads(&rules, threads);

    println!(
        "=== Human-Memorizable Policy Benchmarks ({}, {} paired CRN hands) ===",
        rules.short_label(),
        hands
    );
    println!("Exact Optimal TD EV: {:+.4}%\n", optimal.table.overall_ev * 100.0);

    let policies: Vec<Box<dyn bj_core::BjPolicy>> = vec![
        Box::new(H3Complete6dS17),
        Box::new(H2Compact),
        Box::new(H1Minimal),
        Box::new(NeverBust),
        Box::new(MimicDealer),
    ];

    let mut results = Vec::new();
    for (i, p) in policies.iter().enumerate() {
        let b = benchmark_policy(
            p.as_ref(),
            &optimal.table,
            &rules,
            hands,
            seed + (i as u64) * 1000,
            threads,
        );
        println!(
            "- {:<18} | Mismatches: {:>3} | Sim EV: {:+.4}% | CRN vs Opt: {:+.4}% ± {:.4}%",
            b.name,
            b.cell_mismatches,
            b.total_ev_sim * 100.0,
            b.crn_vs_optimal.mean_diff * 100.0,
            b.crn_vs_optimal.std_error * Z_95 * 100.0
        );
        if !b.top_mistakes.is_empty() {
            let top: Vec<String> = b
                .top_mistakes
                .iter()
                .take(5)
                .map(|m| {
                    format!(
                        "{} vs {} ({}->{}, -{:.2}%)",
                        m.hand_label,
                        val_label(m.dealer_upcard),
                        m.optimal_action,
                        m.policy_action,
                        m.ev_loss_cell * 100.0
                    )
                })
                .collect();
            println!("    Top cell losses: {}", top.join("; "));
        }
        results.push(b);
    }

    if let Some(path) = out {
        write_json_atomic(path, &results)?;
    }
    Ok(results)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Solve {
            rules,
            threads,
            out,
        } => {
            let r = rules.to_rules();
            run_solve(&r, threads, out.as_ref())?;
        }
        Commands::Verify {
            rules,
            hands,
            threads,
            seed,
            out,
        } => {
            let r = rules.to_rules();
            run_verify(&r, hands, threads, seed, out.as_ref())?;
        }
        Commands::Variants { threads, out } => {
            run_variants(threads, out.as_ref())?;
        }
        Commands::Human {
            hands,
            threads,
            seed,
            out,
        } => {
            run_human(hands, threads, seed, out.as_ref())?;
        }
        Commands::All {
            out_dir,
            verify_hands,
            human_hands,
            threads,
        } => {
            let r = Rules::standard_6d();
            run_solve(&r, threads, Some(&out_dir.join("solve_6d_s17.json")))?;
            println!();
            run_verify(
                &r,
                verify_hands,
                threads,
                2026,
                Some(&out_dir.join("verify_6d_s17.json")),
            )?;
            println!();
            run_variants(threads, Some(&out_dir.join("variants.json")))?;
            println!();
            run_human(
                human_hands,
                threads,
                20260,
                Some(&out_dir.join("human_benchmarks.json")),
            )?;
        }
    }
    Ok(())
}
