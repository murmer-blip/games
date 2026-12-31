//! Unified CLI for Chinese Poker (`tiny`, `calibrate`, `solve`, `lbr`, `eval`, `human`).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use cp_abs::ActionMode;
use cp_core::ScoringConfig;
use cp_eval::{
    certify_lbr, eval_card_removal_br, run_crossplay, simulate_selfplay, CardRemovalBrReport,
    CrossPlayEntry, LbrConfig, LbrReport, SelfPlayReport,
};
use cp_exact::{TinyExactGame, TinyMccfrGame, TinySpec};
use cp_game::{BlueprintPolicy, ChinesePokerGame, KeyMode};
use cp_human::{distill_and_benchmark_human, HumanDistillReport};
use game_cfr::{
    clamp_solver_threads, evaluate_kuhn, extract_kuhn_strategy, run_es_mccfr, KuhnPoker,
    MccfrConfig, KUHN_GAME_VALUE_P0,
};
use game_eval::{read_process_rss_mb, write_json_atomic};
use game_store::{
    hash_table_memory_bytes, load_hash, save_hash, CheckpointHeader, HashTable, InfoSetStore,
    StoreKind,
};
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(name = "cp-cli", about = "Chinese Poker solver, verifier, and strategy distiller")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run Kuhn poker + Tiny Chinese Poker (P=2, P=3) exact CFR+ / ES-MCCFR / LBR verification.
    Tiny {
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Phase-0 throughput and memory calibration probe.
    Calibrate {
        #[arg(short = 'p', long, default_value_t = 4)]
        players: usize,
        #[arg(long, default_value_t = 20_000)]
        iterations: u64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = false)]
        royalties: bool,
        #[arg(long, default_value_t = false)]
        naturals: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Train a Chinese Poker blueprint via ES-MCCFR with Linear-CFR epochs and atomic checkpointing.
    Solve {
        #[arg(short = 'p', long, default_value_t = 4)]
        players: usize,
        #[arg(long, default_value_t = 500_000)]
        iterations: u64,
        #[arg(long, default_value_t = 100)]
        epochs: u32,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value_t = 200_000)]
        max_rows: usize,
        #[arg(long, default_value_t = false)]
        royalties: bool,
        #[arg(long, default_value_t = false)]
        naturals: bool,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = false)]
        resume: bool,
        #[arg(long, default_value_t = 60.0)]
        checkpoint_interval_secs: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Certify a trained blueprint using A2 + FullPareto LBR and unabstracted card-removal BR.
    Lbr {
        #[arg(short = 'p', long, default_value_t = 4)]
        players: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 200_000)]
        train_iterations: u64,
        #[arg(long, default_value_t = 50)]
        epochs: u32,
        #[arg(long, default_value_t = 50_000)]
        eval_rounds: u64,
        #[arg(long, default_value_t = 1_500)]
        br_hands: u64,
        #[arg(long, default_value_t = 400)]
        br_opp_samples: u64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value_t = false)]
        royalties: bool,
        #[arg(long, default_value_t = false)]
        naturals: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run self-play telemetry and off-equilibrium cross-play against a trained blueprint.
    Eval {
        #[arg(short = 'p', long, default_value_t = 4)]
        players: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 100_000)]
        rounds: u64,
        #[arg(long, default_value_t = 50_000)]
        crossplay_rounds: u64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value_t = false)]
        royalties: bool,
        #[arg(long, default_value_t = false)]
        naturals: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Optimize and benchmark human-memorizable strategies (H1/H2/H3) against a trained blueprint.
    Human {
        #[arg(short = 'p', long, default_value_t = 4)]
        players: usize,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 15_000)]
        search_rounds: u64,
        #[arg(long, default_value_t = 50_000)]
        eval_rounds: u64,
        #[arg(long, default_value_t = 150_000)]
        lbr_iterations: u64,
        #[arg(long, default_value_t = 1_500)]
        br_hands: u64,
        #[arg(long, default_value_t = 400)]
        br_opp_samples: u64,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        #[arg(long, default_value_t = false)]
        royalties: bool,
        #[arg(long, default_value_t = false)]
        naturals: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Serialize)]
struct TinyReport {
    kuhn_p0_value: f64,
    kuhn_exact_value: f64,
    kuhn_exploitability: f64,
    t2_hands: usize,
    t2_cfr_plus_br: f64,
    t2_mccfr_br: f64,
    t3_hands: usize,
    t3_cfr_plus_br: f64,
    t3_mccfr_br: f64,
    t3_lbr_recovery: f64,
    all_passed: bool,
}

#[derive(Serialize)]
struct CalibrateReport {
    players: usize,
    iterations: u64,
    threads: usize,
    elapsed_secs: f64,
    iters_per_sec: f64,
    allocated_rows: usize,
    table_used_mb: f64,
    rss_mb: Option<f64>,
}

#[derive(Serialize)]
struct SolveReport {
    players: usize,
    scoring: ScoringConfig,
    iterations_done: u64,
    final_epoch: u32,
    elapsed_secs: f64,
    iters_per_sec: f64,
    allocated_rows: usize,
    max_visits: u32,
    rows_over_24bit: usize,
    table_used_mb: f64,
    rss_mb: Option<f64>,
}

#[derive(Serialize)]
struct CombinedLbrReport {
    checkpoint_iterations: u64,
    checkpoint_epoch: u32,
    a2_lbr: LbrReport,
    card_removal_br: CardRemovalBrReport,
    blueprint_fallback_rate: f64,
}

#[derive(Serialize)]
struct EvalReport {
    checkpoint_iterations: u64,
    checkpoint_epoch: u32,
    blueprint_fallback_rate: f64,
    selfplay: SelfPlayReport,
    crossplay: Vec<CrossPlayEntry>,
}

fn cmd_tiny(threads: usize, out: Option<PathBuf>) -> Result<()> {
    let threads = clamp_solver_threads(threads);
    // Tiny games have <= 45 infosets; cap worker threads so Hogwild contention never degrades
    // convergence when callers pass `--threads 16` or `--threads 21`.
    let tiny_threads = threads.min(4);

    // 1. Kuhn poker sanity check via libs/game-cfr (12 infosets: 1M single-threaded takes ~40ms
    // with zero contention and deterministic < 1e-3 exploitability).
    let kuhn_store = HashTable::with_max_rows(64, 64 * 4);
    let kuhn_cfg = MccfrConfig {
        total_iterations: 1_000_000,
        num_epochs: 200,
        num_threads: 1,
        master_seed: 42,
        p_tag: 2,
        ..MccfrConfig::default()
    };
    let _ = run_es_mccfr(&KuhnPoker, &kuhn_store, &kuhn_cfg, |_, _, _| {});
    let kuhn_strat = extract_kuhn_strategy(&kuhn_store);
    let kuhn_eval = evaluate_kuhn(&kuhn_strat);

    // 2. Tiny CP T2 (P=2, 10-card deck)
    let t2 = TinyExactGame::build(TinySpec::T2);
    let (_, t2_cfr_br) = t2.solve_cfr_plus(4_000);
    let t2_mc_store = HashTable::with_max_rows(256, 256 * 16);
    let t2_cfg = MccfrConfig {
        total_iterations: 400_000,
        num_epochs: 100,
        num_threads: tiny_threads,
        master_seed: 2026,
        p_tag: 2,
        ..MccfrConfig::default()
    };
    let _ = run_es_mccfr(&TinyMccfrGame::new(t2.clone()), &t2_mc_store, &t2_cfg, |_, _, _| {});
    let t2_mc_strat = t2.extract_strategy_from_store(&t2_mc_store);
    let t2_mccfr_br = t2.exact_best_response_gain(&t2_mc_strat);

    // 3. Tiny CP T3 (P=3, 12-card deck) + LBR recovery check
    let t3 = TinyExactGame::build(TinySpec::T3);
    let (_, t3_cfr_br) = t3.solve_cfr_plus(4_000);
    let t3_mc_store = HashTable::with_max_rows(256, 256 * 16);
    let t3_cfg = MccfrConfig {
        total_iterations: 400_000,
        num_epochs: 100,
        num_threads: tiny_threads,
        master_seed: 2026,
        p_tag: 3,
        ..MccfrConfig::default()
    };
    let _ = run_es_mccfr(&TinyMccfrGame::new(t3.clone()), &t3_mc_store, &t3_cfg, |_, _, _| {});
    let t3_mc_strat = t3.extract_strategy_from_store(&t3_mc_store);
    let t3_mccfr_br = t3.exact_best_response_gain(&t3_mc_strat);

    // LBR recovery against uniform policy in T3
    let uniform: Vec<Vec<f64>> = t3
        .actions
        .iter()
        .map(|a| vec![1.0 / (a.len() as f64); a.len()])
        .collect();
    let exact_br_u = t3.exact_best_response_gain(&uniform);
    let lbr_store = HashTable::with_max_rows(256, 256 * 16);
    let lbr_cfg = MccfrConfig {
        total_iterations: 200_000,
        num_epochs: 50,
        num_threads: tiny_threads,
        master_seed: 99,
        p_tag: 3,
        single_traverser: Some(0),
        ..MccfrConfig::default()
    };
    let _ = run_es_mccfr(
        &TinyMccfrGame::new(t3.clone()).with_frozen_opponents(uniform.clone()),
        &lbr_store,
        &lbr_cfg,
        |_, _, _| {},
    );
    let lbr_strat = t3.extract_strategy_from_store(&lbr_store);
    let t3_lbr_recovery = t3.eval_ev(&lbr_strat, &uniform) / exact_br_u;

    let all_passed = kuhn_eval.exploitability < 2e-3
        && t2_cfr_br < 1e-4
        && t2_mccfr_br < 5e-3
        && t3_cfr_br < 1e-4
        && t3_mccfr_br < 5e-3
        && (0.95..=1.001).contains(&t3_lbr_recovery);

    let report = TinyReport {
        kuhn_p0_value: kuhn_eval.ev_p0,
        kuhn_exact_value: KUHN_GAME_VALUE_P0,
        kuhn_exploitability: kuhn_eval.exploitability,
        t2_hands: t2.hands.len(),
        t2_cfr_plus_br: t2_cfr_br,
        t2_mccfr_br,
        t3_hands: t3.hands.len(),
        t3_cfr_plus_br: t3_cfr_br,
        t3_mccfr_br,
        t3_lbr_recovery,
        all_passed,
    };

    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(p) = out {
        write_json_atomic(&p, &report)?;
    }
    if !all_passed {
        bail!("tiny verification failed one or more bars");
    }
    Ok(())
}

fn cmd_calibrate(
    players: usize,
    iterations: u64,
    threads: usize,
    scoring: ScoringConfig,
    out: Option<PathBuf>,
) -> Result<()> {
    let threads = clamp_solver_threads(threads);
    let game = ChinesePokerGame::new(players, scoring, KeyMode::A1Hash, ActionMode::Abstract);
    let store = HashTable::with_max_rows(200_000, 200_000 * 16);
    let cfg = MccfrConfig {
        total_iterations: iterations,
        num_epochs: 20,
        num_threads: threads,
        master_seed: 2026,
        p_tag: players as u8,
        ..MccfrConfig::default()
    };
    let t0 = Instant::now();
    let stats = run_es_mccfr(&game, &store, &cfg, |_, _, _| {});
    let elapsed = t0.elapsed().as_secs_f64();
    let (_, used_bytes) = hash_table_memory_bytes(&store);
    let (rss_mb, _) = read_process_rss_mb();

    let report = CalibrateReport {
        players,
        iterations: stats.iterations_done,
        threads,
        elapsed_secs: elapsed,
        iters_per_sec: stats.iters_per_sec,
        allocated_rows: store.stats().allocated_rows,
        table_used_mb: (used_bytes as f64) / (1024.0 * 1024.0),
        rss_mb,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(p) = out {
        write_json_atomic(&p, &report)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_solve(
    players: usize,
    iterations: u64,
    epochs: u32,
    threads: usize,
    seed: u64,
    max_rows: usize,
    scoring: ScoringConfig,
    checkpoint: PathBuf,
    resume: bool,
    checkpoint_interval_secs: f64,
    out: Option<PathBuf>,
) -> Result<()> {
    let threads = clamp_solver_threads(threads);
    let game = ChinesePokerGame::new(players, scoring, KeyMode::A1Hash, ActionMode::Abstract);
    let cfg_hash = game.config_hash();

    let (store, start_iter, start_epoch) = if resume && checkpoint.exists() {
        let (table, hdr) = load_hash(&checkpoint, cfg_hash)
            .with_context(|| format!("failed to resume checkpoint {}", checkpoint.display()))?;
        (table, hdr.iterations, hdr.epoch.max(1))
    } else {
        let table = HashTable::with_max_rows(max_rows, max_rows.saturating_mul(16));
        (table, 0, 1)
    };

    if let Some(parent) = checkpoint.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let cfg = MccfrConfig {
        total_iterations: iterations,
        num_epochs: epochs,
        num_threads: threads,
        master_seed: seed,
        p_tag: players as u8,
        start_iteration: start_iter,
        start_epoch,
        checkpoint_interval_secs: Some(checkpoint_interval_secs),
        ..MccfrConfig::default()
    };

    let stats = run_es_mccfr(&game, &store, &cfg, |iters, ep, st| {
        let hdr = CheckpointHeader {
            config_hash: cfg_hash,
            iterations: iters,
            epoch: ep,
            store_kind: StoreKind::Hash,
        };
        if let Err(e) = save_hash(&checkpoint, st, hdr) {
            eprintln!("warning: periodic checkpoint save failed: {e}");
        }
    });

    // Final quiescent atomic checkpoint save.
    let final_hdr = CheckpointHeader {
        config_hash: cfg_hash,
        iterations: stats.iterations_done,
        epoch: stats.final_epoch,
        store_kind: StoreKind::Hash,
    };
    save_hash(&checkpoint, &store, final_hdr)?;

    let st_stats = store.stats();
    let (_, used_bytes) = hash_table_memory_bytes(&store);
    let (rss_mb, _) = read_process_rss_mb();

    let report = SolveReport {
        players,
        scoring,
        iterations_done: stats.iterations_done,
        final_epoch: stats.final_epoch,
        elapsed_secs: stats.elapsed_secs,
        iters_per_sec: stats.iters_per_sec,
        allocated_rows: st_stats.allocated_rows,
        max_visits: st_stats.max_visits,
        rows_over_24bit: st_stats.rows_over_24bit,
        table_used_mb: (used_bytes as f64) / (1024.0 * 1024.0),
        rss_mb,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(p) = out {
        write_json_atomic(&p, &report)?;
    }
    Ok(())
}

fn load_blueprint(
    players: usize,
    scoring: ScoringConfig,
    checkpoint: &PathBuf,
) -> Result<(BlueprintPolicy<HashTable>, CheckpointHeader)> {
    let game = ChinesePokerGame::new(players, scoring, KeyMode::A1Hash, ActionMode::Abstract);
    let (table, hdr) = load_hash(checkpoint, game.config_hash())
        .with_context(|| format!("failed to load blueprint {}", checkpoint.display()))?;
    Ok((BlueprintPolicy::new(table, KeyMode::A1Hash), hdr))
}

#[allow(clippy::too_many_arguments)]
fn cmd_lbr(
    players: usize,
    checkpoint: PathBuf,
    train_iterations: u64,
    epochs: u32,
    eval_rounds: u64,
    br_hands: u64,
    br_opp_samples: u64,
    threads: usize,
    seed: u64,
    scoring: ScoringConfig,
    out: Option<PathBuf>,
) -> Result<()> {
    let (bp, hdr) = load_blueprint(players, scoring, &checkpoint)?;
    bp.reset_counters();

    let lbr_cfg = LbrConfig {
        num_players: players,
        scoring,
        train_iterations,
        epochs,
        eval_rounds,
        num_threads: threads,
        seed,
        max_rows: 300_000,
    };
    let a2_lbr = certify_lbr(&bp, ActionMode::Abstract, &lbr_cfg);
    let card_removal_br = eval_card_removal_br(
        players,
        scoring,
        &bp,
        ActionMode::Abstract,
        br_hands,
        br_opp_samples,
        threads,
        seed ^ 0x55AA,
    );

    let report = CombinedLbrReport {
        checkpoint_iterations: hdr.iterations,
        checkpoint_epoch: hdr.epoch,
        a2_lbr,
        card_removal_br,
        blueprint_fallback_rate: bp.fallback_rate(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(p) = out {
        write_json_atomic(&p, &report)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_eval(
    players: usize,
    checkpoint: PathBuf,
    rounds: u64,
    crossplay_rounds: u64,
    threads: usize,
    seed: u64,
    scoring: ScoringConfig,
    out: Option<PathBuf>,
) -> Result<()> {
    let (bp, hdr) = load_blueprint(players, scoring, &checkpoint)?;
    bp.reset_counters();

    let selfplay = simulate_selfplay(
        players,
        scoring,
        &bp,
        ActionMode::Abstract,
        rounds,
        threads,
        seed,
    );
    let crossplay = run_crossplay(
        players,
        scoring,
        &bp,
        ActionMode::Abstract,
        crossplay_rounds,
        threads,
        seed ^ 0xC205,
    );

    let report = EvalReport {
        checkpoint_iterations: hdr.iterations,
        checkpoint_epoch: hdr.epoch,
        blueprint_fallback_rate: bp.fallback_rate(),
        selfplay,
        crossplay,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(p) = out {
        write_json_atomic(&p, &report)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_human(
    players: usize,
    checkpoint: PathBuf,
    search_rounds: u64,
    eval_rounds: u64,
    lbr_iterations: u64,
    br_hands: u64,
    br_opp_samples: u64,
    threads: usize,
    seed: u64,
    scoring: ScoringConfig,
    out: Option<PathBuf>,
) -> Result<()> {
    let (bp, _) = load_blueprint(players, scoring, &checkpoint)?;
    let report: HumanDistillReport = distill_and_benchmark_human(
        players,
        scoring,
        &bp,
        ActionMode::Abstract,
        search_rounds,
        eval_rounds,
        lbr_iterations,
        br_hands,
        br_opp_samples,
        threads,
        seed,
    );
    println!("{}", serde_json::to_string_pretty(&report)?);
    if let Some(p) = out {
        write_json_atomic(&p, &report)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Tiny { threads, out } => cmd_tiny(threads, out),
        Commands::Calibrate {
            players,
            iterations,
            threads,
            royalties,
            naturals,
            out,
        } => cmd_calibrate(
            players,
            iterations,
            threads,
            ScoringConfig {
                royalties,
                naturals,
            },
            out,
        ),
        Commands::Solve {
            players,
            iterations,
            epochs,
            threads,
            seed,
            max_rows,
            royalties,
            naturals,
            checkpoint,
            resume,
            checkpoint_interval_secs,
            out,
        } => cmd_solve(
            players,
            iterations,
            epochs,
            threads,
            seed,
            max_rows,
            ScoringConfig {
                royalties,
                naturals,
            },
            checkpoint,
            resume,
            checkpoint_interval_secs,
            out,
        ),
        Commands::Lbr {
            players,
            checkpoint,
            train_iterations,
            epochs,
            eval_rounds,
            br_hands,
            br_opp_samples,
            threads,
            seed,
            royalties,
            naturals,
            out,
        } => cmd_lbr(
            players,
            checkpoint,
            train_iterations,
            epochs,
            eval_rounds,
            br_hands,
            br_opp_samples,
            threads,
            seed,
            ScoringConfig {
                royalties,
                naturals,
            },
            out,
        ),
        Commands::Eval {
            players,
            checkpoint,
            rounds,
            crossplay_rounds,
            threads,
            seed,
            royalties,
            naturals,
            out,
        } => cmd_eval(
            players,
            checkpoint,
            rounds,
            crossplay_rounds,
            threads,
            seed,
            ScoringConfig {
                royalties,
                naturals,
            },
            out,
        ),
        Commands::Human {
            players,
            checkpoint,
            search_rounds,
            eval_rounds,
            lbr_iterations,
            br_hands,
            br_opp_samples,
            threads,
            seed,
            royalties,
            naturals,
            out,
        } => cmd_human(
            players,
            checkpoint,
            search_rounds,
            eval_rounds,
            lbr_iterations,
            br_hands,
            br_opp_samples,
            threads,
            seed,
            ScoringConfig {
                royalties,
                naturals,
            },
            out,
        ),
    }
}
