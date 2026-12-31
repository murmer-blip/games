//! `lbr`, `eval`, and `compare-models` subcommands.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use ld_abs::ActionMode;
use game_cfr::clamp_solver_threads;
use ld_core::{CallModel, Rules};
use ld_eval::{
    run_crossplay, write_call_curve_csv, write_crossplay_json, write_open_vs_next_json,
    write_opening_csv, write_raise_csv, LbrConfig, LbrReport, SummaryExport,
};

use crate::io::{
    validate_epochs, write_file_atomic_with, write_json_atomic, AbstractionArg, CallModelArg,
    LoadedBlueprint,
};

#[derive(Args, Debug, Clone)]
pub struct LbrArgs {
    /// Number of players (4..=8).
    #[arg(long, value_parser = clap::value_parser!(u8).range(4..=8))]
    pub p: u8,

    /// Calling rule model (`open` = OpenCw, `next` = NextOnly).
    #[arg(long, value_enum)]
    pub call_model: CallModelArg,

    /// Blueprint infoset abstraction (`a1` or `a2`).
    #[arg(long, value_enum, default_value_t = AbstractionArg::A1)]
    pub abstraction: AbstractionArg,

    /// Path to trained blueprint checkpoint `.bin`.
    #[arg(long)]
    pub blueprint: PathBuf,

    /// Wall-clock training budget per seat in seconds.
    #[arg(long, default_value_t = 300.0)]
    pub secs_per_seat: f64,

    /// Maximum single-player ES-MCCFR training iterations per seat.
    #[arg(long, default_value_t = 500_000_000)]
    pub iters_per_seat: u64,

    /// Paired CRN evaluation rounds per seat.
    #[arg(long, default_value_t = 4_000_000)]
    pub eval_rounds: u64,

    /// Worker threads (clamped strictly to <= 21).
    #[arg(long, default_value_t = 20)]
    pub threads: usize,

    /// Master RNG seed.
    #[arg(long, default_value_t = 9001)]
    pub seed: u64,

    /// Output path for `LbrReport` JSON.
    #[arg(long)]
    pub out: PathBuf,

    /// Optional override for LBR `HashTable` bucket count.
    #[arg(long)]
    pub hash_buckets: Option<usize>,

    /// Optional override for LBR `HashTable` max rows.
    #[arg(long)]
    pub max_rows: Option<usize>,

    /// Optional override for LBR `HashTable` float capacity.
    #[arg(long)]
    pub capacity_floats: Option<usize>,

    /// Optional override for LBR Linear-CFR epochs (default 100).
    #[arg(long)]
    pub epochs: Option<u32>,
}

#[derive(Args, Debug, Clone)]
pub struct EvalArgs {
    /// Number of players (4..=8).
    #[arg(long, value_parser = clap::value_parser!(u8).range(4..=8))]
    pub p: u8,

    /// Calling rule model (`open` = OpenCw, `next` = NextOnly).
    #[arg(long, value_enum)]
    pub call_model: CallModelArg,

    /// Blueprint infoset abstraction (`a1` or `a2`).
    #[arg(long, value_enum, default_value_t = AbstractionArg::A1)]
    pub abstraction: AbstractionArg,

    /// Path to trained blueprint checkpoint `.bin`.
    #[arg(long)]
    pub blueprint: PathBuf,

    /// Optional path to `LbrReport` JSON to embed in `summary_P{P}{suffix}.json`.
    #[arg(long)]
    pub lbr_json: Option<PathBuf>,

    /// Number of self-play rounds with telemetry.
    #[arg(long, default_value_t = 100_000_000)]
    pub rounds: u64,

    /// Number of rounds per cross-play scenario.
    #[arg(long, default_value_t = 10_000_000)]
    pub crossplay_rounds: u64,

    /// Worker threads (clamped strictly to <= 21).
    #[arg(long, default_value_t = 20)]
    pub threads: usize,

    /// Master RNG seed.
    #[arg(long, default_value_t = 7001)]
    pub seed: u64,

    /// Output directory for summary JSON, CSVs, and cross-play JSON.
    #[arg(long)]
    pub out_dir: PathBuf,

    /// Optional filename suffix (e.g. `_next` for `NextOnly` so files don't clobber).
    #[arg(long, default_value = "")]
    pub suffix: String,
}

#[derive(Args, Debug, Clone)]
pub struct CompareModelsArgs {
    /// Path to `OpenCw` `SummaryExport` JSON.
    #[arg(long)]
    pub open_summary: PathBuf,

    /// Path to `NextOnly` `SummaryExport` JSON.
    #[arg(long)]
    pub next_summary: PathBuf,

    /// Output path for `OpenVsNextComparison` JSON.
    #[arg(long)]
    pub out: PathBuf,
}

pub fn run_lbr(args: &LbrArgs) -> Result<()> {
    let call_model = args.call_model.to_call_model();
    let rules = Rules::standard(args.p, call_model);
    let threads = clamp_solver_threads(args.threads);
    let bp = LoadedBlueprint::load(&args.blueprint, rules, args.abstraction)?;

    let mut cfg = LbrConfig::default_for_standard(args.p, args.secs_per_seat);
    cfg.train_iterations = args.iters_per_seat;
    cfg.time_limit_secs = if args.secs_per_seat.is_finite() && args.secs_per_seat > 0.0 {
        Some(args.secs_per_seat)
    } else {
        None
    };
    cfg.eval_rounds = args.eval_rounds;
    cfg.num_threads = threads;
    cfg.master_seed = args.seed;
    if let Some(epochs) = args.epochs {
        validate_epochs(epochs)?;
        cfg.num_epochs = epochs;
    }
    if let Some(buckets) = args.hash_buckets {
        cfg.hash_buckets = buckets;
    }
    if let Some(max_rows) = args.max_rows {
        cfg.max_rows = max_rows;
    }
    if let Some(cap_floats) = args.capacity_floats {
        cfg.capacity_floats = cap_floats;
    }

    let report = bp.certify_lbr(&rules, &cfg);
    write_json_atomic(&args.out, &report)?;

    println!("=== LBR Certification (P={}, {:?}) ===", report.p, report.call_model);
    for s in &report.seats {
        println!(
            "  Seat {}: base_loss={:.6}, lbr_loss={:.6}, gain={:+.6} ± {:.6} (95% CI), fb={:.4}, iters={}, rows={}, max_v={}",
            s.seat,
            s.baseline_loss,
            s.lbr_loss,
            s.gain,
            s.gain_ci95,
            s.deviator_fallback_rate,
            s.train_iterations,
            s.allocated_rows,
            s.max_visits
        );
    }
    println!(
        "max_seat_gain={:.6}, nash_conv={:.6} (se={:.6}), passed_target_0_4pp={}, passed_hard_1_0pp={}",
        report.max_seat_gain,
        report.nash_conv,
        report.nash_conv_se,
        report.passed_target_0_4pp,
        report.passed_hard_1_0pp
    );
    println!("Wrote LBR report to {}", args.out.display());

    Ok(())
}

pub fn run_eval(args: &EvalArgs) -> Result<()> {
    let call_model = args.call_model.to_call_model();
    let rules = Rules::standard(args.p, call_model);
    let threads = clamp_solver_threads(args.threads);
    let bp = LoadedBlueprint::load(&args.blueprint, rules, args.abstraction)?;

    let lbr: Option<LbrReport> = if let Some(ref lbr_path) = args.lbr_json {
        let raw = fs::read_to_string(lbr_path)
            .with_context(|| format!("failed to read LBR JSON {}", lbr_path.display()))?;
        let parsed: LbrReport = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse LBR JSON {}", lbr_path.display()))?;
        if parsed.p != args.p || parsed.call_model != call_model {
            bail!(
                "LBR JSON {} has (P={}, {:?}), expected (P={}, {:?})",
                lbr_path.display(),
                parsed.p,
                parsed.call_model,
                args.p,
                call_model
            );
        }
        Some(parsed)
    } else {
        None
    };

    let (selfplay, telemetry) =
        bp.simulate_selfplay_with_telemetry(ActionMode::Abstract, args.rounds, threads, args.seed);

    let crossplay = run_crossplay(
        &rules,
        bp.as_policy(),
        ActionMode::Abstract,
        args.crossplay_rounds,
        threads,
        args.seed.wrapping_add(1),
    );

    fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("failed to create out_dir {}", args.out_dir.display()))?;

    let p = args.p;
    let sfx = &args.suffix;
    let summary_path = args.out_dir.join(format!("summary_P{p}{sfx}.json"));
    let opening_path = args.out_dir.join(format!("opening_P{p}{sfx}.csv"));
    let call_curve_path = args.out_dir.join(format!("call_curve_P{p}{sfx}.csv"));
    let raise_path = args.out_dir.join(format!("raise_P{p}{sfx}.csv"));
    let crossplay_path = args.out_dir.join(format!("crossplay_P{p}{sfx}.json"));

    let summary = SummaryExport {
        p,
        call_model,
        selfplay,
        lbr,
    };

    // Write companion CSV/JSON artifacts first (each atomically via .tmp + rename),
    // then write `summary_P{P}{suffix}.json` last so it acts as a safe completion sentinel.
    write_file_atomic_with(&opening_path, |tmp| {
        write_opening_csv(tmp, &rules, bp.as_policy(), ActionMode::Abstract)
    })?;
    write_file_atomic_with(&call_curve_path, |tmp| {
        write_call_curve_csv(tmp, &telemetry)
    })?;
    write_file_atomic_with(&raise_path, |tmp| write_raise_csv(tmp, &telemetry))?;
    write_file_atomic_with(&crossplay_path, |tmp| {
        write_crossplay_json(tmp, &crossplay)
    })?;
    write_json_atomic(&summary_path, &summary)?;

    println!(
        "=== Eval Complete (P={p}, {:?}, rounds={}, crossplay={}) ===",
        call_model, args.rounds, args.crossplay_rounds
    );
    println!("  seat_losses: {:?}", summary.selfplay.seat_losses);
    println!(
        "  mean_bids={:.3}, oot_call_rate={:.5}, wild_break_rate={:.5}, fallback_rate={:.6}",
        summary.selfplay.mean_bids_per_round,
        summary.selfplay.oot_call_rate,
        summary.selfplay.wild_break_rate,
        summary.selfplay.fallback_decision_rate
    );
    println!(
        "  outputs: {}, {}, {}, {}, {}",
        summary_path.display(),
        opening_path.display(),
        call_curve_path.display(),
        raise_path.display(),
        crossplay_path.display()
    );

    Ok(())
}

pub fn run_compare_models(args: &CompareModelsArgs) -> Result<()> {
    let open_raw = fs::read_to_string(&args.open_summary).with_context(|| {
        format!(
            "failed to read OpenCw summary {}",
            args.open_summary.display()
        )
    })?;
    let next_raw = fs::read_to_string(&args.next_summary).with_context(|| {
        format!(
            "failed to read NextOnly summary {}",
            args.next_summary.display()
        )
    })?;

    let open_summary: SummaryExport = serde_json::from_str(&open_raw).with_context(|| {
        format!(
            "failed to parse OpenCw summary {}",
            args.open_summary.display()
        )
    })?;
    let next_summary: SummaryExport = serde_json::from_str(&next_raw).with_context(|| {
        format!(
            "failed to parse NextOnly summary {}",
            args.next_summary.display()
        )
    })?;

    if open_summary.p != next_summary.p {
        bail!(
            "OpenCw summary P={} does not match NextOnly summary P={}",
            open_summary.p,
            next_summary.p
        );
    }
    if open_summary.call_model != CallModel::OpenCw {
        bail!(
            "--open-summary {} must have CallModel::OpenCw, found {:?}",
            args.open_summary.display(),
            open_summary.call_model
        );
    }
    if next_summary.call_model != CallModel::NextOnly {
        bail!(
            "--next-summary {} must have CallModel::NextOnly, found {:?}",
            args.next_summary.display(),
            next_summary.call_model
        );
    }

    write_file_atomic_with(&args.out, |tmp| {
        write_open_vs_next_json(tmp, &open_summary, &next_summary)
    })?;
    println!(
        "Wrote OpenCw vs NextOnly comparison for P={} to {}",
        open_summary.p,
        args.out.display()
    );
    Ok(())
}
