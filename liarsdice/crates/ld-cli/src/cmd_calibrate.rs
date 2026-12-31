//! `calibrate` subcommand: timed A1 Dense solves on P=4 & P=8 (`OpenCw` & `NextOnly`),
//! short A2 LBR throughput probes on P=4 & P=8, RAM/visit diagnostics, and 12h/15h compute budget plan.

use std::path::PathBuf;

use anyhow::Result;
use clap::Args;
use ld_abs::ActionMode;
use game_cfr::{clamp_solver_threads, run_es_mccfr, MccfrConfig};
use ld_core::{CallModel, Rules};
use ld_eval::{train_lbr_seat_hit_aware, LbrConfig};
use ld_game::{
    create_a1_dense_table, recommended_a1_capacity, BlueprintPolicy, KeyMode, LiarsDiceGame,
};
use game_store::InfoSetStore;
use serde::{Deserialize, Serialize};

use crate::io::{dense_table_memory_bytes, read_process_rss_mb, write_json_atomic};

const PLAN_TARGET_HOURS: f64 = 12.0;
const PLAN_SOFT_CAP_HOURS: f64 = 15.0;

#[derive(Args, Debug, Clone)]
pub struct CalibrateArgs {
    /// Duration in seconds for each timed A1 Dense solve (`P=4` and `P=8`, `OpenCw` and `NextOnly`).
    #[arg(long, default_value_t = 120.0)]
    pub secs: f64,

    /// Worker threads (clamped strictly to <= 21).
    #[arg(long, default_value_t = 20)]
    pub threads: usize,

    /// Master RNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Duration in seconds for each A2 LBR throughput probe (`P=4` and `P=8`).
    #[arg(long, default_value_t = 20.0)]
    pub lbr_secs: f64,

    /// Optional output path to write the calibration JSON report.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveProbeResult {
    pub p: u8,
    pub call_model: CallModel,
    pub iterations_done: u64,
    pub final_epoch: u32,
    pub elapsed_secs: f64,
    pub iters_per_sec: f64,
    pub allocated_rows: usize,
    pub max_rows: usize,
    pub floats_used: usize,
    pub floats_capacity: usize,
    pub table_capacity_mb: f64,
    pub table_used_mb: f64,
    pub process_rss_mb: Option<f64>,
    pub process_hwm_mb: Option<f64>,
    pub max_visits: u32,
    pub rows_over_24bit: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LbrProbeResult {
    pub p: u8,
    pub call_model: CallModel,
    pub seat: u8,
    pub train_iterations: u64,
    pub train_secs: f64,
    pub iters_per_sec: f64,
    pub allocated_rows: usize,
    pub max_visits: u32,
    pub process_rss_mb: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectedPlayerBudget {
    pub p: u8,
    pub open_est_iters_per_sec: f64,
    pub open_solve_secs: f64,
    pub open_projected_iters: u64,
    pub next_est_iters_per_sec: f64,
    pub next_solve_secs: f64,
    pub next_projected_iters: u64,
    pub lbr_est_iters_per_sec: f64,
    pub lbr_open_secs_per_seat: f64,
    pub lbr_open_total_secs: f64,
    pub lbr_open_projected_iters_per_seat: u64,
    pub lbr_next_secs_per_seat: f64,
    pub lbr_next_total_secs: f64,
    pub eval_and_human_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputePlanProjection {
    pub target_hours: f64,
    pub soft_cap_hours: f64,
    pub total_solve_hours: f64,
    pub total_lbr_hours: f64,
    pub total_eval_human_cont_hours: f64,
    pub total_projected_hours: f64,
    pub fits_12h_target: bool,
    pub fits_15h_soft_cap: bool,
    pub per_p: Vec<ProjectedPlayerBudget>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub threads_used: usize,
    pub probe_secs: f64,
    pub lbr_probe_secs: f64,
    pub solve_probes: Vec<SolveProbeResult>,
    pub lbr_probes: Vec<LbrProbeResult>,
    pub projection: ComputePlanProjection,
}

fn run_a1_probe(
    p: u8,
    call_model: CallModel,
    secs: f64,
    threads: usize,
    seed: u64,
) -> (SolveProbeResult, BlueprintPolicy<game_store::DenseTable>) {
    let rules = Rules::standard(p, call_model);
    let game = LiarsDiceGame::new(rules, KeyMode::A1Dense, ActionMode::Abstract);
    let (max_rows, cap_floats) = recommended_a1_capacity(&rules);
    let table = create_a1_dense_table(&rules, max_rows, cap_floats);

    let cfg = MccfrConfig {
        total_iterations: 2_000_000_000,
        num_epochs: 200,
        num_threads: threads,
        master_seed: seed,
        p_tag: p,
        time_limit_secs: Some(secs.max(0.01)),
        ..MccfrConfig::default()
    };

    let run = run_es_mccfr(&game, &table, &cfg, |_, _, _| {});
    let stats = table.stats();
    let (cap_bytes, used_bytes) = dense_table_memory_bytes(&table);
    let (rss_mb, hwm_mb) = read_process_rss_mb();

    let probe = SolveProbeResult {
        p,
        call_model,
        iterations_done: run.iterations_done,
        final_epoch: run.final_epoch,
        elapsed_secs: run.elapsed_secs,
        iters_per_sec: run.iters_per_sec,
        allocated_rows: stats.allocated_rows,
        max_rows: stats.max_rows,
        floats_used: stats.floats_used,
        floats_capacity: stats.floats_capacity,
        table_capacity_mb: cap_bytes as f64 / (1024.0 * 1024.0),
        table_used_mb: used_bytes as f64 / (1024.0 * 1024.0),
        process_rss_mb: rss_mb,
        process_hwm_mb: hwm_mb,
        max_visits: stats.max_visits,
        rows_over_24bit: stats.rows_over_24bit,
    };

    let bp = BlueprintPolicy::from_game(table, &game);
    (probe, bp)
}

fn run_lbr_probe(
    p: u8,
    bp: &BlueprintPolicy<game_store::DenseTable>,
    lbr_secs: f64,
    threads: usize,
    seed: u64,
) -> LbrProbeResult {
    let rules = Rules::standard(p, CallModel::OpenCw);
    let (hash_buckets, max_rows, capacity_floats) = if lbr_secs < 1.0 {
        (1usize << 18, 100_000, 4_000_000)
    } else if lbr_secs <= 30.0 {
        (1usize << 22, 2_000_000, 80_000_000)
    } else {
        let def = LbrConfig::default_for_standard(p, lbr_secs);
        (def.hash_buckets, def.max_rows, def.capacity_floats)
    };

    let cfg = LbrConfig {
        key_mode: KeyMode::A2Hash,
        deviator_action_mode: ActionMode::FullLegal,
        opponent_action_mode: ActionMode::Abstract,
        train_iterations: 500_000_000,
        time_limit_secs: Some(lbr_secs.max(0.01)),
        num_epochs: 100,
        eval_rounds: if lbr_secs < 1.0 { 2_000 } else { 50_000 },
        num_threads: threads,
        master_seed: seed,
        hash_buckets,
        max_rows,
        capacity_floats,
    };

    let (_lbr_pol, seat_res) = train_lbr_seat_hit_aware(&rules, 0, bp, &cfg);
    let iters_per_sec = if seat_res.train_secs > 0.0 {
        seat_res.train_iterations as f64 / seat_res.train_secs
    } else {
        0.0
    };
    let (rss_mb, _) = read_process_rss_mb();

    LbrProbeResult {
        p,
        call_model: CallModel::OpenCw,
        seat: 0,
        train_iterations: seat_res.train_iterations,
        train_secs: seat_res.train_secs,
        iters_per_sec,
        allocated_rows: seat_res.allocated_rows,
        max_visits: seat_res.max_visits,
        process_rss_mb: rss_mb,
    }
}

/// Interpolates throughput across `P in 4..=8` using log-linear scaling between `P=4` and `P=8`.
fn interp_rate(rate_p4: f64, rate_p8: f64, p: u8) -> f64 {
    let t = (p.saturating_sub(4) as f64) / 4.0;
    if rate_p4 > 0.0 && rate_p8 > 0.0 {
        (rate_p4.ln() * (1.0 - t) + rate_p8.ln() * t).exp()
    } else {
        (rate_p4 * (1.0 - t) + rate_p8 * t).max(0.0)
    }
}

fn build_compute_plan(
    open_p4_rate: f64,
    open_p8_rate: f64,
    next_p4_rate: f64,
    next_p8_rate: f64,
    lbr_p4_rate: f64,
    lbr_p8_rate: f64,
) -> ComputePlanProjection {
    // 12.0 h target budget (43,200 s):
    // - Primary OpenCw solves (P=4..8): 5.0 h = 18,000 s (weighted toward larger P)
    // - Secondary NextOnly solves (P=4..8): 2.0 h = 7,200 s
    // - LBR certification (OpenCw 300s/seat + NextOnly 120s/seat across 30 total seats = 12,600 s = 3.5 h)
    // - Eval + Cross-play + Human + Continuation: ~1.5 h = 5,400 s
    // Total = 12.0 h (well under 15.0 h soft cap).
    let open_weights = [1.0f64, 1.3, 1.6, 2.0, 2.5]; // sum = 8.4
    let open_total_secs = 18_000.0;
    let next_total_secs = 7_200.0;
    let w_sum: f64 = open_weights.iter().sum();

    let mut per_p = Vec::with_capacity(5);
    let mut total_solve_secs = 0.0;
    let mut total_lbr_secs = 0.0;
    let mut total_other_secs = 0.0;

    for (idx, p) in (4u8..=8).enumerate() {
        let open_rate = interp_rate(open_p4_rate, open_p8_rate, p);
        let next_rate = interp_rate(next_p4_rate, next_p8_rate, p);
        let lbr_rate = interp_rate(lbr_p4_rate, lbr_p8_rate, p);

        let open_solve_secs = open_total_secs * (open_weights[idx] / w_sum);
        let next_solve_secs = next_total_secs * (open_weights[idx] / w_sum);
        let lbr_open_secs_per_seat = 300.0;
        let lbr_next_secs_per_seat = 120.0;
        let lbr_open_total_secs = lbr_open_secs_per_seat * (p as f64);
        let lbr_next_total_secs = lbr_next_secs_per_seat * (p as f64);
        let eval_and_human_secs = 1_080.0; // 18 min/P -> 90 min total

        total_solve_secs += open_solve_secs + next_solve_secs;
        total_lbr_secs += lbr_open_total_secs + lbr_next_total_secs;
        total_other_secs += eval_and_human_secs;

        per_p.push(ProjectedPlayerBudget {
            p,
            open_est_iters_per_sec: open_rate,
            open_solve_secs,
            open_projected_iters: (open_rate * open_solve_secs).round() as u64,
            next_est_iters_per_sec: next_rate,
            next_solve_secs,
            next_projected_iters: (next_rate * next_solve_secs).round() as u64,
            lbr_est_iters_per_sec: lbr_rate,
            lbr_open_secs_per_seat,
            lbr_open_total_secs,
            lbr_open_projected_iters_per_seat: (lbr_rate * lbr_open_secs_per_seat).round() as u64,
            lbr_next_secs_per_seat,
            lbr_next_total_secs,
            eval_and_human_secs,
        });
    }

    let total_solve_hours = total_solve_secs / 3600.0;
    let total_lbr_hours = total_lbr_secs / 3600.0;
    let total_eval_human_cont_hours = total_other_secs / 3600.0;
    let total_projected_hours = total_solve_hours + total_lbr_hours + total_eval_human_cont_hours;

    ComputePlanProjection {
        target_hours: PLAN_TARGET_HOURS,
        soft_cap_hours: PLAN_SOFT_CAP_HOURS,
        total_solve_hours,
        total_lbr_hours,
        total_eval_human_cont_hours,
        total_projected_hours,
        fits_12h_target: total_projected_hours <= PLAN_TARGET_HOURS + 1e-9,
        fits_15h_soft_cap: total_projected_hours <= PLAN_SOFT_CAP_HOURS + 1e-9,
        per_p,
    }
}

pub fn run_calibrate(args: &CalibrateArgs) -> Result<()> {
    let threads = clamp_solver_threads(args.threads);

    let (open_p4, bp_p4) = run_a1_probe(4, CallModel::OpenCw, args.secs, threads, args.seed);
    let lbr_p4 = run_lbr_probe(4, &bp_p4, args.lbr_secs, threads, args.seed.wrapping_add(100));
    drop(bp_p4);

    let (next_p4, _) = run_a1_probe(
        4,
        CallModel::NextOnly,
        args.secs,
        threads,
        args.seed.wrapping_add(1),
    );

    let (open_p8, bp_p8) = run_a1_probe(
        8,
        CallModel::OpenCw,
        args.secs,
        threads,
        args.seed.wrapping_add(2),
    );
    let lbr_p8 = run_lbr_probe(8, &bp_p8, args.lbr_secs, threads, args.seed.wrapping_add(101));
    drop(bp_p8);

    let (next_p8, _) = run_a1_probe(
        8,
        CallModel::NextOnly,
        args.secs,
        threads,
        args.seed.wrapping_add(3),
    );

    let projection = build_compute_plan(
        open_p4.iters_per_sec,
        open_p8.iters_per_sec,
        next_p4.iters_per_sec,
        next_p8.iters_per_sec,
        lbr_p4.iters_per_sec,
        lbr_p8.iters_per_sec,
    );

    let report = CalibrationReport {
        threads_used: threads,
        probe_secs: args.secs,
        lbr_probe_secs: args.lbr_secs,
        solve_probes: vec![open_p4, next_p4, open_p8, next_p8],
        lbr_probes: vec![lbr_p4, lbr_p8],
        projection,
    };

    println!("=== Hardware Calibration Report (threads={threads}) ===");
    println!(
        "{:<16} | {:>12} | {:>11} | {:>11} | {:>9} | {:>10} | {:>8}",
        "Solve Probe", "Iters/s", "AllocRows", "FloatsUsed", "Cap (MB)", "MaxVisits", ">24bit"
    );
    println!("{}", "-".repeat(94));
    for sp in &report.solve_probes {
        println!(
            "{:<16} | {:>12.1} | {:>11} | {:>11} | {:>9.1} | {:>10} | {:>8}",
            format!("P={} {:?}", sp.p, sp.call_model),
            sp.iters_per_sec,
            sp.allocated_rows,
            sp.floats_used,
            sp.table_capacity_mb,
            sp.max_visits,
            sp.rows_over_24bit
        );
    }

    println!("\nA2 LBR Probes (Seat 0, OpenCw):");
    for lp in &report.lbr_probes {
        println!(
            "  P={}: {:.1} iters/s ({} iters in {:.2}s), rows={}, max_visits={}",
            lp.p,
            lp.iters_per_sec,
            lp.train_iterations,
            lp.train_secs,
            lp.allocated_rows,
            lp.max_visits
        );
    }

    println!(
        "\nProjected 12h Compute Plan (soft cap 15h): total={:.2}h (solve={:.2}h, lbr={:.2}h, eval/human/cont={:.2}h)",
        report.projection.total_projected_hours,
        report.projection.total_solve_hours,
        report.projection.total_lbr_hours,
        report.projection.total_eval_human_cont_hours
    );
    for b in &report.projection.per_p {
        println!(
            "  P={}: OpenCw {:.0}s (~{:.1}M iters @ {:.0}/s) | NextOnly {:.0}s (~{:.1}M iters @ {:.0}/s) | LBR ~{:.1}M iters/seat",
            b.p,
            b.open_solve_secs,
            b.open_projected_iters as f64 / 1e6,
            b.open_est_iters_per_sec,
            b.next_solve_secs,
            b.next_projected_iters as f64 / 1e6,
            b.next_est_iters_per_sec,
            b.lbr_open_projected_iters_per_seat as f64 / 1e6
        );
    }

    if let Some(ref out_path) = args.out {
        write_json_atomic(out_path, &report)?;
    }

    println!("\n{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
