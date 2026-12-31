//! `solve` subcommand: A1 Dense (`DenseTable`) and A2 Hash (`HashTable`) ES-MCCFR solver
//! with atomic periodic quiescent checkpoints and validated `--resume`.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use ld_abs::ActionMode;
use game_cfr::{clamp_solver_threads, run_es_mccfr, MccfrConfig};
use ld_core::{CallModel, Rules};
use ld_game::{create_a1_dense_table, recommended_a1_capacity, LiarsDiceGame};
use game_store::{
    load_dense, load_hash, save_dense, save_hash, CheckpointHeader, HashTable, InfoSetStore,
    StoreKind,
};
use serde::{Deserialize, Serialize};

use crate::io::{
    default_a2_capacity, dense_table_memory_bytes, ensure_parent_dir, hash_table_memory_bytes,
    validate_epochs, AbstractionArg, CallModelArg,
};

#[derive(Args, Debug, Clone)]
pub struct SolveArgs {
    /// Number of players (4..=8).
    #[arg(long, value_parser = clap::value_parser!(u8).range(4..=8))]
    pub p: u8,

    /// Calling rule model (`open` = OpenCw, `next` = NextOnly).
    #[arg(long, value_enum)]
    pub call_model: CallModelArg,

    /// Infoset abstraction (`a1` = DenseTable, `a2` = HashTable).
    #[arg(long, value_enum, default_value_t = AbstractionArg::A1)]
    pub abstraction: AbstractionArg,

    /// Target cumulative ES-MCCFR iterations.
    #[arg(long, default_value_t = 400_000_000)]
    pub iterations: u64,

    /// Optional wall-clock limit in seconds.
    #[arg(long)]
    pub time_limit_secs: Option<f64>,

    /// Number of 1-based Linear-CFR epochs.
    #[arg(long, default_value_t = 200)]
    pub epochs: u32,

    /// Worker thread count (clamped strictly to <= 21).
    #[arg(long, default_value_t = 20)]
    pub threads: usize,

    /// Master RNG seed.
    #[arg(long, default_value_t = 20_261_224)]
    pub seed: u64,

    /// Periodic quiescent checkpoint interval in seconds (<= 0 disables periodic saves).
    #[arg(long, default_value_t = 900.0)]
    pub checkpoint_secs: f64,

    /// Output checkpoint binary path.
    #[arg(long)]
    pub out: PathBuf,

    /// Optional existing checkpoint path to resume from (validates `config_hash`).
    #[arg(long)]
    pub resume: Option<PathBuf>,

    /// Optional override for A2 `HashTable` bucket count.
    #[arg(long)]
    pub hash_buckets: Option<usize>,

    /// Optional override for arena `max_rows`.
    #[arg(long)]
    pub max_rows: Option<usize>,

    /// Optional override for arena `capacity_floats`.
    #[arg(long)]
    pub capacity_floats: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveSummary {
    pub p: u8,
    pub call_model: CallModel,
    pub abstraction: String,
    pub config_hash: String,
    pub resumed_from_iterations: u64,
    pub resumed_from_epoch: u32,
    pub iterations_done: u64,
    pub final_epoch: u32,
    pub elapsed_secs: f64,
    pub iters_per_sec: f64,
    pub stopped_by_time_limit: bool,
    pub allocated_rows: usize,
    pub max_rows: usize,
    pub floats_used: usize,
    pub floats_capacity: usize,
    pub table_capacity_mb: f64,
    pub table_used_mb: f64,
    pub max_visits: u32,
    pub rows_over_24bit: usize,
    pub out: String,
}

fn validate_resume_schedule(
    target_iterations: u64,
    target_epochs: u32,
    start_iteration: u64,
    start_epoch: u32,
) -> Result<()> {
    if target_epochs < start_epoch {
        bail!(
            "invalid --resume schedule: --epochs ({target_epochs}) < checkpoint epoch ({start_epoch}); \
             preserve the original (--iterations, --epochs) schedule when resuming, or scale --epochs \
             proportionally when extending --iterations"
        );
    }
    let epoch_start =
        (((start_epoch as u128) - 1) * (target_iterations as u128) / (target_epochs as u128))
            as u64;
    if epoch_start > start_iteration {
        bail!(
            "invalid --resume schedule: epoch {start_epoch} under (--iterations={target_iterations}, \
             --epochs={target_epochs}) starts at iteration {epoch_start}, which exceeds checkpoint \
             iterations ({start_iteration}) and would silently skip {} iterations; preserve the \
             original schedule when resuming, or scale --epochs proportionally when extending --iterations",
            epoch_start - start_iteration
        );
    }
    Ok(())
}

pub fn run_solve(args: &SolveArgs) -> Result<()> {
    validate_epochs(args.epochs)?;
    let call_model = args.call_model.to_call_model();
    let rules = Rules::standard(args.p, call_model);
    let key_mode = args.abstraction.to_key_mode();
    let game = LiarsDiceGame::new(rules, key_mode, ActionMode::Abstract);
    let config_hash = game.config_hash();
    let threads = clamp_solver_threads(args.threads);

    ensure_parent_dir(&args.out)?;

    let checkpoint_interval_secs = if args.checkpoint_secs.is_finite() && args.checkpoint_secs > 0.0
    {
        Some(args.checkpoint_secs)
    } else {
        None
    };

    let summary = match args.abstraction {
        AbstractionArg::A1 => {
            let (table, start_iteration, start_epoch) = if let Some(ref resume_path) = args.resume {
                let (tbl, hdr) = load_dense(resume_path, config_hash).with_context(|| {
                    format!(
                        "failed to resume A1 DenseTable checkpoint {}",
                        resume_path.display()
                    )
                })?;
                let start_epoch = hdr.epoch.max(1);
                validate_resume_schedule(args.iterations, args.epochs, hdr.iterations, start_epoch)?;
                (tbl, hdr.iterations, start_epoch)
            } else {
                let (rec_rows, rec_floats) = recommended_a1_capacity(&rules);
                let max_rows = args.max_rows.unwrap_or(rec_rows);
                let cap_floats = args.capacity_floats.unwrap_or(rec_floats);
                (create_a1_dense_table(&rules, max_rows, cap_floats), 0, 1)
            };

            let cfg = MccfrConfig {
                total_iterations: args.iterations,
                num_epochs: args.epochs,
                num_threads: threads,
                master_seed: args.seed,
                p_tag: args.p,
                start_iteration,
                start_epoch,
                time_limit_secs: args.time_limit_secs,
                checkpoint_interval_secs,
                single_traverser: None,
            };

            let out_path = &args.out;
            let run = run_es_mccfr(&game, &table, &cfg, |iters, epoch, store| {
                let hdr = CheckpointHeader {
                    config_hash,
                    iterations: iters,
                    epoch,
                    store_kind: StoreKind::Dense,
                };
                if let Err(err) = save_dense(out_path, store, hdr) {
                    eprintln!(
                        "[warn] periodic A1 checkpoint save to {} failed at iter={iters}, epoch={epoch}: {err:#}",
                        out_path.display()
                    );
                }
            });

            let final_hdr = CheckpointHeader {
                config_hash,
                iterations: run.iterations_done,
                epoch: run.final_epoch,
                store_kind: StoreKind::Dense,
            };
            save_dense(out_path, &table, final_hdr).with_context(|| {
                format!(
                    "failed to write final A1 checkpoint to {}",
                    out_path.display()
                )
            })?;

            let stats = table.stats();
            let (cap_bytes, used_bytes) = dense_table_memory_bytes(&table);
            SolveSummary {
                p: args.p,
                call_model,
                abstraction: args.abstraction.as_str().to_string(),
                config_hash: format!("{config_hash:#018x}"),
                resumed_from_iterations: start_iteration,
                resumed_from_epoch: start_epoch,
                iterations_done: run.iterations_done,
                final_epoch: run.final_epoch,
                elapsed_secs: run.elapsed_secs,
                iters_per_sec: run.iters_per_sec,
                stopped_by_time_limit: run.stopped_by_time_limit,
                allocated_rows: stats.allocated_rows,
                max_rows: stats.max_rows,
                floats_used: stats.floats_used,
                floats_capacity: stats.floats_capacity,
                table_capacity_mb: cap_bytes as f64 / (1024.0 * 1024.0),
                table_used_mb: used_bytes as f64 / (1024.0 * 1024.0),
                max_visits: stats.max_visits,
                rows_over_24bit: stats.rows_over_24bit,
                out: out_path.display().to_string(),
            }
        }
        AbstractionArg::A2 => {
            let (table, start_iteration, start_epoch) = if let Some(ref resume_path) = args.resume {
                let (tbl, hdr) = load_hash(resume_path, config_hash).with_context(|| {
                    format!(
                        "failed to resume A2 HashTable checkpoint {}",
                        resume_path.display()
                    )
                })?;
                let start_epoch = hdr.epoch.max(1);
                validate_resume_schedule(args.iterations, args.epochs, hdr.iterations, start_epoch)?;
                (tbl, hdr.iterations, start_epoch)
            } else {
                let (def_buckets, def_rows, def_floats) = default_a2_capacity(args.p);
                let buckets = args.hash_buckets.unwrap_or(def_buckets);
                let max_rows = args.max_rows.unwrap_or(def_rows);
                let cap_floats = args.capacity_floats.unwrap_or(def_floats);
                (HashTable::new(buckets, max_rows, cap_floats), 0, 1)
            };

            let cfg = MccfrConfig {
                total_iterations: args.iterations,
                num_epochs: args.epochs,
                num_threads: threads,
                master_seed: args.seed,
                p_tag: args.p,
                start_iteration,
                start_epoch,
                time_limit_secs: args.time_limit_secs,
                checkpoint_interval_secs,
                single_traverser: None,
            };

            let out_path = &args.out;
            let run = run_es_mccfr(&game, &table, &cfg, |iters, epoch, store| {
                let hdr = CheckpointHeader {
                    config_hash,
                    iterations: iters,
                    epoch,
                    store_kind: StoreKind::Hash,
                };
                if let Err(err) = save_hash(out_path, store, hdr) {
                    eprintln!(
                        "[warn] periodic A2 checkpoint save to {} failed at iter={iters}, epoch={epoch}: {err:#}",
                        out_path.display()
                    );
                }
            });

            let final_hdr = CheckpointHeader {
                config_hash,
                iterations: run.iterations_done,
                epoch: run.final_epoch,
                store_kind: StoreKind::Hash,
            };
            save_hash(out_path, &table, final_hdr).with_context(|| {
                format!(
                    "failed to write final A2 checkpoint to {}",
                    out_path.display()
                )
            })?;

            let stats = table.stats();
            let (cap_bytes, used_bytes) = hash_table_memory_bytes(&table);
            SolveSummary {
                p: args.p,
                call_model,
                abstraction: args.abstraction.as_str().to_string(),
                config_hash: format!("{config_hash:#018x}"),
                resumed_from_iterations: start_iteration,
                resumed_from_epoch: start_epoch,
                iterations_done: run.iterations_done,
                final_epoch: run.final_epoch,
                elapsed_secs: run.elapsed_secs,
                iters_per_sec: run.iters_per_sec,
                stopped_by_time_limit: run.stopped_by_time_limit,
                allocated_rows: stats.allocated_rows,
                max_rows: stats.max_rows,
                floats_used: stats.floats_used,
                floats_capacity: stats.floats_capacity,
                table_capacity_mb: cap_bytes as f64 / (1024.0 * 1024.0),
                table_used_mb: used_bytes as f64 / (1024.0 * 1024.0),
                max_visits: stats.max_visits,
                rows_over_24bit: stats.rows_over_24bit,
                out: out_path.display().to_string(),
            }
        }
    };

    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
