//! `human` subcommand: per-P and universal cross-P optimization of `H(theta)` (`H1`, `H2`, `H3`)
//! with LBR certification and JSON export (`human_P{P}.json` and `human_universal.json`).

use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use ld_abs::ActionMode;
use game_cfr::clamp_solver_threads;
use ld_core::{CallModel, Policy, Rules};
use ld_eval::LbrConfig;
use ld_game::KeyMode;
use ld_human::{
    evaluate_human_level, optimize_human_for_p, optimize_universal_human, write_human_json,
    HumanLevelResult, HumanReport, OptimizeConfig, SeedConfig, UniversalHumanParams,
};
use serde::{Deserialize, Serialize};

use crate::io::{
    parse_p_list, write_json_atomic, AbstractionArg, CallModelArg, LoadedBlueprint,
};

#[derive(Args, Debug, Clone)]
pub struct HumanArgs {
    /// Calling rule model (`open` = OpenCw, `next` = NextOnly).
    #[arg(long, value_enum, default_value_t = CallModelArg::Open)]
    pub call_model: CallModelArg,

    /// Blueprint infoset abstraction (`a1` or `a2`).
    #[arg(long, value_enum, default_value_t = AbstractionArg::A1)]
    pub abstraction: AbstractionArg,

    /// Directory containing trained blueprint checkpoints.
    #[arg(long)]
    pub blueprint_dir: PathBuf,

    /// Filename pattern inside `--blueprint-dir` where `{P}` is substituted with player count.
    #[arg(long, default_value = "blueprint_P{P}.bin")]
    pub blueprint_pattern: String,

    /// Comma-separated list of player counts in `4..=8`.
    #[arg(long, default_value = "4,5,6,7,8")]
    pub p_list: String,

    /// Output directory for `human_P{P}.json` and `human_universal.json`.
    #[arg(long)]
    pub out_dir: PathBuf,

    /// Self-play rounds for blueprint distillation seeding.
    #[arg(long, default_value_t = 1_000_000)]
    pub seed_rounds: u64,

    /// Screening stage CRN rounds.
    #[arg(long, default_value_t = 200_000)]
    pub screen_rounds: u64,

    /// Confirmation stage CRN rounds.
    #[arg(long, default_value_t = 2_000_000)]
    pub confirm_rounds: u64,

    /// All-human table self-play rounds.
    #[arg(long, default_value_t = 1_000_000)]
    pub all_human_rounds: u64,

    /// LBR training seconds per seat for certifying top-K human candidates (<= 0 disables LBR).
    #[arg(long, default_value_t = 20.0)]
    pub lbr_secs_per_seat: f64,

    /// LBR paired CRN evaluation rounds per seat.
    #[arg(long, default_value_t = 2_000_000)]
    pub lbr_eval_rounds: u64,

    /// Number of top EV candidates certified by LBR.
    #[arg(long, default_value_t = 5)]
    pub top_k: usize,

    /// Worker threads (clamped strictly to <= 21).
    #[arg(long, default_value_t = 20)]
    pub threads: usize,

    /// Master RNG seed.
    #[arg(long, default_value_t = 5001)]
    pub seed: u64,

    /// Optional maximum coordinate-search passes per level (default 3).
    #[arg(long, default_value_t = 3)]
    pub max_coord_passes: usize,

    /// Optional override for LBR max iterations per seat.
    #[arg(long)]
    pub lbr_iters_per_seat: Option<u64>,

    /// Optional override for LBR `HashTable` bucket count.
    #[arg(long)]
    pub lbr_hash_buckets: Option<usize>,

    /// Optional override for LBR `HashTable` max rows.
    #[arg(long)]
    pub lbr_max_rows: Option<usize>,

    /// Optional override for LBR `HashTable` float capacity.
    #[arg(long)]
    pub lbr_capacity_floats: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalPerPEval {
    pub p: u8,
    pub universal_levels: Vec<HumanLevelResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalHumanReport {
    pub call_model: CallModel,
    pub p_list: Vec<u8>,
    pub universal_params: Vec<UniversalHumanParams>,
    pub per_p_evaluations: Vec<UniversalPerPEval>,
}

fn build_human_lbr_cfg(p: u8, args: &HumanArgs, threads: usize) -> Option<LbrConfig> {
    if !args.lbr_secs_per_seat.is_finite()
        || args.lbr_secs_per_seat <= 0.0
        || args.lbr_eval_rounds == 0
    {
        return None;
    }

    let (def_buckets, def_rows, def_floats) = if args.lbr_secs_per_seat < 1.0 {
        (1usize << 16, 65_536, 2_500_000)
    } else if args.lbr_secs_per_seat <= 30.0 {
        (1usize << 22, 2_000_000, 80_000_000)
    } else {
        let def = LbrConfig::default_for_standard(p, args.lbr_secs_per_seat);
        (def.hash_buckets, def.max_rows, def.capacity_floats)
    };

    Some(LbrConfig {
        key_mode: KeyMode::A2Hash,
        deviator_action_mode: ActionMode::FullLegal,
        opponent_action_mode: ActionMode::FullLegal,
        train_iterations: args.lbr_iters_per_seat.unwrap_or(50_000_000),
        time_limit_secs: Some(args.lbr_secs_per_seat),
        num_epochs: 100,
        eval_rounds: args.lbr_eval_rounds,
        num_threads: threads,
        master_seed: args.seed.wrapping_add(0x4C42_0000),
        hash_buckets: args.lbr_hash_buckets.unwrap_or(def_buckets),
        max_rows: args.lbr_max_rows.unwrap_or(def_rows),
        capacity_floats: args.lbr_capacity_floats.unwrap_or(def_floats),
    })
}

pub fn run_human(args: &HumanArgs) -> Result<()> {
    let call_model = args.call_model.to_call_model();
    let p_list = parse_p_list(&args.p_list)?;
    let threads = clamp_solver_threads(args.threads);

    fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("failed to create out_dir {}", args.out_dir.display()))?;

    let mut blueprints: Vec<(u8, Rules, LoadedBlueprint)> = Vec::with_capacity(p_list.len());
    for &p in &p_list {
        let rules = Rules::standard(p, call_model);
        let filename = args.blueprint_pattern.replace("{P}", &p.to_string());
        let bp_path = args.blueprint_dir.join(&filename);
        let bp = LoadedBlueprint::load(&bp_path, rules, args.abstraction)?;
        blueprints.push((p, rules, bp));
    }

    let seed_cfg = SeedConfig {
        sample_rounds: args.seed_rounds,
        num_threads: threads,
        seed: args.seed,
    };

    // 1. Per-P optimization for each P in p_list.
    let mut reports: Vec<HumanReport> = Vec::with_capacity(blueprints.len());
    for (p, rules, bp) in &blueprints {
        let opt_cfg = OptimizeConfig {
            screen_rounds: args.screen_rounds,
            confirm_rounds: args.confirm_rounds,
            max_coord_passes: args.max_coord_passes,
            top_k_for_lbr: args.top_k,
            all_human_rounds: args.all_human_rounds,
            lbr_cfg: build_human_lbr_cfg(*p, args, threads),
            num_threads: threads,
            seed: args.seed.wrapping_add(*p as u64 * 17),
        };
        let report =
            optimize_human_for_p(rules, bp.as_policy(), ActionMode::Abstract, &seed_cfg, &opt_cfg);
        reports.push(report);
    }

    // 2. Universal cross-P optimization.
    let bp_refs: Vec<&dyn Policy> = blueprints.iter().map(|(_, _, bp)| bp.as_policy()).collect();
    let uni_opt_cfg = OptimizeConfig {
        screen_rounds: args.screen_rounds,
        confirm_rounds: args.confirm_rounds,
        max_coord_passes: args.max_coord_passes,
        top_k_for_lbr: args.top_k,
        all_human_rounds: args.all_human_rounds,
        lbr_cfg: None,
        num_threads: threads,
        seed: args.seed.wrapping_add(0x554E_0000),
    };
    let universal_params = optimize_universal_human(
        &p_list,
        call_model,
        &bp_refs,
        ActionMode::Abstract,
        &uni_opt_cfg,
    );

    // 3. Evaluate each universal level at every P to populate `report.universal_levels`
    //    and write `human_P{P}.json`.
    let mut per_p_evaluations = Vec::with_capacity(blueprints.len());
    for (report, (p, rules, bp)) in reports.iter_mut().zip(blueprints.iter()) {
        let eval_cfg = OptimizeConfig {
            screen_rounds: args.screen_rounds,
            confirm_rounds: args.confirm_rounds,
            max_coord_passes: args.max_coord_passes,
            top_k_for_lbr: args.top_k,
            all_human_rounds: args.all_human_rounds,
            lbr_cfg: build_human_lbr_cfg(*p, args, threads),
            num_threads: threads,
            seed: args.seed.wrapping_add(0x754E_0000 + *p as u64 * 31),
        };

        let uni_levels: Vec<HumanLevelResult> = universal_params
            .iter()
            .map(|u| {
                evaluate_human_level(
                    rules,
                    bp.as_policy(),
                    ActionMode::Abstract,
                    u.to_params_for_p(*p),
                    &eval_cfg,
                )
            })
            .collect();

        report.universal_levels = uni_levels.clone();
        per_p_evaluations.push(UniversalPerPEval {
            p: *p,
            universal_levels: uni_levels,
        });

        let p_path = args.out_dir.join(format!("human_P{p}.json"));
        write_human_json(&p_path, report)?;
        println!(
            "P={p}: H1={:+.4}pp, H2={:+.4}pp, H3={:+.4}pp (pure-vs-mixed gap={:+.4}pp) -> {}",
            report.levels[0].ev_loss_vs_blueprint * 100.0,
            report.levels[1].ev_loss_vs_blueprint * 100.0,
            report.levels[2].ev_loss_vs_blueprint * 100.0,
            report.pure_vs_mixed_ev_gap * 100.0,
            p_path.display()
        );
    }

    // 4. Write `human_universal.json`.
    let uni_report = UniversalHumanReport {
        call_model,
        p_list,
        universal_params,
        per_p_evaluations,
    };
    let uni_path = args.out_dir.join("human_universal.json");
    write_json_atomic(&uni_path, &uni_report)?;
    println!("Wrote universal human report to {}", uni_path.display());

    Ok(())
}
