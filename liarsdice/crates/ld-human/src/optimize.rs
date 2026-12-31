//! Coordinate search optimizer with successive halving, paired CRN evaluation, LBR exploitability
//! selection, universal cross-P optimization, and `human_P{P}.json` export.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use ld_abs::ActionMode;
use game_cfr::clamp_solver_threads;
use ld_core::{derive_seed, CallModel, Policy, Rules};
use ld_eval::{
    certify_policy_lbr, evaluate_candidate_vs_field_crn_fast, simulate_selfplay, AllSeatsCrnResult,
    LbrConfig, LbrReport,
};
use serde::{Deserialize, Serialize};

use crate::distill::{seed_from_blueprint, SeedConfig};
use crate::family::{
    default_b_pure, default_b_wild, round_half, HumanLevel, HumanParams, HumanPolicy,
    UniversalHumanParams,
};

/// Configuration for coordinate search optimization and optional LBR certification of `H(theta)`.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizeConfig {
    /// Fast screening stage rounds (total across seats, e.g. `200_000`).
    pub screen_rounds: u64,
    /// Final confirmation stage rounds (total across seats, e.g. `2_000_000`, SE ~ 0.03 pp).
    pub confirm_rounds: u64,
    /// Maximum coordinate search passes per level (default `3`).
    pub max_coord_passes: usize,
    /// Number of top EV candidates certified by LBR to pick the lowest-exploitability one.
    pub top_k_for_lbr: usize,
    /// Number of rounds for all-H table self-play seat loss evaluation.
    pub all_human_rounds: u64,
    /// Optional LBR configuration for certifying top-K candidates on all-H tables.
    pub lbr_cfg: Option<LbrConfig>,
    /// Requested worker thread count (strictly clamped to `<= 21`).
    pub num_threads: usize,
    /// Master RNG seed for reproducible CRN evaluation.
    pub seed: u64,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            screen_rounds: 200_000,
            confirm_rounds: 2_000_000,
            max_coord_passes: 3,
            top_k_for_lbr: 10,
            all_human_rounds: 1_000_000,
            lbr_cfg: None,
            num_threads: 20,
            seed: 0x4855_4D41_4E5F_4F50,
        }
    }
}

/// Evaluation and certification summary for a single human strategy level (`H1`, `H2`, or `H3`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanLevelResult {
    pub level: HumanLevel,
    pub params: HumanParams,
    /// `mean_loss_vs_blueprint - 1.0 / P` (positive means H loses more than `1/P`).
    pub ev_loss_vs_blueprint: f64,
    pub ev_loss_se: f64,
    pub ev_loss_ci95: f64,
    pub mean_loss_vs_blueprint: f64,
    pub per_seat_loss_vs_blueprint: Vec<f64>,
    pub all_human_seat_losses: Vec<f64>,
    pub all_human_seat_loss_se: Vec<f64>,
    /// Optional LBR certification of one adversary at an all-H table.
    pub exploitability_lbr: Option<LbrReport>,
    pub max_seat_exploitability: Option<f64>,
    pub nash_conv_lbr: Option<f64>,
}

/// Complete per-`P` human strategy report serialized to `human_P{P}.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanReport {
    pub p: u8,
    pub call_model: CallModel,
    /// Per-P optimized results for `[H1, H2, H3]`.
    pub levels: Vec<HumanLevelResult>,
    /// Optional universal `theta` results evaluated for this `P`.
    pub universal_levels: Vec<HumanLevelResult>,
    /// `ev_loss(H2) - ev_loss(H3)` (positive means H3 has lower EV loss than H2).
    pub pure_vs_mixed_ev_gap: f64,
    /// `max_seat_exploitability(H2) - max_seat_exploitability(H3)` when LBR is enabled.
    pub pure_vs_mixed_exploitability_gap: Option<f64>,
    /// `nash_conv_lbr(H2) - nash_conv_lbr(H3)` when LBR is enabled.
    pub pure_vs_mixed_nash_conv_gap: Option<f64>,
}

/// Canonical quantized key for deduplicating `HumanParams` candidates in a `HashMap`.
#[derive(Copy, Clone, Eq, PartialEq, Hash)]
struct ParamKey {
    level: HumanLevel,
    b_wild: i64,
    b_pure: i64,
    kappa: i64,
    t_c_wild: i64,
    t_c_pure: i64,
    t_o: i64,
    t_j: i64,
    t_r: i64,
    k_ones: u8,
    t_ones: i64,
    t_x: i64,
    pi: i64,
    beta: i64,
}

#[inline]
fn q(x: f64) -> i64 {
    (x * 1000.0).round() as i64
}

fn param_key(p: &HumanParams) -> ParamKey {
    ParamKey {
        level: p.level,
        b_wild: q(p.b_wild),
        b_pure: q(p.b_pure),
        kappa: q(p.kappa),
        t_c_wild: q(p.t_c_wild),
        t_c_pure: q(p.t_c_pure),
        t_o: q(p.t_o),
        t_j: q(p.t_j),
        t_r: q(p.t_r),
        k_ones: p.k_ones,
        t_ones: q(p.t_ones),
        t_x: q(p.t_x),
        pi: q(p.pi),
        beta: q(p.beta),
    }
}

fn universal_key(u: &UniversalHumanParams) -> ParamKey {
    ParamKey {
        level: u.level,
        b_wild: q(u.delta_b_wild),
        b_pure: q(u.delta_b_pure),
        kappa: q(u.kappa),
        t_c_wild: q(u.t_c_wild),
        t_c_pure: q(u.t_c_pure),
        t_o: q(u.t_o),
        t_j: q(u.t_j),
        t_r: q(u.t_r),
        k_ones: u.k_ones,
        t_ones: q(u.t_ones),
        t_x: q(u.t_x),
        pi: q(u.pi),
        beta: q(u.beta),
    }
}

/// Evaluates a single `HumanParams` candidate against `blueprint` with CRN.
#[inline]
fn eval_candidate_crn(
    rules: &Rules,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    params: &HumanParams,
    rounds: u64,
    num_threads: usize,
    seed: u64,
) -> AllSeatsCrnResult {
    let policy = HumanPolicy::for_rules(rules, params.clone());
    evaluate_candidate_vs_field_crn_fast(
        rules,
        blueprint,
        blueprint_mode,
        &policy,
        ActionMode::FullLegal,
        rounds,
        num_threads,
        seed,
    )
}

/// Builds coordinate candidate neighbors for a single coordinate index `coord_idx`.
fn coordinate_variants(
    base: &HumanParams,
    rules: &Rules,
    coord_idx: usize,
) -> Option<Vec<HumanParams>> {
    let p = rules.p;
    let def_bw = default_b_wild(p);
    let def_bp = default_b_pure(p);

    match base.level {
        HumanLevel::H1 => match coord_idx {
            0 => Some(
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.t_c_wild = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            1 => Some(
                [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.t_c_pure = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            2 => Some(
                [
                    -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0,
                    1.5,
                ]
                .into_iter()
                .map(|v| {
                    let mut c = base.clone();
                    c.t_o = v;
                    c.canonicalize();
                    c
                })
                .collect(),
            ),
            3 => Some(
                [-1.0, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.b_wild = round_half(def_bw + d);
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            4 => Some(
                [-1.0, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.b_pure = round_half(def_bp + d);
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            _ => None,
        },
        HumanLevel::H2 => match coord_idx {
            0 => Some(
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.t_c_wild = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            1 => Some(
                [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.t_c_pure = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            2 => Some(
                [0.0, 0.5, 1.0, 1.5]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.kappa = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            3 => Some(
                [
                    -5.0, -4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0,
                    1.5,
                ]
                .into_iter()
                .map(|v| {
                    let mut c = base.clone();
                    c.t_o = v;
                    c.canonicalize();
                    c
                })
                .collect(),
            ),
            4 => Some(
                [-10.0, -5.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.t_j = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            5 => Some(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.t_r = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            6 => Some(
                [1u8, 2, 3, 4, 5, 6]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.k_ones = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            7 => {
                if base.k_ones >= 6 {
                    Some(Vec::new())
                } else {
                    Some(
                        [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
                            .into_iter()
                            .map(|v| {
                                let mut c = base.clone();
                                c.t_ones = v;
                                c.canonicalize();
                                c
                            })
                            .collect(),
                    )
                }
            }
            8 => {
                if rules.call_model == CallModel::NextOnly {
                    Some(Vec::new())
                } else {
                    let min_tx = base.t_c_wild.max(base.t_c_pure) + 0.5;
                    Some(
                        [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 10.0]
                            .into_iter()
                            .filter(|&v| v >= min_tx - 1e-9)
                            .map(|v| {
                                let mut c = base.clone();
                                c.t_x = v;
                                c.canonicalize();
                                c
                            })
                            .collect(),
                    )
                }
            }
            9 => Some(
                [-1.0, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.b_wild = round_half(def_bw + d);
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            10 => Some(
                [-1.0, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.b_pure = round_half(def_bp + d);
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            _ => None,
        },
        HumanLevel::H3 => match coord_idx {
            0 => Some(
                [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.pi = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            1 => Some(
                [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
                    .into_iter()
                    .map(|v| {
                        let mut c = base.clone();
                        c.beta = v;
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            // Local half-integer refinements so thresholds can align with the `pi` boundary.
            2 => Some(
                [-0.5, 0.0, 0.5]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.t_c_wild = round_half((base.t_c_wild + d).clamp(-0.5, 4.0));
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            3 => Some(
                [-0.5, 0.0, 0.5]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.t_c_pure = round_half((base.t_c_pure + d).clamp(-1.0, 3.5));
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            4 => Some(
                [-0.5, 0.0, 0.5]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.t_o = round_half((base.t_o + d).clamp(-5.0, 2.0));
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            5 => Some(
                [-0.5, 0.0, 0.5]
                    .into_iter()
                    .map(|d| {
                        let mut c = base.clone();
                        c.kappa = round_half((base.kappa + d).clamp(0.0, 1.5));
                        c.canonicalize();
                        c
                    })
                    .collect(),
            ),
            6 => {
                if rules.call_model == CallModel::NextOnly {
                    Some(Vec::new())
                } else {
                    let min_tx = base.t_c_wild.max(base.t_c_pure) + 0.5;
                    Some(
                        [-0.5, 0.0, 0.5]
                            .into_iter()
                            .map(|d| {
                                let mut c = base.clone();
                                c.t_x = round_half((base.t_x + d).clamp(min_tx, 10.0));
                                c.canonicalize();
                                c
                            })
                            .collect(),
                    )
                }
            }
            _ => None,
        },
    }
}

/// Evaluates a concrete `HumanParams` candidate thoroughly (CRN vs blueprint, all-H self-play,
/// and optional LBR certification) to build a `HumanLevelResult`.
pub fn evaluate_human_level(
    rules: &Rules,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    mut params: HumanParams,
    opt_cfg: &OptimizeConfig,
) -> HumanLevelResult {
    rules.validate();
    params.canonicalize();
    let threads = clamp_solver_threads(opt_cfg.num_threads);
    let level_tag = match params.level {
        HumanLevel::H1 => 1u32,
        HumanLevel::H2 => 2u32,
        HumanLevel::H3 => 3u32,
    };
    let confirm_seed = derive_seed(opt_cfg.seed, rules.p, level_tag, 0x4556_0001);
    let selfplay_seed = derive_seed(opt_cfg.seed, rules.p, level_tag, 0x4556_0002);

    let crn = eval_candidate_crn(
        rules,
        blueprint,
        blueprint_mode,
        &params,
        opt_cfg.confirm_rounds,
        threads,
        confirm_seed,
    );

    let lbr = opt_cfg.lbr_cfg.as_ref().map(|lbr_cfg| {
        let mut cfg = lbr_cfg.clone();
        cfg.opponent_action_mode = ActionMode::FullLegal;
        cfg.num_threads = clamp_solver_threads(cfg.num_threads);
        cfg.master_seed = derive_seed(lbr_cfg.master_seed, rules.p, level_tag, 0x4C42_0001);
        let policy = HumanPolicy::for_rules(rules, params.clone());
        certify_policy_lbr(rules, &policy, &cfg)
    });

    finalize_level_result(rules, params, crn, lbr, opt_cfg.all_human_rounds, threads, selfplay_seed)
}

fn finalize_level_result(
    rules: &Rules,
    params: HumanParams,
    crn: AllSeatsCrnResult,
    lbr: Option<LbrReport>,
    all_human_rounds: u64,
    num_threads: usize,
    selfplay_seed: u64,
) -> HumanLevelResult {
    let policy = HumanPolicy::for_rules(rules, params.clone());
    let policies: Vec<&dyn Policy> = vec![&policy; rules.p as usize];
    let modes = vec![ActionMode::FullLegal; rules.p as usize];
    let sp = simulate_selfplay(
        rules,
        &policies,
        &modes,
        all_human_rounds,
        num_threads,
        selfplay_seed,
    );

    let max_seat_exploitability = lbr.as_ref().map(|r| r.max_seat_gain);
    let nash_conv_lbr = lbr.as_ref().map(|r| r.nash_conv);

    HumanLevelResult {
        level: params.level,
        params,
        ev_loss_vs_blueprint: crn.ev_loss_vs_uniform,
        ev_loss_se: crn.se,
        ev_loss_ci95: crn.gain_ci95,
        mean_loss_vs_blueprint: crn.mean_candidate_loss,
        per_seat_loss_vs_blueprint: crn.candidate_seat_losses,
        all_human_seat_losses: sp.seat_losses,
        all_human_seat_loss_se: sp.seat_loss_se,
        exploitability_lbr: lbr,
        max_seat_exploitability,
        nash_conv_lbr,
    }
}

/// Runs coordinate search + successive halving + optional top-K LBR selection for one level.
fn optimize_single_level(
    rules: &Rules,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    level: HumanLevel,
    initial_seeds: Vec<HumanParams>,
    opt_cfg: &OptimizeConfig,
) -> HumanLevelResult {
    let threads = clamp_solver_threads(opt_cfg.num_threads);
    let level_tag = match level {
        HumanLevel::H1 => 1u32,
        HumanLevel::H2 => 2u32,
        HumanLevel::H3 => 3u32,
    };
    let screen_seed = derive_seed(opt_cfg.seed, rules.p, level_tag, 0x5343_0001);
    let mid_seed = derive_seed(opt_cfg.seed, rules.p, level_tag, 0x5343_0002);
    let confirm_seed = derive_seed(opt_cfg.seed, rules.p, level_tag, 0x5343_0003);
    let selfplay_seed = derive_seed(opt_cfg.seed, rules.p, level_tag, 0x5343_0004);

    let screen_rounds = opt_cfg.screen_rounds.max(1);
    let confirm_rounds = opt_cfg.confirm_rounds.max(screen_rounds);
    let top_k = opt_cfg.top_k_for_lbr.max(1);

    let mut cache: HashMap<ParamKey, (HumanParams, f64)> = HashMap::new();

    let mut screen_eval = |cand: &HumanParams| -> f64 {
        let mut c = cand.clone();
        c.canonicalize();
        let k = param_key(&c);
        if let Some(&(_, ev)) = cache.get(&k) {
            return ev;
        }
        let res = eval_candidate_crn(
            rules,
            blueprint,
            blueprint_mode,
            &c,
            screen_rounds,
            threads,
            screen_seed,
        );
        let ev = res.ev_loss_vs_uniform;
        cache.insert(k, (c, ev));
        ev
    };

    // Evaluate all initial seeds and start coordinate search from the best one.
    let mut best_params = initial_seeds
        .first()
        .cloned()
        .unwrap_or_else(|| HumanParams::default_for_p(rules.p, level));
    best_params.canonicalize();
    let mut best_ev = screen_eval(&best_params);

    for seed_p in initial_seeds.into_iter().skip(1) {
        let mut c = seed_p;
        c.canonicalize();
        let ev = screen_eval(&c);
        if ev < best_ev {
            best_ev = ev;
            best_params = c;
        }
    }

    // Coordinate search passes with fixed-CRN screening.
    for _pass in 0..opt_cfg.max_coord_passes {
        let mut improved = false;
        let mut coord_idx = 0usize;
        while let Some(variants) = coordinate_variants(&best_params, rules, coord_idx) {
            coord_idx += 1;
            let mut local_best = best_params.clone();
            let mut local_ev = best_ev;
            for cand in variants {
                let ev = screen_eval(&cand);
                if ev < local_ev - 1e-12 {
                    local_ev = ev;
                    local_best = cand;
                }
            }
            if local_ev < best_ev - 1e-12 {
                best_ev = local_ev;
                best_params = local_best;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    // Collect distinct screened candidates sorted by screening EV loss.
    let mut screened: Vec<(HumanParams, f64)> = cache.into_values().collect();
    screened.sort_by(|a, b| a.1.total_cmp(&b.1));

    // Successive halving: intermediate round if `confirm_rounds > 2 * screen_rounds`.
    let stage1_keep = (top_k.saturating_mul(4)).min(screened.len()).max(1);
    screened.truncate(stage1_keep);

    let survivors: Vec<HumanParams> =
        if confirm_rounds > screen_rounds.saturating_mul(2) && screened.len() > top_k {
            let mid_rounds = (screen_rounds.saturating_mul(2)).min(confirm_rounds);
            let mut mid_scored: Vec<(HumanParams, f64)> = screened
                .into_iter()
                .map(|(p, _)| {
                    let res = eval_candidate_crn(
                        rules,
                        blueprint,
                        blueprint_mode,
                        &p,
                        mid_rounds,
                        threads,
                        mid_seed,
                    );
                    (p, res.ev_loss_vs_uniform)
                })
                .collect();
            mid_scored.sort_by(|a, b| a.1.total_cmp(&b.1));
            let stage2_keep = (top_k.saturating_mul(2)).min(mid_scored.len()).max(1);
            mid_scored.truncate(stage2_keep);
            mid_scored.into_iter().map(|(p, _)| p).collect()
        } else {
            screened.into_iter().map(|(p, _)| p).collect()
        };

    // Final confirmation stage at `confirm_rounds` with shared CRN (proper 2x->1x halving into LBR).
    let confirm_count = (top_k.saturating_mul(2)).min(survivors.len()).max(1);
    let mut confirmed: Vec<(HumanParams, AllSeatsCrnResult)> = survivors
        .into_iter()
        .take(confirm_count)
        .map(|p| {
            let res = eval_candidate_crn(
                rules,
                blueprint,
                blueprint_mode,
                &p,
                confirm_rounds,
                threads,
                confirm_seed,
            );
            (p, res)
        })
        .collect();
    confirmed.sort_by(|a, b| a.1.ev_loss_vs_uniform.total_cmp(&b.1.ev_loss_vs_uniform));

    // If LBR is configured, certify up to `top_k` best candidates on all-H tables and pick
    // the lowest-exploitability one (min `max_seat_gain`, tie-breaking by `nash_conv`, then EV loss).
    let (winner_params, winner_crn, winner_lbr) = if let Some(ref lbr_cfg) = opt_cfg.lbr_cfg {
        let shared_lbr_seed = derive_seed(lbr_cfg.master_seed, rules.p, level_tag, 0x4C42_0002);
        let mut best_choice: Option<(HumanParams, AllSeatsCrnResult, LbrReport)> = None;
        for (cand_p, cand_crn) in confirmed.into_iter().take(top_k) {
            let mut cfg = lbr_cfg.clone();
            cfg.opponent_action_mode = ActionMode::FullLegal;
            cfg.num_threads = clamp_solver_threads(cfg.num_threads);
            cfg.master_seed = shared_lbr_seed;
            let policy = HumanPolicy::for_rules(rules, cand_p.clone());
            let report = certify_policy_lbr(rules, &policy, &cfg);

            let is_better = match &best_choice {
                None => true,
                Some((_, cur_crn, cur_rep)) => {
                    report.max_seat_gain < cur_rep.max_seat_gain - 1e-12
                        || ((report.max_seat_gain - cur_rep.max_seat_gain).abs() <= 1e-12
                            && report.nash_conv < cur_rep.nash_conv - 1e-12)
                        || ((report.max_seat_gain - cur_rep.max_seat_gain).abs() <= 1e-12
                            && (report.nash_conv - cur_rep.nash_conv).abs() <= 1e-12
                            && cand_crn.ev_loss_vs_uniform < cur_crn.ev_loss_vs_uniform)
                }
            };
            if is_better {
                best_choice = Some((cand_p, cand_crn, report));
            }
        }
        let (p, crn, rep) = best_choice.expect("at least one candidate confirmed");
        (p, crn, Some(rep))
    } else {
        let (p, crn) = confirmed.into_iter().next().expect("at least one candidate confirmed");
        (p, crn, None)
    };

    finalize_level_result(
        rules,
        winner_params,
        winner_crn,
        winner_lbr,
        opt_cfg.all_human_rounds,
        threads,
        selfplay_seed,
    )
}

/// Embeds an H1 parameter vector into H2 with all H2-only rules disabled (`H1 ⊂ H2`).
fn promote_h1_to_h2(h1: &HumanParams) -> HumanParams {
    let mut h2_from_h1 = h1.clone();
    h2_from_h1.level = HumanLevel::H2;
    h2_from_h1.kappa = 0.0;
    h2_from_h1.t_j = -10.0;
    h2_from_h1.t_r = 10.0;
    h2_from_h1.k_ones = 6;
    h2_from_h1.t_ones = 0.0;
    h2_from_h1.t_x = 10.0;
    h2_from_h1.canonicalize();
    h2_from_h1
}

/// Optimizes `H1`, `H2`, and `H3` for a single `(rules, blueprint)` and returns a `HumanReport`.
pub fn optimize_human_for_p(
    rules: &Rules,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    seed_cfg: &SeedConfig,
    opt_cfg: &OptimizeConfig,
) -> HumanReport {
    rules.validate();

    // Level H1: seeded from blueprint + default anchor.
    let seed_h1 = seed_from_blueprint(rules, blueprint, blueprint_mode, HumanLevel::H1, seed_cfg);
    let def_h1 = HumanParams::default_for_p(rules.p, HumanLevel::H1);
    let res_h1 = optimize_single_level(
        rules,
        blueprint,
        blueprint_mode,
        HumanLevel::H1,
        vec![seed_h1, def_h1],
        opt_cfg,
    );

    // Level H2: warm-started from H1 winner + direct H2 blueprint seed.
    let seed_h2 = seed_from_blueprint(rules, blueprint, blueprint_mode, HumanLevel::H2, seed_cfg);
    let h2_from_h1 = promote_h1_to_h2(&res_h1.params);

    let mut h2_from_h1_active = h2_from_h1.clone();
    h2_from_h1_active.kappa = seed_h2.kappa;
    h2_from_h1_active.t_j = seed_h2.t_j;
    h2_from_h1_active.t_r = seed_h2.t_r;
    h2_from_h1_active.k_ones = seed_h2.k_ones;
    h2_from_h1_active.t_ones = seed_h2.t_ones;
    h2_from_h1_active.t_x = seed_h2.t_x;
    h2_from_h1_active.canonicalize();

    let res_h2 = optimize_single_level(
        rules,
        blueprint,
        blueprint_mode,
        HumanLevel::H2,
        vec![h2_from_h1, h2_from_h1_active, seed_h2],
        opt_cfg,
    );

    // Level H3: warm-started from H2 winner (both exact H2 pure point and mixed perturbations so
    // H3 always includes H2 in its search pool while actively exploring boundary & bluff mixing).
    let mut h3_pure = res_h2.params.clone();
    h3_pure.level = HumanLevel::H3;
    h3_pure.pi = 1.0;
    h3_pure.beta = 0.0;
    h3_pure.canonicalize();

    let mut h3_mix_a = h3_pure.clone();
    h3_mix_a.pi = 0.5;
    h3_mix_a.beta = 0.10;
    h3_mix_a.canonicalize();

    let mut h3_mix_b = h3_pure.clone();
    h3_mix_b.pi = 0.5;
    h3_mix_b.beta = 0.20;
    h3_mix_b.canonicalize();

    let mut h3_mix_shift = h3_mix_a.clone();
    h3_mix_shift.t_c_wild = round_half((h3_mix_shift.t_c_wild + 0.5).clamp(0.0, 4.0));
    h3_mix_shift.canonicalize();

    let res_h3 = optimize_single_level(
        rules,
        blueprint,
        blueprint_mode,
        HumanLevel::H3,
        vec![h3_pure, h3_mix_a, h3_mix_b, h3_mix_shift],
        opt_cfg,
    );

    let pure_vs_mixed_ev_gap = res_h2.ev_loss_vs_blueprint - res_h3.ev_loss_vs_blueprint;
    let pure_vs_mixed_exploitability_gap = match (
        res_h2.max_seat_exploitability,
        res_h3.max_seat_exploitability,
    ) {
        (Some(e2), Some(e3)) => Some(e2 - e3),
        _ => None,
    };
    let pure_vs_mixed_nash_conv_gap = match (res_h2.nash_conv_lbr, res_h3.nash_conv_lbr) {
        (Some(n2), Some(n3)) => Some(n2 - n3),
        _ => None,
    };

    HumanReport {
        p: rules.p,
        call_model: rules.call_model,
        levels: vec![res_h1, res_h2, res_h3],
        universal_levels: Vec::new(),
        pure_vs_mixed_ev_gap,
        pure_vs_mixed_exploitability_gap,
        pure_vs_mixed_nash_conv_gap,
    }
}

/// Evaluates a `UniversalHumanParams` candidate across all `(rules_i, blueprint_i)` pairs and
/// returns the average EV loss across `P in p_list`.
fn eval_universal_crn(
    rules_list: &[Rules],
    blueprints: &[&dyn Policy],
    blueprint_mode: ActionMode,
    u: &UniversalHumanParams,
    rounds_per_p: u64,
    num_threads: usize,
    seed: u64,
) -> f64 {
    let mut sum_ev = 0.0;
    for (rules, &bp) in rules_list.iter().zip(blueprints.iter()) {
        let params = u.to_params_for_p(rules.p);
        let p_seed = derive_seed(seed, rules.p, 0, 0x554E_0001);
        let res = eval_candidate_crn(
            rules,
            bp,
            blueprint_mode,
            &params,
            rounds_per_p,
            num_threads,
            p_seed,
        );
        sum_ev += res.ev_loss_vs_uniform;
    }
    sum_ev / (rules_list.len() as f64)
}

fn universal_coordinate_variants(
    base: &UniversalHumanParams,
    call_model: CallModel,
    coord_idx: usize,
) -> Option<Vec<UniversalHumanParams>> {
    // Reuse `coordinate_variants` on P=4 representation and convert back to universal offsets.
    let ref_rules = Rules::standard(4, call_model);
    let p4_base = base.to_params_for_p(4);
    let p4_variants = coordinate_variants(&p4_base, &ref_rules, coord_idx)?;
    Some(
        p4_variants
            .into_iter()
            .map(|p| UniversalHumanParams::from_params_for_p(4, &p))
            .collect(),
    )
}

/// Optimizes one shared `UniversalHumanParams` per level (`[H1, H2, H3]`) minimizing average EV
/// loss across all player counts in `p_list` under `call_model`.
pub fn optimize_universal_human(
    p_list: &[u8],
    call_model: CallModel,
    blueprints: &[&dyn Policy],
    blueprint_mode: ActionMode,
    opt_cfg: &OptimizeConfig,
) -> Vec<UniversalHumanParams> {
    assert!(!p_list.is_empty(), "p_list must not be empty");
    assert_eq!(
        p_list.len(),
        blueprints.len(),
        "p_list len ({}) must match blueprints len ({})",
        p_list.len(),
        blueprints.len()
    );

    let rules_list: Vec<Rules> = p_list
        .iter()
        .map(|&p| Rules::standard(p, call_model))
        .collect();
    let threads = clamp_solver_threads(opt_cfg.num_threads);
    let n_p = rules_list.len() as u64;
    let screen_per_p = (opt_cfg.screen_rounds / n_p).max(1);
    let confirm_per_p = (opt_cfg.confirm_rounds / n_p).max(screen_per_p);

    let mut results: Vec<UniversalHumanParams> = Vec::with_capacity(3);
    let mut prev_best: Option<UniversalHumanParams> = None;

    for (idx, level) in HumanLevel::ALL.into_iter().enumerate() {
        let level_tag = (idx + 1) as u32;
        let screen_seed = derive_seed(opt_cfg.seed, 0, level_tag, 0x554E_0011);
        let confirm_seed = derive_seed(opt_cfg.seed, 0, level_tag, 0x554E_0012);

        let mut seeds = vec![UniversalHumanParams::default_for_level(level)];
        if let Some(ref prev) = prev_best {
            let mut promoted = prev.clone();
            promoted.level = level;
            if level == HumanLevel::H2 {
                promoted.kappa = 0.0;
                promoted.t_j = -10.0;
                promoted.t_r = 10.0;
                promoted.k_ones = 6;
                promoted.t_ones = 0.0;
                promoted.t_x = 10.0;
            } else if level == HumanLevel::H3 {
                promoted.pi = 1.0;
                promoted.beta = 0.0;
            }
            promoted.canonicalize();
            seeds.push(promoted.clone());

            if level == HumanLevel::H3 {
                let mut mixed = promoted;
                mixed.pi = 0.5;
                mixed.beta = 0.10;
                mixed.canonicalize();
                seeds.push(mixed);
            }
        }

        let mut cache: HashMap<ParamKey, (UniversalHumanParams, f64)> = HashMap::new();
        let mut screen_eval = |cand: &UniversalHumanParams| -> f64 {
            let mut c = cand.clone();
            c.canonicalize();
            let k = universal_key(&c);
            if let Some(&(_, ev)) = cache.get(&k) {
                return ev;
            }
            let ev = eval_universal_crn(
                &rules_list,
                blueprints,
                blueprint_mode,
                &c,
                screen_per_p,
                threads,
                screen_seed,
            );
            cache.insert(k, (c, ev));
            ev
        };

        let mut best_u = seeds[0].clone();
        best_u.canonicalize();
        let mut best_ev = screen_eval(&best_u);
        for s in seeds.into_iter().skip(1) {
            let ev = screen_eval(&s);
            if ev < best_ev {
                best_ev = ev;
                best_u = s;
            }
        }

        for _pass in 0..opt_cfg.max_coord_passes {
            let mut improved = false;
            let mut coord_idx = 0usize;
            while let Some(variants) = universal_coordinate_variants(&best_u, call_model, coord_idx)
            {
                coord_idx += 1;
                let mut local_best = best_u.clone();
                let mut local_ev = best_ev;
                for cand in variants {
                    let ev = screen_eval(&cand);
                    if ev < local_ev - 1e-12 {
                        local_ev = ev;
                        local_best = cand;
                    }
                }
                if local_ev < best_ev - 1e-12 {
                    best_ev = local_ev;
                    best_u = local_best;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }

        // Confirm top candidates at `confirm_per_p` with shared CRN.
        let mut screened: Vec<(UniversalHumanParams, f64)> = cache.into_values().collect();
        screened.sort_by(|a, b| a.1.total_cmp(&b.1));
        let confirm_n = opt_cfg.top_k_for_lbr.clamp(1, 6).min(screened.len());

        let mut best_confirmed = screened[0].0.clone();
        let mut best_confirmed_ev = f64::INFINITY;
        for (cand, _) in screened.into_iter().take(confirm_n) {
            let ev = eval_universal_crn(
                &rules_list,
                blueprints,
                blueprint_mode,
                &cand,
                confirm_per_p,
                threads,
                confirm_seed,
            );
            if ev < best_confirmed_ev {
                best_confirmed_ev = ev;
                best_confirmed = cand;
            }
        }

        prev_best = Some(best_confirmed.clone());
        results.push(best_confirmed);
    }

    results
}

/// Writes `HumanReport` as pretty-printed JSON to `path` (creating parent directories if needed).
pub fn write_human_json(path: &Path, report: &HumanReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, report)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ld_abs::FallbackPolicy;
    use ld_game::KeyMode;

    #[test]
    fn end_to_end_optimize_and_universal_smoke_p4() {
        let rules_p4 = Rules::standard(4, CallModel::OpenCw);
        let rules_p5 = Rules::standard(5, CallModel::OpenCw);
        let bp_p4 = FallbackPolicy::for_rules(&rules_p4);
        let bp_p5 = FallbackPolicy::for_rules(&rules_p5);

        let seed_cfg = SeedConfig {
            sample_rounds: 4_000,
            num_threads: 4,
            seed: 101,
        };

        let fast_lbr = LbrConfig {
            key_mode: KeyMode::A2Hash,
            deviator_action_mode: ActionMode::Abstract,
            opponent_action_mode: ActionMode::FullLegal,
            train_iterations: 4_000,
            time_limit_secs: None,
            num_epochs: 10,
            eval_rounds: 2_000,
            num_threads: 4,
            master_seed: 202,
            hash_buckets: 1 << 16,
            max_rows: 32_768,
            capacity_floats: 1_500_000,
        };

        let opt_cfg = OptimizeConfig {
            screen_rounds: 2_000,
            confirm_rounds: 6_000,
            max_coord_passes: 2,
            top_k_for_lbr: 2,
            all_human_rounds: 4_000,
            lbr_cfg: Some(fast_lbr.clone()),
            num_threads: 4,
            seed: 303,
        };

        let mut report = optimize_human_for_p(
            &rules_p4,
            &bp_p4,
            ActionMode::FullLegal,
            &seed_cfg,
            &opt_cfg,
        );

        assert_eq!(report.p, 4);
        assert_eq!(report.call_model, CallModel::OpenCw);
        assert_eq!(report.levels.len(), 3);
        assert_eq!(report.levels[0].level, HumanLevel::H1);
        assert_eq!(report.levels[1].level, HumanLevel::H2);
        assert_eq!(report.levels[2].level, HumanLevel::H3);

        for res in &report.levels {
            assert!(res.ev_loss_vs_blueprint.is_finite());
            assert!(res.ev_loss_se.is_finite() && res.ev_loss_se >= 0.0);
            assert!(res.ev_loss_ci95.is_finite() && res.ev_loss_ci95 >= 0.0);
            assert_eq!(res.per_seat_loss_vs_blueprint.len(), 4);
            assert_eq!(res.all_human_seat_losses.len(), 4);
            assert_eq!(res.all_human_seat_loss_se.len(), 4);
            let sum_all_h: f64 = res.all_human_seat_losses.iter().sum();
            assert!(
                (sum_all_h - 1.0).abs() < 1e-9,
                "all-H seat losses must sum to 1.0, got {sum_all_h}"
            );
            assert!(res.exploitability_lbr.is_some());
            assert!(res.max_seat_exploitability.unwrap().is_finite());
            assert!(res.nash_conv_lbr.unwrap().is_finite());
        }

        assert!(report.pure_vs_mixed_ev_gap.is_finite());
        assert!(report.pure_vs_mixed_exploitability_gap.unwrap().is_finite());
        assert!(report.pure_vs_mixed_nash_conv_gap.unwrap().is_finite());

        // Universal optimization across P=4 and P=5.
        let uni_cfg = OptimizeConfig {
            screen_rounds: 2_000,
            confirm_rounds: 4_000,
            max_coord_passes: 1,
            top_k_for_lbr: 2,
            all_human_rounds: 2_000,
            lbr_cfg: None,
            num_threads: 4,
            seed: 404,
        };
        let blueprints: [&dyn Policy; 2] = [&bp_p4, &bp_p5];
        let uni = optimize_universal_human(
            &[4, 5],
            CallModel::OpenCw,
            &blueprints,
            ActionMode::FullLegal,
            &uni_cfg,
        );
        assert_eq!(uni.len(), 3);
        assert_eq!(uni[0].level, HumanLevel::H1);
        assert_eq!(uni[1].level, HumanLevel::H2);
        assert_eq!(uni[2].level, HumanLevel::H3);

        // Evaluate universal params on P=4 and attach to report.
        report.universal_levels = uni
            .iter()
            .map(|u| {
                evaluate_human_level(
                    &rules_p4,
                    &bp_p4,
                    ActionMode::FullLegal,
                    u.to_params_for_p(4),
                    &uni_cfg,
                )
            })
            .collect();
        assert_eq!(report.universal_levels.len(), 3);

        // Write `human_P4.json` and verify round-trip serialization.
        let tmp_dir = std::env::temp_dir().join(format!(
            "ld_human_test_{}_{}",
            std::process::id(),
            rules_p4.p
        ));
        let json_path = tmp_dir.join("human_P4.json");
        write_human_json(&json_path, &report).expect("write_human_json failed");
        let raw = fs::read_to_string(&json_path).expect("read human_P4.json failed");
        let parsed: HumanReport =
            serde_json::from_str(&raw).expect("human_P4.json deserialization failed");

        assert_eq!(parsed.p, report.p);
        assert_eq!(parsed.call_model, report.call_model);
        assert_eq!(parsed.levels.len(), report.levels.len());
        assert_eq!(parsed.universal_levels.len(), report.universal_levels.len());
        assert!((parsed.pure_vs_mixed_ev_gap - report.pure_vs_mixed_ev_gap).abs() < 1e-12);
        assert!(
            (parsed.pure_vs_mixed_exploitability_gap.unwrap()
                - report.pure_vs_mixed_exploitability_gap.unwrap())
            .abs()
                < 1e-12
        );
        assert!(
            (parsed.pure_vs_mixed_nash_conv_gap.unwrap()
                - report.pure_vs_mixed_nash_conv_gap.unwrap())
            .abs()
                < 1e-12
        );
        for (a, b) in parsed.levels.iter().zip(&report.levels) {
            assert_eq!(a.level, b.level);
            assert_eq!(a.params, b.params);
            assert!((a.ev_loss_vs_blueprint - b.ev_loss_vs_blueprint).abs() < 1e-12);
            assert!((a.ev_loss_se - b.ev_loss_se).abs() < 1e-12);
            assert!((a.mean_loss_vs_blueprint - b.mean_loss_vs_blueprint).abs() < 1e-12);
            assert!(
                (a.max_seat_exploitability.unwrap() - b.max_seat_exploitability.unwrap()).abs()
                    < 1e-12
            );
            assert!((a.nash_conv_lbr.unwrap() - b.nash_conv_lbr.unwrap()).abs() < 1e-12);
        }
        for (a, b) in parsed.universal_levels.iter().zip(&report.universal_levels) {
            assert_eq!(a.level, b.level);
            assert_eq!(a.params, b.params);
            assert!((a.ev_loss_vs_blueprint - b.ev_loss_vs_blueprint).abs() < 1e-12);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn h1_subset_of_h2_exact_behavioral_equivalence() {
        use ld_abs::legal_actions;
        use ld_core::{FaceRank, HandTable, PubState};

        let hands = HandTable::new(5, 6);
        let test_hands = [
            hands.counts_to_id(&[0, 0, 0, 0, 0, 5]),
            hands.counts_to_id(&[0, 0, 0, 0, 5, 0]),
            hands.counts_to_id(&[1, 1, 1, 1, 1, 0]),
            hands.counts_to_id(&[2, 1, 1, 0, 0, 1]),
            hands.counts_to_id(&[0, 2, 0, 1, 0, 2]),
        ];

        for p in 4u8..=8 {
            for call_model in [CallModel::OpenCw, CallModel::NextOnly] {
                let rules = Rules::standard(p, call_model);
                let mut h1 = HumanParams::default_for_p(p, HumanLevel::H1);
                h1.t_o = -4.5;
                h1.canonicalize();
                let h2 = promote_h1_to_h2(&h1);
                assert_eq!(h2.level, HumanLevel::H2);
                assert_eq!(h2.t_j, -10.0);

                let pol_h1 = HumanPolicy::new(h1.clone(), hands.clone());
                let pol_h2 = HumanPolicy::new(h2.clone(), hands.clone());

                let open_pub = PubState::new_round();
                // Early Wild state right at `open_min` (at P=8, d(9x6) reaches -7.5 for 5 sixes).
                let early_wild = open_pub.apply_bid(
                    &rules,
                    0,
                    rules.make_bid(rules.open_min, FaceRank(0)).unwrap(),
                );
                // Multi-claim Wild state to verify kappa == 0.0 doesn't alter H2 scores.
                let claimed_wild = early_wild
                    .apply_bid(
                        &rules,
                        1,
                        rules.make_bid(rules.open_min + 2, FaceRank(0)).unwrap(),
                    )
                    .apply_bid(
                        &rules,
                        2,
                        rules.make_bid(rules.open_min + 3, FaceRank(2)).unwrap(),
                    );
                // Pure state after wild-break on 1s.
                let pure_pub = early_wild
                    .apply_bid(
                        &rules,
                        1,
                        rules
                            .make_bid(rules.open_min + 1, rules.ones_rank())
                            .unwrap(),
                    )
                    .apply_bid(
                        &rules,
                        2,
                        rules.make_bid(rules.open_min + 2, FaceRank(3)).unwrap(),
                    );

                let states: [(PubState, u8); 4] = [
                    (open_pub, 0),
                    (early_wild, 1),
                    (claimed_wild, claimed_wild.next_seat(&rules)),
                    (pure_pub, pure_pub.next_seat(&rules)),
                ];

                for mode in [ActionMode::Abstract, ActionMode::FullLegal] {
                    for (pub_st, seat) in states {
                        let actions = legal_actions(&rules, &pub_st, seat, mode);
                        let mut p1 = vec![0.0; actions.len()];
                        let mut p2 = vec![0.0; actions.len()];
                        for &h in &test_hands {
                            pol_h1.action_probs(
                                &rules,
                                &pub_st,
                                seat,
                                h,
                                actions.as_slice(),
                                &mut p1,
                            );
                            pol_h2.action_probs(
                                &rules,
                                &pub_st,
                                seat,
                                h,
                                actions.as_slice(),
                                &mut p2,
                            );
                            assert_eq!(
                                p1, p2,
                                "H1 != h2_from_h1 at p={p}, model={call_model:?}, mode={mode:?}, seat={seat}, hand={h:?}"
                            );
                        }
                    }

                    // OOT check for OpenCw on realistic standing bids (d_st < 10.0).
                    if call_model == CallModel::OpenCw {
                        for pub_st in [early_wild, claimed_wild, pure_pub] {
                            let oot_seat = (pub_st.guesser + 2) % p;
                            let actions = legal_actions(&rules, &pub_st, oot_seat, mode);
                            let mut p1 = vec![0.0; actions.len()];
                            let mut p2 = vec![0.0; actions.len()];
                            for &h in &test_hands {
                                pol_h1.action_probs(
                                    &rules,
                                    &pub_st,
                                    oot_seat,
                                    h,
                                    actions.as_slice(),
                                    &mut p1,
                                );
                                pol_h2.action_probs(
                                    &rules,
                                    &pub_st,
                                    oot_seat,
                                    h,
                                    actions.as_slice(),
                                    &mut p2,
                                );
                                assert_eq!(
                                    p1, p2,
                                    "OOT H1 != h2_from_h1 at p={p}, mode={mode:?}, hand={h:?}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Full paired CRN game equivalence at P=4 and P=8 (where t_j = -3.0 previously broke H1 ⊂ H2).
        for p in [4u8, 8u8] {
            let rules = Rules::standard(p, CallModel::OpenCw);
            let bp = FallbackPolicy::for_rules(&rules);
            let mut h1 = HumanParams::default_for_p(p, HumanLevel::H1);
            h1.t_o = -4.5;
            h1.canonicalize();
            let h2 = promote_h1_to_h2(&h1);

            let r1 = eval_candidate_crn(&rules, &bp, ActionMode::FullLegal, &h1, 2_000, 4, 777);
            let r2 = eval_candidate_crn(&rules, &bp, ActionMode::FullLegal, &h2, 2_000, 4, 777);
            assert_eq!(r1.ev_loss_vs_uniform, r2.ev_loss_vs_uniform);
            assert_eq!(r1.candidate_seat_losses, r2.candidate_seat_losses);
        }
    }

    #[test]
    fn grids_cover_low_t_o_and_disabled_t_j_and_lbr_forces_full_legal() {
        let rules_p8 = Rules::standard(8, CallModel::OpenCw);

        let h1_base = HumanParams::default_for_p(8, HumanLevel::H1);
        let h1_to_vals: Vec<f64> = coordinate_variants(&h1_base, &rules_p8, 2)
            .unwrap()
            .into_iter()
            .map(|c| c.t_o)
            .collect();
        assert!(h1_to_vals.contains(&-5.0));
        assert!(h1_to_vals.contains(&-4.5));

        let h2_base = HumanParams::default_for_p(8, HumanLevel::H2);
        let h2_to_vals: Vec<f64> = coordinate_variants(&h2_base, &rules_p8, 3)
            .unwrap()
            .into_iter()
            .map(|c| c.t_o)
            .collect();
        assert!(h2_to_vals.contains(&-5.0));
        assert!(h2_to_vals.contains(&-4.5));

        let h2_tj_vals: Vec<f64> = coordinate_variants(&h2_base, &rules_p8, 4)
            .unwrap()
            .into_iter()
            .map(|c| c.t_j)
            .collect();
        assert!(h2_tj_vals.contains(&-10.0));
        assert!(h2_tj_vals.contains(&-5.0));
        assert!(h2_tj_vals.contains(&-4.0));

        let mut h3_base = HumanParams::default_for_p(8, HumanLevel::H3);
        h3_base.t_o = -4.5;
        let h3_to_vals: Vec<f64> = coordinate_variants(&h3_base, &rules_p8, 4)
            .unwrap()
            .into_iter()
            .map(|c| c.t_o)
            .collect();
        assert!(h3_to_vals.contains(&-5.0));
        assert!(h3_to_vals.contains(&-4.5));

        // Verify evaluate_human_level overrides lbr_cfg.opponent_action_mode to FullLegal.
        let rules_p4 = Rules::standard(4, CallModel::OpenCw);
        let bp_p4 = FallbackPolicy::for_rules(&rules_p4);
        let params = HumanParams::default_for_p(4, HumanLevel::H2);

        let mut lbr_abstract = LbrConfig {
            key_mode: KeyMode::A2Hash,
            deviator_action_mode: ActionMode::Abstract,
            opponent_action_mode: ActionMode::Abstract,
            train_iterations: 2_000,
            time_limit_secs: None,
            num_epochs: 10,
            eval_rounds: 1_000,
            num_threads: 1,
            master_seed: 909,
            hash_buckets: 1 << 16,
            max_rows: 32_768,
            capacity_floats: 1_500_000,
        };
        let opt_abs = OptimizeConfig {
            screen_rounds: 1_000,
            confirm_rounds: 1_000,
            max_coord_passes: 1,
            top_k_for_lbr: 1,
            all_human_rounds: 1_000,
            lbr_cfg: Some(lbr_abstract.clone()),
            num_threads: 1,
            seed: 555,
        };
        lbr_abstract.opponent_action_mode = ActionMode::FullLegal;
        let mut opt_full = opt_abs.clone();
        opt_full.lbr_cfg = Some(lbr_abstract);

        let res_abs = evaluate_human_level(
            &rules_p4,
            &bp_p4,
            ActionMode::FullLegal,
            params.clone(),
            &opt_abs,
        );
        let res_full =
            evaluate_human_level(&rules_p4, &bp_p4, ActionMode::FullLegal, params, &opt_full);

        let rep_abs = res_abs.exploitability_lbr.unwrap();
        let rep_full = res_full.exploitability_lbr.unwrap();
        assert_eq!(rep_abs.max_seat_gain, rep_full.max_seat_gain);
        assert_eq!(rep_abs.nash_conv, rep_full.nash_conv);
        for (sa, sf) in rep_abs.seats.iter().zip(&rep_full.seats) {
            assert_eq!(sa.baseline_loss, sf.baseline_loss);
            assert_eq!(sa.lbr_loss, sf.lbr_loss);
            assert_eq!(sa.gain, sf.gain);
        }
    }
}

