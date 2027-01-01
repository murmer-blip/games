//! Parallel Monte Carlo simulation, paired Common Random Numbers (CRN) verification
//! against exact DP values, and off-equilibrium cross-play benchmarks for Pig.

#![forbid(unsafe_code)]

use game_cfr::{build_capped_pool, clamp_solver_threads};
use game_eval::{OnlineStats, PairedCrnSummary, WinRateSummary};
use game_rng::{derive_seed, Xoshiro256PlusPlus};
use pig_core::{simulate_game, HoldAtPolicy, PigPolicy, PigRules};
use pig_solver::{compute_exact_best_response, evaluate_policy_pair, OptimalSolution};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Monte Carlo self-play / head-to-head telemetry report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimulationReport {
    pub games_per_seat: u64,
    pub total_games: u64,
    pub a_as_p0: WinRateSummary,
    pub a_as_p1: WinRateSummary,
    pub a_avg_win_rate: f64,
    pub mean_turns: f64,
    pub mean_rolls: f64,
    pub mean_pig_outs: f64,
    pub mean_snake_eyes: f64,
    pub pig_out_rate_per_turn: f64,
}

#[derive(Default)]
struct ChunkAccum {
    wins_p0: u64,
    wins_p1: u64,
    total_turns: u64,
    total_rolls: u64,
    total_pig_outs: u64,
    total_snake_eyes: u64,
}

/// Fixed chunk count for Monte Carlo and paired CRN runs so RNG stream partitioning
/// and parallel reductions are 100% deterministic regardless of `--threads`.
const MC_CHUNKS: u64 = 64;

/// Runs `games_per_seat` games with `policy_a` as P0 and `games_per_seat` games with
/// `policy_a` as P1 (total `2 * games_per_seat` games), parallelized on a capped Rayon pool.
pub fn simulate_head_to_head<PA: PigPolicy + ?Sized, PB: PigPolicy + ?Sized>(
    rules: PigRules,
    policy_a: &PA,
    policy_b: &PB,
    games_per_seat: u64,
    threads: usize,
    seed: u64,
) -> SimulationReport {
    let workers = clamp_solver_threads(threads);
    let pool = build_capped_pool(workers).expect("build capped pool");
    let num_chunks = MC_CHUNKS.min(games_per_seat.max(1));
    let base = games_per_seat / num_chunks;
    let rem = games_per_seat % num_chunks;

    let chunks: Vec<ChunkAccum> = pool.install(|| {
        (0..num_chunks)
            .into_par_iter()
            .map(|chunk_id| {
                let count = base + if chunk_id < rem { 1 } else { 0 };
                let mut acc = ChunkAccum::default();
                let mut rng =
                    Xoshiro256PlusPlus::from_seed(derive_seed(seed, 2, chunk_id as u32, 0));
                for _ in 0..count {
                    let o0 = simulate_game(&rules, policy_a, policy_b, &mut rng);
                    if o0.winner == 0 {
                        acc.wins_p0 += 1;
                    }
                    acc.total_turns += o0.total_turns as u64;
                    acc.total_rolls += o0.total_rolls as u64;
                    acc.total_pig_outs += o0.pig_outs as u64;
                    acc.total_snake_eyes += o0.snake_eyes as u64;

                    let o1 = simulate_game(&rules, policy_b, policy_a, &mut rng);
                    if o1.winner == 1 {
                        acc.wins_p1 += 1;
                    }
                    acc.total_turns += o1.total_turns as u64;
                    acc.total_rolls += o1.total_rolls as u64;
                    acc.total_pig_outs += o1.pig_outs as u64;
                    acc.total_snake_eyes += o1.snake_eyes as u64;
                }
                acc
            })
            .collect()
    });

    let mut wins_p0 = 0u64;
    let mut wins_p1 = 0u64;
    let mut total_turns = 0u64;
    let mut total_rolls = 0u64;
    let mut total_pig_outs = 0u64;
    let mut total_snake_eyes = 0u64;
    for c in chunks {
        wins_p0 += c.wins_p0;
        wins_p1 += c.wins_p1;
        total_turns += c.total_turns;
        total_rolls += c.total_rolls;
        total_pig_outs += c.total_pig_outs;
        total_snake_eyes += c.total_snake_eyes;
    }

    let total_games = games_per_seat * 2;
    let a_as_p0 = WinRateSummary::from_counts(wins_p0, games_per_seat);
    let a_as_p1 = WinRateSummary::from_counts(wins_p1, games_per_seat);
    let denom = (total_games.max(1)) as f64;
    let turns_f = (total_turns.max(1)) as f64;

    SimulationReport {
        games_per_seat,
        total_games,
        a_as_p0,
        a_as_p1,
        a_avg_win_rate: 0.5 * (a_as_p0.win_rate + a_as_p1.win_rate),
        mean_turns: (total_turns as f64) / denom,
        mean_rolls: (total_rolls as f64) / denom,
        mean_pig_outs: (total_pig_outs as f64) / denom,
        mean_snake_eyes: (total_snake_eyes as f64) / denom,
        pig_out_rate_per_turn: (total_pig_outs as f64) / turns_f,
    }
}

/// Paired Common Random Numbers (CRN) comparison between `candidate` and `baseline`
/// playing against `opponent`, averaging over both starting seats per paired seed.
pub fn compare_policies_crn<
    PC: PigPolicy + ?Sized,
    PB: PigPolicy + ?Sized,
    PO: PigPolicy + ?Sized,
>(
    rules: PigRules,
    candidate: &PC,
    baseline: &PB,
    opponent: &PO,
    paired_matches: u64,
    threads: usize,
    seed: u64,
) -> PairedCrnSummary {
    let workers = clamp_solver_threads(threads);
    let pool = build_capped_pool(workers).expect("build capped pool");
    let num_chunks = MC_CHUNKS.min(paired_matches.max(1));
    let base = paired_matches / num_chunks;
    let rem = paired_matches % num_chunks;

    let chunk_stats: Vec<OnlineStats> = pool.install(|| {
        (0..num_chunks)
            .into_par_iter()
            .map(|chunk_id| {
                let count = base + if chunk_id < rem { 1 } else { 0 };
                let mut stats = OnlineStats::new();
                for idx in 0..count {
                    let s0 = derive_seed(seed, 0, chunk_id as u32, idx as u32);
                    let s1 = derive_seed(seed, 1, chunk_id as u32, idx as u32);

                    let mut rng_c0 = Xoshiro256PlusPlus::from_seed(s0);
                    let mut rng_b0 = Xoshiro256PlusPlus::from_seed(s0);
                    let c0 = usize::from(simulate_game(&rules, candidate, opponent, &mut rng_c0).winner == 0);
                    let b0 = usize::from(simulate_game(&rules, baseline, opponent, &mut rng_b0).winner == 0);

                    let mut rng_c1 = Xoshiro256PlusPlus::from_seed(s1);
                    let mut rng_b1 = Xoshiro256PlusPlus::from_seed(s1);
                    let c1 = usize::from(simulate_game(&rules, opponent, candidate, &mut rng_c1).winner == 1);
                    let b1 = usize::from(simulate_game(&rules, opponent, baseline, &mut rng_b1).winner == 1);

                    let diff = 0.5 * ((c0 + c1) as f64 - (b0 + b1) as f64);
                    stats.push(diff);
                }
                stats
            })
            .collect()
    });

    let mut merged = OnlineStats::new();
    for st in &chunk_stats {
        merged.merge(st);
    }
    PairedCrnSummary::from_stats(&merged)
}

/// Exact + Monte Carlo benchmark row for a named baseline policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaselineBenchmark {
    pub name: String,
    pub exact_win_as_p0_vs_opt: f64,
    pub exact_win_as_p1_vs_opt: f64,
    pub exact_win_avg_vs_opt: f64,
    pub exact_loss_vs_opt: f64,
    pub exact_win_avg_vs_br: f64,
    pub exact_exploitability: f64,
    pub mc_win_avg_vs_opt: f64,
    pub mc_p0_ci95: [f64; 2],
    pub mc_p1_ci95: [f64; 2],
}

/// Evaluates classic off-equilibrium baselines (`HoldAt1`, `HoldAt15`, `HoldAt20`,
/// `HoldAt25`, `HoldAt30`, `RollToWin`) both exactly and via Monte Carlo simulation.
pub fn run_classic_baselines(
    rules: PigRules,
    optimal: &OptimalSolution,
    mc_games_per_seat: u64,
    threads: usize,
    seed: u64,
) -> Vec<BaselineBenchmark> {
    let baselines: Vec<(&str, HoldAtPolicy)> = vec![
        ("AlwaysHold1", HoldAtPolicy::new(1)),
        ("HoldAt15", HoldAtPolicy::new(15)),
        ("HoldAt20", HoldAtPolicy::new(20)),
        ("HoldAt25", HoldAtPolicy::new(25)),
        ("HoldAt30", HoldAtPolicy::new(30)),
        ("RollToWin", HoldAtPolicy::new(rules.target)),
    ];

    baselines
        .into_iter()
        .enumerate()
        .map(|(idx, (name, pol))| {
            let exact = evaluate_policy_pair(rules, &pol, optimal, 1e-12);
            let br = compute_exact_best_response(rules, &pol, 1e-12);
            let mc = simulate_head_to_head(
                rules,
                &pol,
                optimal,
                mc_games_per_seat,
                threads,
                seed.wrapping_add((idx as u64 + 1) * 10_007),
            );
            BaselineBenchmark {
                name: name.to_string(),
                exact_win_as_p0_vs_opt: exact.a_win_as_p0,
                exact_win_as_p1_vs_opt: exact.a_win_as_p1,
                exact_win_avg_vs_opt: exact.a_win_avg,
                exact_loss_vs_opt: 0.5 - exact.a_win_avg,
                exact_win_avg_vs_br: br.policy_win_avg_vs_br,
                exact_exploitability: br.exploitability,
                mc_win_avg_vs_opt: mc.a_avg_win_rate,
                mc_p0_ci95: [mc.a_as_p0.wilson_ci95_low, mc.a_as_p0.wilson_ci95_high],
                mc_p1_ci95: [mc.a_as_p1.wilson_ci95_low, mc.a_as_p1.wilson_ci95_high],
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pig_solver::solve_optimal;

    #[test]
    fn mc_simulation_matches_exact_dp_within_statistical_tolerance() {
        let rules = PigRules::one_die(30);
        let sol = solve_optimal(rules, 1e-12);
        let sim = simulate_head_to_head(rules, &sol, &sol, 20_000, 2, 12345);
        let exact_p0 = sol.p0_win_prob();
        // 4 SE tolerance (~0.014) prevents flaky tests while verifying correctness.
        assert!(
            (sim.a_as_p0.win_rate - exact_p0).abs() < 4.0 * sim.a_as_p0.std_error + 1e-3,
            "MC P0 {} vs exact {}",
            sim.a_as_p0.win_rate,
            exact_p0
        );
        assert!(
            (sim.a_avg_win_rate - 0.5).abs() < 0.015,
            "MC avg {} vs 0.5",
            sim.a_avg_win_rate
        );
    }

    #[test]
    fn mc_and_crn_are_thread_count_invariant() {
        let rules = PigRules::one_die(30);
        let h20 = HoldAtPolicy::new(20);
        let h15 = HoldAtPolicy::new(15);

        let sp1 = simulate_head_to_head(rules, &h20, &h15, 2_000, 1, 777);
        let sp4 = simulate_head_to_head(rules, &h20, &h15, 2_000, 4, 777);
        assert_eq!(sp1, sp4);

        let crn1 = compare_policies_crn(rules, &h20, &h15, &h20, 1_000, 1, 888);
        let crn4 = compare_policies_crn(rules, &h20, &h15, &h20, 1_000, 4, 888);
        assert_eq!(crn1, crn4);
    }
}
