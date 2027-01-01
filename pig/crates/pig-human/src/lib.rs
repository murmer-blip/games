//! Tiered human-memorizable Pig strategies (`H1`, `H2`, `H3`) and exact zero-noise
//! parameter optimization against both the exact Optimal strategy and exact Best Response.

#![forbid(unsafe_code)]

use game_eval::{build_capped_pool, clamp_solver_threads};
use pig_core::{HoldAtPolicy, PigPolicy, PigRules, PigState};
use pig_solver::{
    compute_exact_best_response, evaluate_policy_pair, evaluate_policy_vs_optimal_fast,
    OptimalSolution,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Tier 1 (`H1`): Single-number fixed hold rule (+ always hold immediately when winning).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Tier1Rule {
    pub hold_at: u16,
}

impl PigPolicy for Tier1Rule {
    #[inline]
    fn hold_prob(&self, rules: &PigRules, state: PigState) -> f64 {
        HoldAtPolicy::new(self.hold_at).hold_prob(rules, state)
    }
}

/// Tier 2 (`H2`): 3-number "Base + Pace + Endgame Race" rule (generalizes the classic
/// Neller & Presser "Hold at 21 + round((j - i) / 8), race to win if i >= 71 or j >= 71").
///
/// - If `my_score >= race_at || opp_score >= race_at`: roll until `my_score + turn_total >= target`.
/// - Otherwise: hold at `clamp(base + round((opp_score - my_score) / pace_div), 1, target - my_score)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Tier2PaceRaceRule {
    /// Base hold threshold when scores are tied (e.g., `21`).
    pub base: i32,
    /// Score-difference divisor (e.g., `8` -> `+1` hold per `8` points behind, `-1` per `8` ahead).
    pub pace_div: i32,
    /// Endgame race trigger: if either player's score is `>= race_at`, roll to win.
    pub race_at: u16,
}

impl Tier2PaceRaceRule {
    /// Classic Neller & Presser (2004) "Score Difference" rule (`21`, `8`, `71`).
    pub const fn neller_presser_classic() -> Self {
        Self {
            base: 21,
            pace_div: 8,
            race_at: 71,
        }
    }

    #[inline]
    pub fn threshold(&self, rules: &PigRules, my_score: u16, opp_score: u16) -> u16 {
        let to_win = rules.target - my_score;
        if my_score >= self.race_at || opp_score >= self.race_at {
            return to_win;
        }
        let diff = (opp_score as i32) - (my_score as i32);
        let adj = rounded_div(diff, self.pace_div);
        (self.base + adj).clamp(1, to_win as i32) as u16
    }
}

impl PigPolicy for Tier2PaceRaceRule {
    #[inline]
    fn hold_prob(&self, rules: &PigRules, state: PigState) -> f64 {
        if state.turn_total == 0 {
            0.0
        } else if state.my_score + state.turn_total >= rules.target
            || state.turn_total >= self.threshold(rules, state.my_score, state.opp_score)
        {
            1.0
        } else {
            0.0
        }
    }
}

/// Tier 3 (`H3`): Refined 5-number tabletop rule adding asymmetric own-sprint vs opponent-danger
/// thresholds and separate trailing/leading pace slopes.
///
/// - If `my_score >= self_race_at || opp_score >= opp_race_at`: roll to win (`target - my_score`).
/// - Otherwise:
///   - If trailing (`opp > my`): `threshold = base + round((opp - my) / trail_div)`
///   - If leading (`my >= opp`): `threshold = base - round((my - opp) / lead_div)`
///   - If `opp >= danger_at` (opponent approaching endgame): add `danger_bonus`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Tier3RefinedRule {
    pub base: i32,
    pub trail_div: i32,
    pub lead_div: i32,
    pub self_race_at: u16,
    pub opp_race_at: u16,
    pub danger_at: u16,
    pub danger_bonus: i32,
}

impl Tier3RefinedRule {
    #[inline]
    pub fn threshold(&self, rules: &PigRules, my_score: u16, opp_score: u16) -> u16 {
        let to_win = rules.target - my_score;
        if my_score >= self.self_race_at || opp_score >= self.opp_race_at {
            return to_win;
        }
        let mut t = if opp_score >= my_score {
            self.base + rounded_div((opp_score - my_score) as i32, self.trail_div)
        } else {
            self.base - rounded_div((my_score - opp_score) as i32, self.lead_div)
        };
        if opp_score >= self.danger_at {
            t += self.danger_bonus;
        }
        t.clamp(1, to_win as i32) as u16
    }
}

impl PigPolicy for Tier3RefinedRule {
    #[inline]
    fn hold_prob(&self, rules: &PigRules, state: PigState) -> f64 {
        if state.turn_total == 0 {
            0.0
        } else if state.my_score + state.turn_total >= rules.target
            || state.turn_total >= self.threshold(rules, state.my_score, state.opp_score)
        {
            1.0
        } else {
            0.0
        }
    }
}

/// Integer division rounded to nearest integer (symmetric half away from zero).
#[inline]
fn rounded_div(num: i32, den: i32) -> i32 {
    debug_assert!(den > 0);
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

/// Exact evaluation metrics for a distilled human strategy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanPolicyReport {
    pub name: String,
    pub description: String,
    pub win_as_p0_vs_opt: f64,
    pub win_as_p1_vs_opt: f64,
    pub win_avg_vs_opt: f64,
    /// Win-rate loss vs. Optimal (`0.50 - win_avg_vs_opt`, in win-probability units).
    pub loss_vs_opt: f64,
    pub win_as_p0_vs_br: f64,
    pub win_as_p1_vs_br: f64,
    pub win_avg_vs_br: f64,
    /// Exact exploitability (`0.50 - win_avg_vs_br`).
    pub exact_exploitability: f64,
    /// Fraction of non-terminal `(i, j, k)` decision states matching the exact optimal action.
    pub action_agreement_rate: f64,
}

/// Computes exact metrics for `policy` against `optimal` and against its exact Best Response.
pub fn evaluate_human_policy<P: PigPolicy + ?Sized>(
    name: impl Into<String>,
    description: impl Into<String>,
    rules: PigRules,
    optimal: &OptimalSolution,
    policy: &P,
) -> HumanPolicyReport {
    let vs_opt = evaluate_policy_pair(rules, policy, optimal, 1e-12);
    let vs_br = compute_exact_best_response(rules, policy, 1e-12);
    let agree = compute_action_agreement(rules, optimal, policy);
    HumanPolicyReport {
        name: name.into(),
        description: description.into(),
        win_as_p0_vs_opt: vs_opt.a_win_as_p0,
        win_as_p1_vs_opt: vs_opt.a_win_as_p1,
        win_avg_vs_opt: vs_opt.a_win_avg,
        loss_vs_opt: 0.5 - vs_opt.a_win_avg,
        win_as_p0_vs_br: vs_br.policy_win_as_p0_vs_br,
        win_as_p1_vs_br: vs_br.policy_win_as_p1_vs_br,
        win_avg_vs_br: vs_br.policy_win_avg_vs_br,
        exact_exploitability: vs_br.exploitability,
        action_agreement_rate: agree,
    }
}

/// Computes exact fraction of decision states `(i, j, k)` (`k > 0`) where `policy` agrees with `optimal`.
pub fn compute_action_agreement<P: PigPolicy + ?Sized>(
    rules: PigRules,
    optimal: &OptimalSolution,
    policy: &P,
) -> f64 {
    let t = rules.target;
    let mut total = 0u64;
    let mut agree = 0u64;
    for i in 0..t {
        for j in 0..t {
            for k in 1..(t - i) {
                total += 1;
                let st = PigState {
                    my_score: i,
                    opp_score: j,
                    turn_total: k,
                };
                if policy.action(&rules, st) == optimal.action(&rules, st) {
                    agree += 1;
                }
            }
        }
    }
    (agree as f64) / (total.max(1) as f64)
}

/// Complete distillation result containing optimized `H1`, `H2`, `H3` and classic benchmarks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DistillationBundle {
    pub rules: PigRules,
    pub best_h1: Tier1Rule,
    pub best_h2: Tier2PaceRaceRule,
    pub best_h3: Tier3RefinedRule,
    pub reports: Vec<HumanPolicyReport>,
}

/// Optimizes `H1`, `H2`, and `H3` using exact zero-noise evaluation (minimizing exact loss vs. Optimal,
/// breaking near-ties by lower exact exploitability) and evaluates all tiers + classic published rules.
pub fn distill_human_strategies(
    rules: PigRules,
    optimal: &OptimalSolution,
    threads: usize,
) -> DistillationBundle {
    let eval_tol = 1e-7;
    let pool = build_capped_pool(clamp_solver_threads(threads)).expect("build capped pool");

    // 1. Optimize Tier 1 (exact parallel scan over 8..=45, capped at target).
    let t_min = 8u16.min(rules.target);
    let t_max = if rules.target <= 45 {
        rules.target
    } else {
        (rules.target / 2).clamp(15, 45)
    };
    let best_h1 = pool.install(|| {
        (t_min..=t_max)
            .into_par_iter()
            .map(|h| {
                let cand = Tier1Rule { hold_at: h };
                let w = evaluate_policy_vs_optimal_fast(rules, &cand, optimal, eval_tol);
                (cand, w)
            })
            .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
            .map(|(c, _)| c)
            .unwrap_or(Tier1Rule { hold_at: 20 })
    });

    // 2. Optimize Tier 2 (parallel coarse grid + fine polish + exploitability tie-breaking).
    // The endgame sprint distance in Pig is ~29 points below target regardless of target score,
    // so anchor `race_lo..=race_hi` around `target - 29` rather than a fixed percentage of target.
    let base_lo = (best_h1.hold_at as i32 - 6).max(6);
    let base_hi = (best_h1.hold_at as i32 + 5).min(rules.target as i32);
    let race_lo = rules.target.saturating_sub(38);
    let race_hi = rules.target.saturating_sub(15).min(rules.target - 1);

    let mut t2_cands = Vec::new();
    for base in base_lo..=base_hi {
        for pace_div in [4, 6, 8, 10, 12] {
            for race_at in (race_lo..=race_hi).step_by(2) {
                t2_cands.push(Tier2PaceRaceRule {
                    base,
                    pace_div,
                    race_at,
                });
            }
        }
    }
    if rules.target <= 30 {
        t2_cands.push(Tier2PaceRaceRule {
            base: rules.target as i32,
            pace_div: 8,
            race_at: 0,
        });
    }
    let (mut best_h2, mut best_h2_win) = pool.install(|| {
        t2_cands
            .into_par_iter()
            .map(|cand| {
                let w = evaluate_policy_vs_optimal_fast(rules, &cand, optimal, eval_tol);
                (cand, w)
            })
            .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
            .unwrap_or((
                Tier2PaceRaceRule {
                    base: best_h1.hold_at as i32,
                    pace_div: 8,
                    race_at: race_lo,
                },
                0.0,
            ))
    });

    // Fine parallel neighborhood polish around best_h2, breaking near-ties (<= 1e-6) by lower
    // exact exploitability.
    let mut t2_polish = Vec::new();
    for db in -2..=2 {
        let base = (best_h2.base + db).clamp(6, rules.target as i32);
        for pace_div in [
            (best_h2.pace_div - 1).max(3),
            best_h2.pace_div,
            best_h2.pace_div + 1,
        ] {
            for dr in -2i32..=2 {
                let race_at =
                    (best_h2.race_at as i32 + dr).clamp(0, (rules.target - 1) as i32) as u16;
                t2_polish.push(Tier2PaceRaceRule {
                    base,
                    pace_div,
                    race_at,
                });
            }
        }
    }
    let scored_polish: Vec<(Tier2PaceRaceRule, f64)> = pool.install(|| {
        t2_polish
            .into_par_iter()
            .map(|cand| {
                let w = evaluate_policy_vs_optimal_fast(rules, &cand, optimal, eval_tol);
                (cand, w)
            })
            .collect()
    });
    if let Some(&(_, max_w)) = scored_polish
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        if max_w >= best_h2_win - 1e-6 {
            let mut near_best: Vec<(Tier2PaceRaceRule, f64)> = scored_polish
                .into_iter()
                .filter(|&(_, w)| w >= max_w - 1e-6)
                .collect();
            near_best.sort_by(|a, b| b.1.total_cmp(&a.1));
            near_best.truncate(6);
            if let Some((cand, w, _)) = pool.install(|| {
                near_best
                    .into_par_iter()
                    .map(|(cand, w)| {
                        let expl = compute_exact_best_response(rules, &cand, 1e-8).exploitability;
                        (cand, w, expl)
                    })
                    .reduce_with(|a, b| {
                        if (b.1 - a.1).abs() <= 1e-6 {
                            if b.2 < a.2 { b } else { a }
                        } else if b.1 > a.1 {
                            b
                        } else {
                            a
                        }
                    })
            }) {
                best_h2 = cand;
                best_h2_win = w;
            }
        }
    }
    let _ = best_h2_win;

    // 3. Optimize Tier 3 via parallel coordinate ascent seeded from best_h2.
    let mut best_h3 = Tier3RefinedRule {
        base: best_h2.base,
        trail_div: best_h2.pace_div,
        lead_div: best_h2.pace_div,
        self_race_at: best_h2.race_at,
        opp_race_at: best_h2.race_at,
        danger_at: (rules.target as i32 * 60 / 100) as u16,
        danger_bonus: 0,
    };
    let mut best_h3_win = evaluate_policy_vs_optimal_fast(rules, &best_h3, optimal, eval_tol);

    for _pass in 0..2 {
        let mut improved = false;

        let pick_best = |cands: Vec<Tier3RefinedRule>, current_best: (Tier3RefinedRule, f64)| {
            let best = pool.install(|| {
                cands
                    .into_par_iter()
                    .map(|cand| {
                        let w = evaluate_policy_vs_optimal_fast(rules, &cand, optimal, eval_tol);
                        (cand, w)
                    })
                    .reduce_with(|a, b| if b.1 > a.1 { b } else { a })
            });
            match best {
                Some((c, w)) if w > current_best.1 + 1e-8 => (c, w, true),
                _ => (current_best.0, current_best.1, false),
            }
        };

        let cands: Vec<_> = ((best_h3.base - 3).max(8)..=(best_h3.base + 3))
            .map(|base| Tier3RefinedRule { base, ..best_h3 })
            .collect();
        let (c, w, ch) = pick_best(cands, (best_h3, best_h3_win));
        best_h3 = c;
        best_h3_win = w;
        improved |= ch;

        let cands: Vec<_> = [4, 5, 6, 7, 8, 9, 10, 12]
            .into_iter()
            .map(|trail_div| Tier3RefinedRule {
                trail_div,
                ..best_h3
            })
            .collect();
        let (c, w, ch) = pick_best(cands, (best_h3, best_h3_win));
        best_h3 = c;
        best_h3_win = w;
        improved |= ch;

        let cands: Vec<_> = [4, 5, 6, 7, 8, 9, 10, 12, 16, 20]
            .into_iter()
            .map(|lead_div| Tier3RefinedRule {
                lead_div,
                ..best_h3
            })
            .collect();
        let (c, w, ch) = pick_best(cands, (best_h3, best_h3_win));
        best_h3 = c;
        best_h3_win = w;
        improved |= ch;

        let cands: Vec<_> = ((race_lo.saturating_sub(4))..=(race_hi + 4).min(rules.target - 1))
            .map(|self_race_at| Tier3RefinedRule {
                self_race_at,
                ..best_h3
            })
            .collect();
        let (c, w, ch) = pick_best(cands, (best_h3, best_h3_win));
        best_h3 = c;
        best_h3_win = w;
        improved |= ch;

        let cands: Vec<_> = ((race_lo.saturating_sub(4))..=(race_hi + 4).min(rules.target - 1))
            .map(|opp_race_at| Tier3RefinedRule {
                opp_race_at,
                ..best_h3
            })
            .collect();
        let (c, w, ch) = pick_best(cands, (best_h3, best_h3_win));
        best_h3 = c;
        best_h3_win = w;
        improved |= ch;

        let mut danger_cands = Vec::new();
        for danger_at in ((rules.target * 45 / 100)..=(best_h3.opp_race_at)).step_by(4) {
            for danger_bonus in 0..=6 {
                danger_cands.push(Tier3RefinedRule {
                    danger_at,
                    danger_bonus,
                    ..best_h3
                });
            }
        }
        let (c, w, ch) = pick_best(danger_cands, (best_h3, best_h3_win));
        best_h3 = c;
        best_h3_win = w;
        improved |= ch;

        if !improved {
            break;
        }
    }

    let mut reports = Vec::new();
    reports.push(evaluate_human_policy(
        "HoldAt20",
        "Classic 'Hold at 20' (or win immediately)",
        rules,
        optimal,
        &HoldAtPolicy::new(20),
    ));
    reports.push(evaluate_human_policy(
        "HoldAt25",
        "Classic 'Hold at 25' (or win immediately)",
        rules,
        optimal,
        &HoldAtPolicy::new(25),
    ));
    reports.push(evaluate_human_policy(
        "H1_OptimalFixed",
        format!("Tier 1: Hold at {} (or win immediately)", best_h1.hold_at),
        rules,
        optimal,
        &best_h1,
    ));
    if rules.target == 100 && rules.variant == pig_core::PigVariant::OneDie {
        let np = Tier2PaceRaceRule::neller_presser_classic();
        reports.push(evaluate_human_policy(
            "H2_NellerPresser",
            format!(
                "Classic Neller-Presser: Hold at {} + round((j-i)/{}), race to win if i>={} or j>={}",
                np.base, np.pace_div, np.race_at, np.race_at
            ),
            rules,
            optimal,
            &np,
        ));
    }
    reports.push(evaluate_human_policy(
        "H2_PaceRace",
        format!(
            "Tier 2: Hold at {} + round((j-i)/{}), race to win if i>={} or j>={}",
            best_h2.base, best_h2.pace_div, best_h2.race_at, best_h2.race_at
        ),
        rules,
        optimal,
        &best_h2,
    ));
    reports.push(evaluate_human_policy(
        "H3_Refined",
        format!(
            "Tier 3: Base {}, trail +(j-i)/{}, lead -(i-j)/{}, race if i>={} or j>={}, +{} if j>={}",
            best_h3.base,
            best_h3.trail_div,
            best_h3.lead_div,
            best_h3.self_race_at,
            best_h3.opp_race_at,
            best_h3.danger_bonus,
            best_h3.danger_at
        ),
        rules,
        optimal,
        &best_h3,
    ));

    DistillationBundle {
        rules,
        best_h1,
        best_h2,
        best_h3,
        reports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pig_solver::solve_optimal;

    #[test]
    fn tier2_beats_tier1_on_standard_pig() {
        let rules = PigRules::standard();
        let sol = solve_optimal(rules, 1e-12);
        let h1 = evaluate_human_policy("H1", "Hold 20", rules, &sol, &Tier1Rule { hold_at: 20 });
        let h2 = evaluate_human_policy(
            "H2",
            "NP",
            rules,
            &sol,
            &Tier2PaceRaceRule::neller_presser_classic(),
        );
        assert!(h2.win_avg_vs_opt > h1.win_avg_vs_opt);
        assert!(h2.exact_exploitability < h1.exact_exploitability);
        // Classic Neller-Presser rule loses less than 0.50 pp win rate vs optimal!
        assert!(
            h2.loss_vs_opt < 0.005,
            "H2 loss vs opt too high: {}",
            h2.loss_vs_opt
        );
    }

    #[test]
    fn small_target_h2_beats_h1_at_50_and_is_exact_at_25() {
        let r50 = PigRules::one_die(50);
        let sol50 = solve_optimal(r50, 1e-12);
        let dist50 = distill_human_strategies(r50, &sol50, 2);
        let h1_50 = dist50
            .reports
            .iter()
            .find(|r| r.name == "H1_OptimalFixed")
            .unwrap();
        let h2_50 = dist50
            .reports
            .iter()
            .find(|r| r.name == "H2_PaceRace")
            .unwrap();
        assert!(
            h2_50.loss_vs_opt < h1_50.loss_vs_opt,
            "T=50 H2 ({:.4}) should beat H1 ({:.4})",
            h2_50.loss_vs_opt,
            h1_50.loss_vs_opt
        );
        assert!(
            h2_50.loss_vs_opt < 0.002,
            "T=50 H2 loss too high: {:.4}",
            h2_50.loss_vs_opt
        );

        let r25 = PigRules::one_die(25);
        let sol25 = solve_optimal(r25, 1e-12);
        let dist25 = distill_human_strategies(r25, &sol25, 2);
        let h2_25 = dist25
            .reports
            .iter()
            .find(|r| r.name == "H2_PaceRace")
            .unwrap();
        assert!(
            h2_25.loss_vs_opt.abs() < 1e-10,
            "T=25 H2 should be exact RollToWin, got loss {}",
            h2_25.loss_vs_opt
        );
    }
}
