//! Tiered human-memorizable Blackjack strategies (`H1`, `H2`, `H3`), naive tabletop baselines,
//! and paired-CRN / exact-cell mistake analysis against optimal basic strategy.

#![forbid(unsafe_code)]

use bj_core::{val_label, val_to_idx, Action, BjPolicy, Hand, Rules, StrategyTable};
use bj_sim::{evaluate_paired_crn, simulate, DealMode};
use game_eval::PairedCrnSummary;
use serde::{Deserialize, Serialize};

/// Tier 1 — Minimal 5-Line Core Rule (`H1`), memorizable in ~30 seconds:
/// - Hard: Stand 17+, Stand 13–16 vs 2–6, else Hit.
/// - Double: Hard 10 vs 2–9, Hard 11 vs 2–T.
/// - Soft: Stand 18+, Hit ≤17.
/// - Pairs: Always split A,A and 8,8 (never split anything else).
/// - Insurance: Never.
#[derive(Clone, Copy, Debug, Default)]
pub struct H1Minimal;

impl BjPolicy for H1Minimal {
    fn name(&self) -> &str {
        "H1_Minimal"
    }

    fn choose_action(
        &self,
        hand: &Hand,
        dealer_upcard: u8,
        can_double: bool,
        can_split: bool,
        _can_surrender: bool,
    ) -> Action {
        let total = hand.total();
        if total >= 21 {
            return Action::Stand;
        }
        if can_split && hand.is_pair() && matches!(hand.first_card, 1 | 8) {
            return Action::Split;
        }
        if hand.is_soft() {
            return if total >= 18 {
                Action::Stand
            } else {
                Action::Hit
            };
        }
        if can_double {
            if total == 11 && dealer_upcard != 1 {
                return Action::Double;
            }
            if total == 10 && (2..=9).contains(&dealer_upcard) {
                return Action::Double;
            }
        }
        if total >= 17 || ((13..=16).contains(&total) && (2..=6).contains(&dealer_upcard)) {
            Action::Stand
        } else {
            Action::Hit
        }
    }
}

/// Tier 2 — Compact Tabletop Rule (`H2`), clean ranges without single-cell quirks:
/// - Hard: Stand 17+; Stand 13–16 vs 2–6; Stand 12 vs 4–6; else Hit.
/// - Hard Double: 9 vs 3–6; 10 vs 2–9; 11 vs 2–T.
/// - Soft: Stand 19+; Soft 18 Double vs 3–6, Stand vs 2/7/8, Hit vs 9/T/A;
///   Soft 13–17 Double vs 5–6 (plus 17 vs 3–6, 15–16 vs 4–6? Kept simpler: Soft 13–17 Double vs 4–6, else Hit).
/// - Pairs: Always split A,A and 8,8; split 9,9 vs 2–6, 8–9; split 2,2 / 3,3 / 6,6 / 7,7 vs 2–6 (plus 7,7 vs 7).
/// - Insurance: Never.
#[derive(Clone, Copy, Debug, Default)]
pub struct H2Compact;

impl BjPolicy for H2Compact {
    fn name(&self) -> &str {
        "H2_Compact"
    }

    fn choose_action(
        &self,
        hand: &Hand,
        dealer_upcard: u8,
        can_double: bool,
        can_split: bool,
        _can_surrender: bool,
    ) -> Action {
        let total = hand.total();
        if total >= 21 {
            return Action::Stand;
        }
        if can_split && hand.is_pair() {
            let split = match hand.first_card {
                1 | 8 => true,
                9 => matches!(dealer_upcard, 2..=6 | 8 | 9),
                7 => (2..=7).contains(&dealer_upcard),
                2 | 3 | 6 => (2..=6).contains(&dealer_upcard),
                _ => false,
            };
            if split {
                return Action::Split;
            }
        }
        if hand.is_soft() {
            if total >= 19 {
                return Action::Stand;
            }
            if total == 18 {
                if can_double && (3..=6).contains(&dealer_upcard) {
                    return Action::Double;
                }
                return if matches!(dealer_upcard, 2..=8) {
                    Action::Stand
                } else {
                    Action::Hit
                };
            }
            // Soft 13–17: clean range rule — double vs 4–6, else hit.
            if can_double && (4..=6).contains(&dealer_upcard) {
                return Action::Double;
            }
            return Action::Hit;
        }

        if can_double {
            if total == 11 && dealer_upcard != 1 {
                return Action::Double;
            }
            if total == 10 && (2..=9).contains(&dealer_upcard) {
                return Action::Double;
            }
            if total == 9 && (3..=6).contains(&dealer_upcard) {
                return Action::Double;
            }
        }

        if total >= 17
            || ((13..=16).contains(&total) && (2..=6).contains(&dealer_upcard))
            || (total == 12 && (4..=6).contains(&dealer_upcard))
        {
            Action::Stand
        } else {
            Action::Hit
        }
    }
}

/// Tier 3 — Complete Memorizable 6D S17 DAS Mnemonic (`H3`), matching the exact optimal
/// Total-Dependent 6D S17 DAS Basic Strategy with zero EV loss:
/// - Hard: Stand 17+; Stand 13–16 vs 2–6; Stand 12 vs 4–6; Double 9 vs 3–6, 10 vs 2–9, 11 vs 2–T.
/// - Soft: Stand 19+; Soft 18 Double vs 3–6, Stand vs 2/7/8, Hit vs 9/T/A;
///   Soft 17 Double vs 3–6; Soft 15–16 Double vs 4–6; Soft 13–14 Double vs 5–6; else Hit.
/// - Pairs: Always A,A & 8,8; 9,9 vs 2–6, 8–9; 7,7 / 3,3 / 2,2 vs 2–7; 6,6 vs 2–6; 4,4 vs 5–6; never 5,5 or T,T.
#[derive(Clone, Copy, Debug, Default)]
pub struct H3Complete6dS17;

impl BjPolicy for H3Complete6dS17 {
    fn name(&self) -> &str {
        "H3_Complete6dS17"
    }

    fn choose_action(
        &self,
        hand: &Hand,
        dealer_upcard: u8,
        can_double: bool,
        can_split: bool,
        _can_surrender: bool,
    ) -> Action {
        let total = hand.total();
        if total >= 21 {
            return Action::Stand;
        }
        if can_split && hand.is_pair() {
            let split = match hand.first_card {
                1 | 8 => true,
                9 => matches!(dealer_upcard, 2..=6 | 8 | 9),
                2 | 3 | 7 => (2..=7).contains(&dealer_upcard),
                6 => (2..=6).contains(&dealer_upcard),
                4 => matches!(dealer_upcard, 5 | 6),
                _ => false,
            };
            if split {
                return Action::Split;
            }
        }
        if hand.is_soft() {
            if total >= 19 {
                return Action::Stand;
            }
            if total == 18 {
                if can_double && (3..=6).contains(&dealer_upcard) {
                    return Action::Double;
                }
                return if matches!(dealer_upcard, 2..=8) {
                    Action::Stand
                } else {
                    Action::Hit
                };
            }
            let dbl = match total {
                17 => (3..=6).contains(&dealer_upcard),
                15 | 16 => (4..=6).contains(&dealer_upcard),
                13 | 14 => (5..=6).contains(&dealer_upcard),
                _ => false,
            };
            if can_double && dbl {
                return Action::Double;
            }
            return Action::Hit;
        }

        if can_double {
            if total == 11 && dealer_upcard != 1 {
                return Action::Double;
            }
            if total == 10 && (2..=9).contains(&dealer_upcard) {
                return Action::Double;
            }
            if total == 9 && (3..=6).contains(&dealer_upcard) {
                return Action::Double;
            }
        }

        if total >= 17
            || ((13..=16).contains(&total) && (2..=6).contains(&dealer_upcard))
            || (total == 12 && (4..=6).contains(&dealer_upcard))
        {
            Action::Stand
        } else {
            Action::Hit
        }
    }
}

/// Naive baseline: Mimic the Dealer (Hit ≤ 16, Stand ≥ 17; never double or split).
#[derive(Clone, Copy, Debug, Default)]
pub struct MimicDealer;

impl BjPolicy for MimicDealer {
    fn name(&self) -> &str {
        "MimicDealer"
    }

    fn choose_action(&self, hand: &Hand, _: u8, _: bool, _: bool, _: bool) -> Action {
        if hand.total() >= 17 {
            Action::Stand
        } else {
            Action::Hit
        }
    }
}

/// Naive baseline: Never Bust (Stand on any Hard 12+, Hit Hard ≤ 11, Stand Soft 18+; never double/split).
#[derive(Clone, Copy, Debug, Default)]
pub struct NeverBust;

impl BjPolicy for NeverBust {
    fn name(&self) -> &str {
        "NeverBust"
    }

    fn choose_action(&self, hand: &Hand, _: u8, _: bool, _: bool, _: bool) -> Action {
        if hand.is_soft() {
            if hand.total() >= 18 {
                Action::Stand
            } else {
                Action::Hit
            }
        } else if hand.total() >= 12 {
            Action::Stand
        } else {
            Action::Hit
        }
    }
}

/// Single strategy cell where a policy deviates from the exact optimal `StrategyTable`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellMistake {
    pub hand_label: String,
    pub dealer_upcard: u8,
    pub optimal_action: Action,
    pub policy_action: Action,
    pub ev_loss_cell: f64,
}

/// Complete evaluation summary for a human-memorizable or baseline policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolicyBenchmark {
    pub name: String,
    pub cell_mismatches: usize,
    pub total_ev_sim: f64,
    pub total_ev_se: f64,
    pub crn_vs_optimal: PairedCrnSummary,
    pub top_mistakes: Vec<CellMistake>,
}

/// Counts and ranks every 2-card basic-strategy cell where `policy` differs from `optimal`.
pub fn find_cell_mistakes<P: BjPolicy + ?Sized>(
    policy: &P,
    optimal: &StrategyTable,
) -> Vec<CellMistake> {
    let mut mistakes = Vec::new();
    let can_surr = optimal.rules.late_surrender;

    // Hard totals 5..=20 (representative 2-card hands with `can_split = false`).
    for total in 5u8..=20 {
        let (c1, c2) = if total <= 11 {
            (2, total - 2)
        } else {
            (10, total - 10)
        };
        // Avoid pair when a valid non-pair 2-card hard hand exists (all totals except 20).
        let (c1, c2) = if c1 == c2 && total < 20 {
            (c1 + 1, c2 - 1)
        } else {
            (c1, c2)
        };
        let h = Hand::new_two(c1, c2, false);
        for u in 1u8..=10 {
            let cell = optimal.hard[(total - 4) as usize][val_to_idx(u)];
            let act = policy.choose_action(&h, u, true, false, can_surr);
            if act != cell.best {
                let loss = (cell.best_ev() - cell.ev_for_action(act)).max(0.0);
                mistakes.push(CellMistake {
                    hand_label: format!("Hard {}", total),
                    dealer_upcard: u,
                    optimal_action: cell.best,
                    policy_action: act,
                    ev_loss_cell: loss,
                });
            }
        }
    }

    // Soft totals 13..=20 (A,2 .. A,9).
    for total in 13u8..=20 {
        let h = Hand::new_two(1, total - 11, false);
        for u in 1u8..=10 {
            let cell = optimal.soft[(total - 12) as usize][val_to_idx(u)];
            let act = policy.choose_action(&h, u, true, false, can_surr);
            if act != cell.best {
                let loss = (cell.best_ev() - cell.ev_for_action(act)).max(0.0);
                mistakes.push(CellMistake {
                    hand_label: format!("Soft A,{}", total - 11),
                    dealer_upcard: u,
                    optimal_action: cell.best,
                    policy_action: act,
                    ev_loss_cell: loss,
                });
            }
        }
    }

    // Pairs A,A .. T,T.
    for r in 1u8..=10 {
        let h = Hand::new_two(r, r, false);
        for u in 1u8..=10 {
            let cell = optimal.pair[val_to_idx(r)][val_to_idx(u)];
            let act = policy.choose_action(&h, u, true, true, can_surr);
            if act != cell.best {
                let loss = (cell.best_ev() - cell.ev_for_action(act)).max(0.0);
                let lbl = val_label(r);
                mistakes.push(CellMistake {
                    hand_label: format!("Pair {},{}", lbl, lbl),
                    dealer_upcard: u,
                    optimal_action: cell.best,
                    policy_action: act,
                    ev_loss_cell: loss,
                });
            }
        }
    }

    mistakes.sort_by(|a, b| {
        b.ev_loss_cell
            .partial_cmp(&a.ev_loss_cell)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    mistakes
}

/// Benchmarks `policy` against `optimal` using both exact cell diffing and paired CRN Monte Carlo.
pub fn benchmark_policy<P: BjPolicy + ?Sized>(
    policy: &P,
    optimal: &StrategyTable,
    rules: &Rules,
    num_hands: u64,
    seed: u64,
    threads: usize,
) -> PolicyBenchmark {
    let mistakes = find_cell_mistakes(policy, optimal);
    let sim = simulate(policy, rules, DealMode::FreshShoe, num_hands, seed, threads);
    let crn = evaluate_paired_crn(optimal, policy, rules, num_hands, seed + 17, threads);

    PolicyBenchmark {
        name: policy.name().to_string(),
        cell_mismatches: mistakes.len(),
        total_ev_sim: sim.mean_ev,
        total_ev_se: sim.std_error,
        crn_vs_optimal: crn,
        top_mistakes: mistakes.into_iter().take(8).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bj_solver::solve;

    #[test]
    fn h3_matches_exact_6d_s17_das_with_zero_mismatches() {
        let res = solve(&Rules::standard_6d());
        let mistakes = find_cell_mistakes(&H3Complete6dS17, &res.table);
        assert!(
            mistakes.is_empty(),
            "H3Complete6dS17 should match 6D S17 DAS exactly, found: {:?}",
            mistakes
        );
    }

    #[test]
    fn hierarchy_of_mismatches_is_strictly_improving() {
        let res = solve(&Rules::standard_6d());
        let m_h3 = find_cell_mistakes(&H3Complete6dS17, &res.table).len();
        let m_h2 = find_cell_mistakes(&H2Compact, &res.table).len();
        let m_h1 = find_cell_mistakes(&H1Minimal, &res.table).len();
        let m_mimic = find_cell_mistakes(&MimicDealer, &res.table).len();
        assert_eq!(m_h3, 0);
        assert!(m_h2 < m_h1 && m_h1 < m_mimic);
    }
}
