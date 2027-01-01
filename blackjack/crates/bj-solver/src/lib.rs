//! Exact Dynamic Programming & Finite-Shoe Combinatorial Solvers for Blackjack.
//!
//! Supports both:
//! - Exact stationary infinite-deck DP (`num_decks == 0`)
//! - Exact finite-shoe combinatorial DP (`num_decks >= 1`), with:
//!   - Exact finite-shoe dealer outcome distributions (American Peek & ENHC)
//!   - Exact dealer non-BJ hole-card conditioning on player draws under Peek
//!   - Exact full-shoe card-removal backward induction over all non-busting player
//!     hand multisets for Stand, Hit, Double, and Surrender (both CD and TD)
//!   - Finite-shoe card-removal split/resplit evaluation tracking exact remaining copies
//!     of the split rank across up to `max_split_hands` hands (exact for split Aces NRSA;
//!     standard single-hand exact-removal approximation for multi-card non-Ace splits).

#![forbid(unsafe_code)]

use std::collections::HashMap;

use bj_core::{
    idx_to_val, val_label, val_to_idx, Action, CellDecision, Rules, ShoeCounts, StrategyTable,
    NUM_VALUES, UPCARD_DISPLAY_ORDER,
};
use game_eval::build_capped_pool;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Exact dealer terminal outcome probabilities:
/// - `probs`: `[P(17), P(18), P(19), P(20), P(non-natural 21), P(bust)]`
/// - `p_natural_bj`: `0.0` when conditioned on no dealer natural BJ (`dealer_peek == true`),
///   or exact `P(dealer natural BJ)` under ENHC (`dealer_peek == false`).
///
/// In all cases, `probs.iter().sum::<f64>() + p_natural_bj == 1.0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DealerOutcomes {
    pub probs: [f64; 6],
    #[serde(default)]
    pub p_natural_bj: f64,
}

impl DealerOutcomes {
    #[inline]
    pub fn p_bust(&self) -> f64 {
        self.probs[5]
    }

    #[inline]
    pub fn sum(&self) -> f64 {
        self.probs.iter().sum::<f64>() + self.p_natural_bj
    }

    /// Exact EV of standing with a non-natural `player_total` (`<= 21`) against this dealer distribution.
    ///
    /// Under ENHC (`p_natural_bj > 0`), even a non-natural 21 loses `-1.0` against dealer natural BJ.
    #[inline]
    pub fn ev_stand(&self, player_total: u8) -> f64 {
        if player_total > 21 {
            return -1.0;
        }
        let mut ev = self.probs[5] - self.p_natural_bj;
        for d in 17u8..=21 {
            let p = self.probs[(d - 17) as usize];
            if player_total > d {
                ev += p;
            } else if player_total < d {
                ev -= p;
            }
        }
        ev
    }
}

/// Infinite-deck stationary card-value probabilities (`1/13` for A,2..9; `4/13` for 10).
#[inline]
pub fn infinite_deck_probs() -> [f64; NUM_VALUES] {
    let mut p = [1.0 / 13.0; NUM_VALUES];
    p[val_to_idx(10)] = 4.0 / 13.0;
    p
}

/// Returns the hole-card value that completes a dealer natural Blackjack when `dealer_peek` is enabled.
#[inline]
const fn peek_excluded_hole(upcard: u8, dealer_peek: bool) -> Option<u8> {
    if !dealer_peek {
        return None;
    }
    match upcard {
        1 => Some(10),
        10 => Some(1),
        _ => None,
    }
}

/// Exact conditional probability of drawing `card_val` from remaining shoe `sc`
/// given that the dealer's unobserved hole card is NOT `excluded_hole` (American peek).
///
/// When `excluded_hole` is `None`, returns the standard hypergeometric draw probability `sc.prob(card_val)`.
#[inline]
fn cond_draw_prob(sc: &ShoeCounts, card_val: u8, excluded_hole: Option<u8>) -> f64 {
    let cnt = sc.count(card_val);
    if cnt == 0 || sc.total == 0 {
        return 0.0;
    }
    match excluded_hole {
        None => (cnt as f64) / (sc.total as f64),
        Some(b) => {
            if sc.total <= 1 {
                return 0.0;
            }
            let n = sc.total as f64;
            let cnt_b = sc.count(b) as f64;
            let m = n - cnt_b; // number of non-BJ hole cards left
            if m <= 0.0 {
                return 0.0;
            }
            if card_val == b {
                cnt_b / (n - 1.0)
            } else {
                (cnt as f64) * ((m - 1.0) / (m * (n - 1.0)))
            }
        }
    }
}

/// Computes exact dealer terminal probabilities under infinite-deck stationary draws.
///
/// If `rules.dealer_peek` is true, conditions on NO dealer natural blackjack (`p_natural_bj = 0.0`).
/// If `rules.dealer_peek` is false (ENHC), separates `p_natural_bj` from non-natural `probs[0..6]`.
pub fn dealer_outcomes_infinite(upcard: u8, rules: &Rules) -> DealerOutcomes {
    let card_p = infinite_deck_probs();
    // DP table indexed by [hard_sum 0..=21][has_ace 0..2].
    let mut dp = [[[0.0f64; 6]; 2]; 22];

    for hard_sum in (1usize..=21).rev() {
        for has_ace in [true, false] {
            let ai = usize::from(has_ace);
            let is_soft = has_ace && hard_sum <= 11;
            let total = if is_soft { hard_sum + 10 } else { hard_sum };

            if total >= 18 || (total == 17 && (!is_soft || !rules.dealer_hits_soft_17)) {
                dp[hard_sum][ai][total - 17] = 1.0;
                continue;
            }

            let mut acc = [0.0f64; 6];
            for (idx, &p) in card_p.iter().enumerate() {
                let c = idx_to_val(idx) as usize;
                let nh = hard_sum + c;
                if nh > 21 {
                    acc[5] += p;
                } else {
                    let na = usize::from(has_ace || c == 1);
                    for k in 0..6 {
                        acc[k] += p * dp[nh][na][k];
                    }
                }
            }
            dp[hard_sum][ai] = acc;
        }
    }

    let mut norm = 0.0;
    let mut out = [0.0f64; 6];
    let mut p_natural_bj = 0.0;
    for (idx, &p) in card_p.iter().enumerate() {
        let hole = idx_to_val(idx);
        let is_nat = (upcard == 1 && hole == 10) || (upcard == 10 && hole == 1);
        if is_nat {
            if rules.dealer_peek {
                continue;
            } else {
                p_natural_bj += p;
                continue;
            }
        }
        norm += p;
        let nh = (upcard + hole) as usize;
        let na = usize::from(upcard == 1 || hole == 1);
        for k in 0..6 {
            out[k] += p * dp[nh][na][k];
        }
    }
    if rules.dealer_peek && norm > 0.0 {
        for v in &mut out {
            *v /= norm;
        }
    }
    DealerOutcomes {
        probs: out,
        p_natural_bj,
    }
}

/// Computes exact finite-shoe dealer terminal outcome probabilities given `counts`
/// (which must ALREADY have `upcard` and all dealt player cards removed).
///
/// If `rules.dealer_peek` is true, conditions on NO dealer natural blackjack (`p_natural_bj = 0.0`).
/// If `rules.dealer_peek` is false (ENHC), reports exact `p_natural_bj` separately from non-natural outcomes.
pub fn dealer_outcomes_finite(
    upcard: u8,
    counts: &ShoeCounts,
    rules: &Rules,
) -> DealerOutcomes {
    let mut sc = *counts;
    let mut out = [0.0f64; 6];
    let mut p_natural_bj = 0.0;

    if sc.total == 0 {
        return DealerOutcomes {
            probs: out,
            p_natural_bj,
        };
    }

    let denom = if rules.dealer_peek {
        let mut non_bj = sc.total;
        if upcard == 1 {
            non_bj -= sc.count(10) as u32;
        } else if upcard == 10 {
            non_bj -= sc.count(1) as u32;
        }
        non_bj
    } else {
        sc.total
    };

    if denom == 0 {
        return DealerOutcomes {
            probs: out,
            p_natural_bj,
        };
    }

    let inv_denom = 1.0 / (denom as f64);
    for idx in 0..NUM_VALUES {
        let hole = idx_to_val(idx);
        let cnt = sc.counts[idx];
        if cnt == 0 {
            continue;
        }
        let is_nat = (upcard == 1 && hole == 10) || (upcard == 10 && hole == 1);
        if is_nat {
            if rules.dealer_peek {
                continue;
            } else {
                p_natural_bj += (cnt as f64) * inv_denom;
                continue;
            }
        }
        let p_hole = (cnt as f64) * inv_denom;
        let nh = upcard + hole;
        let na = upcard == 1 || hole == 1;
        let is_soft = na && nh <= 11;
        let total = if is_soft { nh + 10 } else { nh };
        if total >= 18 || (total == 17 && (!is_soft || !rules.dealer_hits_soft_17)) {
            out[(total - 17) as usize] += p_hole;
        } else {
            sc.counts[idx] = cnt - 1;
            sc.total -= 1;
            dealer_recurse(nh, na, &mut sc, p_hole, rules.dealer_hits_soft_17, &mut out);
            sc.counts[idx] = cnt;
            sc.total += 1;
        }
    }

    DealerOutcomes {
        probs: out,
        p_natural_bj,
    }
}

fn dealer_recurse(
    hard_sum: u8,
    has_ace: bool,
    sc: &mut ShoeCounts,
    prob: f64,
    h17: bool,
    out: &mut [f64; 6],
) {
    if sc.total == 0 {
        return;
    }
    let inv_total = prob / (sc.total as f64);
    let max_non_bust_val = 21 - hard_sum;
    let max_non_bust_idx = (max_non_bust_val as usize).min(NUM_VALUES);

    // Non-busting draws `c = 1..=max_non_bust_val`.
    for idx in 0..max_non_bust_idx {
        let cnt = sc.counts[idx];
        if cnt == 0 {
            continue;
        }
        let c = idx_to_val(idx);
        let p_next = (cnt as f64) * inv_total;
        let nh = hard_sum + c;
        let na = has_ace || c == 1;
        let is_soft = na && nh <= 11;
        let total = if is_soft { nh + 10 } else { nh };
        if total >= 18 || (total == 17 && (!is_soft || !h17)) {
            out[(total - 17) as usize] += p_next;
        } else {
            sc.counts[idx] = cnt - 1;
            sc.total -= 1;
            dealer_recurse(nh, na, sc, p_next, h17, out);
            sc.counts[idx] = cnt;
            sc.total += 1;
        }
    }

    // All remaining indices `max_non_bust_idx..NUM_VALUES` immediately bust.
    let mut bust_cnt = 0u32;
    for idx in max_non_bust_idx..NUM_VALUES {
        bust_cnt += sc.counts[idx] as u32;
    }
    if bust_cnt > 0 {
        out[5] += (bust_cnt as f64) * inv_total;
    }
}

/// Player EV tables computed via backward induction against a fixed dealer outcome distribution
/// and stationary draw probabilities `card_p` (exact for infinite-deck stationary play).
#[derive(Clone, Debug)]
struct PlayerDp {
    ev_best_hs: [[f64; 2]; 22],
    ev_hit: [[f64; 2]; 22],
    ev_stand: [[f64; 2]; 22],
    ev_double: [[f64; 2]; 22],
}

impl PlayerDp {
    fn solve(dealer: &DealerOutcomes, card_p: &[f64; NUM_VALUES]) -> Self {
        let mut ev_stand = [[0.0f64; 2]; 22];
        let mut ev_hit = [[0.0f64; 2]; 22];
        let mut ev_double = [[0.0f64; 2]; 22];
        let mut ev_best_hs = [[0.0f64; 2]; 22];

        for hard_sum in (1usize..=21).rev() {
            for has_ace in [true, false] {
                let ai = usize::from(has_ace);
                let is_soft = has_ace && hard_sum <= 11;
                let total = if is_soft { hard_sum + 10 } else { hard_sum } as u8;

                let stand = dealer.ev_stand(total);
                ev_stand[hard_sum][ai] = stand;

                if total == 21 {
                    ev_hit[hard_sum][ai] = -1.0;
                    ev_double[hard_sum][ai] = -2.0;
                    ev_best_hs[hard_sum][ai] = stand;
                    continue;
                }

                let mut hit = 0.0;
                let mut dbl = 0.0;
                for (idx, &p) in card_p.iter().enumerate() {
                    let c = idx_to_val(idx) as usize;
                    let nh = hard_sum + c;
                    if nh > 21 {
                        hit -= p;
                        dbl += p * (-2.0);
                    } else {
                        let na = usize::from(has_ace || c == 1);
                        hit += p * ev_best_hs[nh][na];
                        dbl += p * (2.0 * ev_stand[nh][na]);
                    }
                }
                ev_hit[hard_sum][ai] = hit;
                ev_double[hard_sum][ai] = dbl;
                ev_best_hs[hard_sum][ai] = stand.max(hit);
            }
        }

        Self {
            ev_best_hs,
            ev_hit,
            ev_stand,
            ev_double,
        }
    }

    #[inline]
    fn ev_two_card(&self, c1: u8, c2: u8, can_double: bool) -> f64 {
        let hs = (c1 + c2) as usize;
        let ai = usize::from(c1 == 1 || c2 == 1);
        let mut best = self.ev_best_hs[hs][ai];
        if can_double {
            best = best.max(self.ev_double[hs][ai]);
        }
        best
    }

    /// Exact infinite-deck multi-hand resplit EV `V(2, max_splits)` for splitting pair `(r, r)`.
    fn ev_split(&self, r: u8, card_p: &[f64; NUM_VALUES], rules: &Rules) -> f64 {
        if rules.max_split_hands < 2 {
            return f64::NEG_INFINITY;
        }

        let is_ace = r == 1;
        let p_r = card_p[val_to_idx(r)];

        let single_hand_ev = |c: u8| -> f64 {
            if is_ace && !rules.hit_split_aces {
                let hs = (1 + c) as usize;
                self.ev_stand[hs][1]
            } else {
                self.ev_two_card(r, c, rules.double_after_split)
            }
        };

        let mut ev_1 = 0.0;
        let mut ev_nonpair_num = 0.0;
        for (idx, &p) in card_p.iter().enumerate() {
            let c = idx_to_val(idx);
            let v = single_hand_ev(c);
            ev_1 += p * v;
            if c != r {
                ev_nonpair_num += p * v;
            }
        }

        if (is_ace && !rules.resplit_aces) || rules.max_split_hands == 2 {
            return 2.0 * ev_1;
        }

        let ev_nonpair = if p_r < 1.0 {
            ev_nonpair_num / (1.0 - p_r)
        } else {
            ev_1
        };
        let ev_pair_nosplit = single_hand_ev(r);
        let max_extra_splits = (rules.max_split_hands - 2) as usize;

        fn resplit_dp(
            hands: usize,
            splits_left: usize,
            p_r: f64,
            ev_1: f64,
            ev_nonpair: f64,
            ev_pair_nosplit: f64,
        ) -> f64 {
            if hands == 0 {
                return 0.0;
            }
            if splits_left == 0 {
                return (hands as f64) * ev_1;
            }
            let no_pair = ev_nonpair
                + resplit_dp(hands - 1, splits_left, p_r, ev_1, ev_nonpair, ev_pair_nosplit);
            let on_pair_keep = ev_pair_nosplit
                + resplit_dp(hands - 1, splits_left, p_r, ev_1, ev_nonpair, ev_pair_nosplit);
            let on_pair_split =
                resplit_dp(hands + 1, splits_left - 1, p_r, ev_1, ev_nonpair, ev_pair_nosplit);
            (1.0 - p_r) * no_pair + p_r * on_pair_keep.max(on_pair_split)
        }

        resplit_dp(2, max_extra_splits, p_r, ev_1, ev_nonpair, ev_pair_nosplit)
    }
}

fn build_cell_decision(
    ev_stand: f64,
    ev_hit: f64,
    ev_double: Option<f64>,
    ev_split: Option<f64>,
    ev_surrender: Option<f64>,
) -> CellDecision {
    let fallback = if ev_stand >= ev_hit {
        Action::Stand
    } else {
        Action::Hit
    };
    let mut best = fallback;
    let mut best_ev = ev_stand.max(ev_hit);

    if let Some(d) = ev_double {
        if d > best_ev {
            best = Action::Double;
            best_ev = d;
        }
    }
    if let Some(p) = ev_split {
        if p > best_ev {
            best = Action::Split;
            best_ev = p;
        }
    }
    if let Some(r) = ev_surrender {
        if r > best_ev {
            best = Action::Surrender;
        }
    }

    // If best is Surrender and Split > max(Stand, Hit), preserve Split as fallback (`Rp`).
    let fallback = if best == Action::Surrender {
        if let Some(p) = ev_split {
            if p > ev_stand.max(ev_hit) {
                Action::Split
            } else {
                fallback
            }
        } else {
            fallback
        }
    } else {
        fallback
    };

    CellDecision {
        best,
        fallback,
        ev_stand,
        ev_hit,
        ev_double,
        ev_split,
        ev_surrender,
    }
}

/// Composition-dependent exception where the optimal action for a specific 2-card hand
/// differs from the Total-Dependent basic strategy table.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompositionException {
    pub card1: u8,
    pub card2: u8,
    pub dealer_upcard: u8,
    pub td_action: Action,
    pub cd_action: Action,
    pub ev_gain_hand: f64,
    pub hand_probability: f64,
}

/// Complete solver output containing the Total-Dependent Basic Strategy table,
/// Composition-Dependent EV comparison, and exact per-cell mistake costs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolveResult {
    pub table: StrategyTable,
    /// Exact Composition-Dependent EV (full multi-card composition awareness for Stand/Hit/Double/Surrender).
    pub cd_ev: f64,
    /// Exact dealer outcome distributions from a fresh shoe for each upcard (`index = val - 1`).
    pub fresh_dealer_outcomes: [DealerOutcomes; NUM_VALUES],
    /// List of 2-card Composition-Dependent exceptions (sorted by weighted EV gain descending).
    pub cd_exceptions: Vec<CompositionException>,
}

/// Solves Blackjack for any `Rules` (`num_decks == 0` for infinite deck, `num_decks >= 1` for finite shoe)
/// using a strictly capped default thread pool (`4` threads).
pub fn solve(rules: &Rules) -> SolveResult {
    solve_with_threads(rules, 4)
}

/// Solves Blackjack for any `Rules`, bounding finite-shoe parallelism via `game_eval::build_capped_pool`.
pub fn solve_with_threads(rules: &Rules, threads: usize) -> SolveResult {
    if rules.num_decks == 0 {
        solve_infinite_deck(rules)
    } else {
        solve_finite_shoe_with_threads(rules, threads)
    }
}

/// Exact infinite-deck stationary DP solver (supports both American Peek and ENHC).
pub fn solve_infinite_deck(rules: &Rules) -> SolveResult {
    let card_p = infinite_deck_probs();
    let mut fresh_dealer_outcomes = [DealerOutcomes::default(); NUM_VALUES];
    let mut dps = Vec::with_capacity(NUM_VALUES);

    for (idx, slot) in fresh_dealer_outcomes.iter_mut().enumerate() {
        let u = idx_to_val(idx);
        let d = dealer_outcomes_infinite(u, rules);
        *slot = d;
        dps.push(PlayerDp::solve(&d, &card_p));
    }

    let empty_cell = build_cell_decision(0.0, 0.0, None, None, None);
    let mut hard = [[empty_cell; NUM_VALUES]; 17];
    let mut soft = [[empty_cell; NUM_VALUES]; 9];
    let mut pair = [[empty_cell; NUM_VALUES]; NUM_VALUES];

    for u_idx in 0..NUM_VALUES {
        let dp = &dps[u_idx];
        let p_nat = fresh_dealer_outcomes[u_idx].p_natural_bj;
        // Under Peek, conditioned on no dealer BJ -> surrender = -0.5.
        // Under ENHC, late surrender loses -1.0 when dealer has natural BJ, else -0.5.
        let surr = if rules.late_surrender {
            Some(-0.5 - 0.5 * p_nat)
        } else {
            None
        };

        for total in 4usize..=20 {
            hard[total - 4][u_idx] = build_cell_decision(
                dp.ev_stand[total][0],
                dp.ev_hit[total][0],
                Some(dp.ev_double[total][0]),
                None,
                surr,
            );
        }
        for total in 12usize..=20 {
            let hs = total - 10;
            soft[total - 12][u_idx] = build_cell_decision(
                dp.ev_stand[hs][1],
                dp.ev_hit[hs][1],
                Some(dp.ev_double[hs][1]),
                None,
                surr,
            );
        }
        for (r_idx, row) in pair.iter_mut().enumerate() {
            let r = idx_to_val(r_idx);
            let hs = (2 * r) as usize;
            let ai = usize::from(r == 1);
            let ev_sp = dp.ev_split(r, &card_p, rules);
            row[u_idx] = build_cell_decision(
                dp.ev_stand[hs][ai],
                dp.ev_hit[hs][ai],
                Some(dp.ev_double[hs][ai]),
                Some(ev_sp),
                surr,
            );
        }
    }

    // Exact overall EV by summing over all (c1, c2, u).
    let mut overall_ev = 0.0;
    for i1 in 0..NUM_VALUES {
        let c1 = idx_to_val(i1);
        for i2 in i1..NUM_VALUES {
            let c2 = idx_to_val(i2);
            let p_hand = if i1 == i2 {
                card_p[i1] * card_p[i2]
            } else {
                2.0 * card_p[i1] * card_p[i2]
            };
            let is_bj = c1 == 1 && c2 == 10;
            for iu in 0..NUM_VALUES {
                let u = idx_to_val(iu);
                let p_deal = p_hand * card_p[iu];
                let p_dbj_raw = if u == 1 {
                    card_p[val_to_idx(10)]
                } else if u == 10 {
                    card_p[val_to_idx(1)]
                } else {
                    0.0
                };

                let ev_deal = if is_bj {
                    // Player natural pushes dealer natural, wins blackjack_payout otherwise.
                    (1.0 - p_dbj_raw) * rules.blackjack_payout
                } else {
                    let play_ev = if c1 == c2 {
                        pair[val_to_idx(c1)][iu].best_ev()
                    } else if c1 == 1 {
                        let total = 11 + c2;
                        soft[(total - 12) as usize][iu].best_ev()
                    } else {
                        let total = c1 + c2;
                        hard[(total - 4) as usize][iu].best_ev()
                    };
                    if rules.dealer_peek {
                        -p_dbj_raw + (1.0 - p_dbj_raw) * play_ev
                    } else {
                        // Under ENHC, `play_ev` already includes `-p_natural_bj * wager` directly.
                        play_ev
                    }
                };
                overall_ev += p_deal * ev_deal;
            }
        }
    }

    let insurance_ev = 3.0 * card_p[val_to_idx(10)] - 1.0;

    let table = StrategyTable {
        rules: *rules,
        hard,
        soft,
        pair,
        overall_ev,
        insurance_ev,
    };

    SolveResult {
        table,
        cd_ev: overall_ev,
        fresh_dealer_outcomes,
        cd_exceptions: Vec::new(),
    }
}

/// Compact node in the per-upcard exact finite-shoe player hand multiset DAG.
#[derive(Clone, Copy)]
struct HandNode {
    hard_sum: u8,
    has_ace: bool,
    /// Index of successor `H + {c}` in `nodes`, or `u32::MAX` if adding `c` busts or has 0 cards left.
    next: [u32; NUM_VALUES],
    /// Exact conditional draw probabilities `P(c | sc_after_H, h != excluded_hole)`.
    draw_p: [f64; NUM_VALUES],
    /// Exact EV of standing from this multiset against `dealer_outcomes_finite(u, sc_after_H, rules)`.
    ev_stand: f64,
}

impl HandNode {
    #[inline]
    fn total(&self) -> u8 {
        if self.has_ace && self.hard_sum <= 11 {
            self.hard_sum + 10
        } else {
            self.hard_sum
        }
    }

    #[inline]
    fn is_soft(&self) -> bool {
        self.has_ace && self.hard_sum <= 11
    }
}

/// Complete exact finite-shoe player hand DAG for a single dealer upcard `u` and shoe `sc_base`.
struct UpcardDag {
    nodes: Vec<HandNode>,
    /// Index of 2-card hand `(c1, c2)` (`1 <= c1 <= c2 <= 10`), or `u32::MAX` if impossible in shoe.
    two_card_id: [[u32; NUM_VALUES]; NUM_VALUES],
    /// Exact CD hit EV, double EV, and best hit/stand EV for every node.
    ev_hit_cd: Vec<f64>,
    ev_double: Vec<f64>,
    ev_best_hs_cd: Vec<f64>,
}

/// Enumerates all player card multisets `counts` with `hard_sum <= 21` and `counts[i] <= max_counts[i]`.
fn enumerate_hand_multisets(
    sc_base: &ShoeCounts,
    forced_min: Option<(usize, u8)>,
) -> Vec<([u8; NUM_VALUES], u8, u8)> {
    let mut result = Vec::with_capacity(3100);
    let mut cur = [0u8; NUM_VALUES];

    fn rec(
        idx: usize,
        hard_sum: u8,
        num_cards: u8,
        sc_base: &ShoeCounts,
        forced_min: Option<(usize, u8)>,
        cur: &mut [u8; NUM_VALUES],
        out: &mut Vec<([u8; NUM_VALUES], u8, u8)>,
    ) {
        if idx == NUM_VALUES {
            if num_cards >= 2 {
                out.push((*cur, hard_sum, num_cards));
            }
            return;
        }
        let val = idx_to_val(idx);
        let min_c = match forced_min {
            Some((fi, mc)) if fi == idx => mc,
            _ => 0,
        };
        let avail = sc_base.counts[idx].min(21) as u8;
        let max_by_sum = (21 - hard_sum) / val;
        let max_c = avail.min(max_by_sum);
        if min_c > max_c {
            return;
        }
        for c in min_c..=max_c {
            cur[idx] = c;
            rec(
                idx + 1,
                hard_sum + c * val,
                num_cards + c,
                sc_base,
                forced_min,
                cur,
                out,
            );
        }
        cur[idx] = 0;
    }

    rec(0, 0, 0, sc_base, forced_min, &mut cur, &mut result);
    // Sort ascending by `hard_sum`, then `num_cards`, so iterating in reverse visits all children first.
    result.sort_unstable_by_key(|&(_, hs, nc)| (hs, nc));
    result
}

impl UpcardDag {
    fn build(
        u: u8,
        sc_base: &ShoeCounts,
        rules: &Rules,
        forced_min: Option<(usize, u8)>,
        dealer_cache: &mut HashMap<[u16; NUM_VALUES], DealerOutcomes>,
    ) -> Self {
        let excluded = peek_excluded_hole(u, rules.dealer_peek);
        let multisets = enumerate_hand_multisets(sc_base, forced_min);
        let n = multisets.len();

        let mut id_map: HashMap<[u8; NUM_VALUES], u32> = HashMap::with_capacity(n * 2);
        for (i, &(counts, _, _)) in multisets.iter().enumerate() {
            id_map.insert(counts, i as u32);
        }

        let mut nodes = Vec::with_capacity(n);
        let mut two_card_id = [[u32::MAX; NUM_VALUES]; NUM_VALUES];

        for (i, &(counts, hard_sum, num_cards)) in multisets.iter().enumerate() {
            let has_ace = counts[0] > 0;
            let is_soft = has_ace && hard_sum <= 11;
            let total = if is_soft { hard_sum + 10 } else { hard_sum };

            // Remaining shoe after removing this hand from `sc_base`.
            let mut sc_rem = *sc_base;
            for (idx, &cnt) in counts.iter().enumerate() {
                let c = cnt as u16;
                if c > 0 {
                    sc_rem.counts[idx] -= c;
                    sc_rem.total -= c as u32;
                }
            }

            // Record 2-card index.
            if num_cards == 2 {
                let mut c1 = None;
                let mut c2 = None;
                for (idx, &cnt) in counts.iter().enumerate() {
                    if cnt == 2 {
                        c1 = Some(idx);
                        c2 = Some(idx);
                        break;
                    } else if cnt == 1 {
                        if c1.is_none() {
                            c1 = Some(idx);
                        } else {
                            c2 = Some(idx);
                        }
                    }
                }
                if let (Some(i1), Some(i2)) = (c1, c2) {
                    two_card_id[i1][i2] = i as u32;
                    two_card_id[i2][i1] = i as u32;
                }
            }

            // Precompute child pointers and exact conditional draw probabilities.
            let mut next = [u32::MAX; NUM_VALUES];
            let mut draw_p = [0.0f64; NUM_VALUES];
            for idx in 0..NUM_VALUES {
                let c = idx_to_val(idx);
                let p = cond_draw_prob(&sc_rem, c, excluded);
                draw_p[idx] = p;
                if p > 0.0 && hard_sum + c <= 21 {
                    let mut child = counts;
                    child[idx] += 1;
                    if let Some(&cid) = id_map.get(&child) {
                        next[idx] = cid;
                    }
                }
            }

            // Standing on 4+ card hands with total <= 11 is strictly dominated by hitting
            // (cannot bust on next card and can never be reached via Double), so skip expensive
            // dealer recursion there.
            let need_stand = num_cards <= 3 || total >= 12;
            let ev_stand = if need_stand {
                let dealer = *dealer_cache
                    .entry(sc_rem.counts)
                    .or_insert_with(|| dealer_outcomes_finite(u, &sc_rem, rules));
                dealer.ev_stand(total)
            } else {
                -1.0
            };

            nodes.push(HandNode {
                hard_sum,
                has_ace,
                next,
                draw_p,
                ev_stand,
            });
        }

        // Exact CD backward induction (reverse order guarantees children are computed first).
        let mut ev_hit_cd = vec![0.0f64; n];
        let mut ev_double = vec![0.0f64; n];
        let mut ev_best_hs_cd = vec![0.0f64; n];

        for i in (0..n).rev() {
            let node = &nodes[i];
            let total = node.total();
            if total == 21 {
                ev_hit_cd[i] = -1.0;
                ev_double[i] = -2.0;
                ev_best_hs_cd[i] = node.ev_stand;
                continue;
            }
            let mut hit = 0.0;
            let mut dbl = 0.0;
            for idx in 0..NUM_VALUES {
                let p = node.draw_p[idx];
                if p == 0.0 {
                    continue;
                }
                let cid = node.next[idx];
                if cid == u32::MAX {
                    hit -= p;
                    dbl += p * (-2.0);
                } else {
                    let cu = cid as usize;
                    hit += p * ev_best_hs_cd[cu];
                    dbl += p * (2.0 * nodes[cu].ev_stand);
                }
            }
            ev_hit_cd[i] = hit;
            ev_double[i] = dbl;
            ev_best_hs_cd[i] = node.ev_stand.max(hit);
        }

        Self {
            nodes,
            two_card_id,
            ev_hit_cd,
            ev_double,
            ev_best_hs_cd,
        }
    }

    /// Evaluates exact finite-shoe Hit EV and Hit/Stand EV when following a fixed
    /// Total-Dependent Hit/Stand policy `stand_hard[total]` / `stand_soft[total]` on 3+ card hands.
    fn eval_td_policy(
        &self,
        stand_hard: &[bool; 22],
        stand_soft: &[bool; 22],
    ) -> (Vec<f64>, Vec<f64>) {
        let n = self.nodes.len();
        let mut ev_hit = vec![0.0f64; n];
        let mut ev_hs = vec![0.0f64; n];

        for i in (0..n).rev() {
            let node = &self.nodes[i];
            let total = node.total();
            if total == 21 {
                ev_hit[i] = -1.0;
                ev_hs[i] = node.ev_stand;
                continue;
            }
            let mut hit = 0.0;
            for idx in 0..NUM_VALUES {
                let p = node.draw_p[idx];
                if p == 0.0 {
                    continue;
                }
                let cid = node.next[idx];
                if cid == u32::MAX {
                    hit -= p;
                } else {
                    hit += p * ev_hs[cid as usize];
                }
            }
            ev_hit[i] = hit;
            let stand = if node.is_soft() {
                stand_soft[total as usize]
            } else {
                stand_hard[total as usize]
            };
            ev_hs[i] = if stand { node.ev_stand } else { hit };
        }

        (ev_hit, ev_hs)
    }
}

/// Fixed Total-Dependent policy parameters used when evaluating split hands.
#[derive(Clone, Copy)]
struct TdSplitPolicy<'a> {
    stand_hard: &'a [bool; 22],
    stand_soft: &'a [bool; 22],
    dbl_hard: &'a [bool; 22],
    dbl_soft: &'a [bool; 22],
    want_resplit: bool,
}

/// Precomputed exact finite-shoe split data for a single pair rank `r` and upcard `u`,
/// indexed by `extra_r = n_r - 1` (number of sibling copies of `r` already removed from shoe).
struct SplitRankData {
    /// For each `extra_r` in `1..max_split_hands`, optional DAG (None if `r == 1 && !hit_split_aces`
    /// or if shoe lacks enough copies of `r`).
    dags: Vec<Option<UpcardDag>>,
    /// Exact stand EVs for 1-card split Ace `(A, c)` when `r == 1 && !hit_split_aces`.
    ace_stand_evs: Vec<Option<[f64; NUM_VALUES]>>,
    /// Exact conditional draw probabilities from `sc_u - (extra_r + 1)*{r}` for the 2nd card of a split hand.
    second_card_p: Vec<[f64; NUM_VALUES]>,
}

impl SplitRankData {
    fn build(
        u: u8,
        r: u8,
        sc_u: &ShoeCounts,
        rules: &Rules,
        dealer_cache: &mut HashMap<[u16; NUM_VALUES], DealerOutcomes>,
    ) -> Self {
        let max_hands = (rules.max_split_hands as usize).max(1);
        let max_extra = if r == 1 && !rules.resplit_aces {
            1.min(max_hands.saturating_sub(1))
        } else {
            max_hands.saturating_sub(1)
        };
        let excluded = peek_excluded_hole(u, rules.dealer_peek);
        let r_idx = val_to_idx(r);

        let mut dags = Vec::with_capacity(max_extra + 1);
        let mut ace_stand_evs = Vec::with_capacity(max_extra + 1);
        let mut second_card_p = Vec::with_capacity(max_extra + 1);
        // Slot 0 unused (we index directly by `extra_r >= 1`).
        dags.push(None);
        ace_stand_evs.push(None);
        second_card_p.push([0.0; NUM_VALUES]);

        for extra_r in 1..=max_extra {
            // Need at least `extra_r + 1` copies of `r` in `sc_u` (the 1 in this hand + `extra_r` siblings).
            if (sc_u.counts[r_idx] as usize) < extra_r + 1 {
                dags.push(None);
                ace_stand_evs.push(None);
                second_card_p.push([0.0; NUM_VALUES]);
                continue;
            }

            // Shoe after removing `extra_r` sibling copies of `r`.
            let mut sc_sibling = *sc_u;
            sc_sibling.counts[r_idx] -= extra_r as u16;
            sc_sibling.total -= extra_r as u32;

            // Shoe after removing ALL `extra_r + 1` copies of `r` currently on the table (for drawing 2nd card).
            let mut sc_after_nr = sc_sibling;
            sc_after_nr.remove(r);

            let mut p2 = [0.0f64; NUM_VALUES];
            for (idx, slot) in p2.iter_mut().enumerate() {
                *slot = cond_draw_prob(&sc_after_nr, idx_to_val(idx), excluded);
            }
            second_card_p.push(p2);

            if r == 1 && !rules.hit_split_aces {
                let mut evs = [0.0f64; NUM_VALUES];
                for idx in 0..NUM_VALUES {
                    if p2[idx] == 0.0 {
                        continue;
                    }
                    let c = idx_to_val(idx);
                    let mut sc_rem = sc_after_nr;
                    sc_rem.remove(c);
                    let dealer = *dealer_cache
                        .entry(sc_rem.counts)
                        .or_insert_with(|| dealer_outcomes_finite(u, &sc_rem, rules));
                    let total = 11 + c; // A + c: soft 12..=21
                    evs[idx] = dealer.ev_stand(total);
                }
                dags.push(None);
                ace_stand_evs.push(Some(evs));
            } else {
                // Build exact DAG for hands containing at least one `r`, with `extra_r` siblings removed.
                let dag = UpcardDag::build(u, &sc_sibling, rules, Some((r_idx, 1)), dealer_cache);
                dags.push(Some(dag));
                ace_stand_evs.push(None);
            }
        }

        Self {
            dags,
            ace_stand_evs,
            second_card_p,
        }
    }

    /// Evaluates multi-hand split EV `V(2, max_extra_splits, n_r = 2)` using either CD
    /// (`td_policy = None`) or a fixed TD strategy (`td_policy = Some(...)`).
    fn eval_split(&self, r: u8, rules: &Rules, td_policy: Option<TdSplitPolicy<'_>>) -> f64 {
        if rules.max_split_hands < 2 {
            return f64::NEG_INFINITY;
        }
        let r_idx = val_to_idx(r);
        let is_ace = r == 1;
        let max_extra = if is_ace && !rules.resplit_aces {
            1.min((rules.max_split_hands - 1) as usize)
        } else {
            (rules.max_split_hands - 1) as usize
        };

        // Precompute per `extra_r` in `1..=max_extra`: `(ev_1, ev_nonpair, ev_pair_nosplit, p_r)`.
        let mut ev_1 = vec![0.0f64; max_extra + 1];
        let mut ev_nonpair = vec![0.0f64; max_extra + 1];
        let mut ev_pair_nosplit = vec![0.0f64; max_extra + 1];
        let mut p_r_arr = vec![0.0f64; max_extra + 1];

        for extra_r in 1..=max_extra {
            if extra_r >= self.second_card_p.len() {
                break;
            }
            let p2 = &self.second_card_p[extra_r];
            let p_r = p2[r_idx];
            p_r_arr[extra_r] = p_r;

            let single_ev: [f64; NUM_VALUES] = if is_ace && !rules.hit_split_aces {
                let Some(evs) = self.ace_stand_evs[extra_r] else {
                    continue;
                };
                evs
            } else {
                let Some(ref dag) = self.dags[extra_r] else {
                    continue;
                };
                let td_eval = td_policy.map(|tp| dag.eval_td_policy(tp.stand_hard, tp.stand_soft));
                let mut evs = [0.0f64; NUM_VALUES];
                for idx in 0..NUM_VALUES {
                    if p2[idx] == 0.0 {
                        continue;
                    }
                    let id = dag.two_card_id[r_idx][idx];
                    if id == u32::MAX {
                        continue;
                    }
                    let iu = id as usize;
                    let node = &dag.nodes[iu];
                    let total = node.total();
                    let ev = if let Some(tp) = td_policy {
                        let (_, ref td_hs_vec) = td_eval.as_ref().unwrap();
                        let want_dbl = if node.is_soft() {
                            tp.dbl_soft[total as usize]
                        } else {
                            tp.dbl_hard[total as usize]
                        };
                        if rules.double_after_split && want_dbl {
                            dag.ev_double[iu]
                        } else {
                            td_hs_vec[iu]
                        }
                    } else {
                        let mut best = dag.ev_best_hs_cd[iu];
                        if rules.double_after_split {
                            best = best.max(dag.ev_double[iu]);
                        }
                        best
                    };
                    evs[idx] = ev;
                }
                evs
            };

            let mut e1 = 0.0;
            let mut e_np_num = 0.0;
            for idx in 0..NUM_VALUES {
                let p = p2[idx];
                if p == 0.0 {
                    continue;
                }
                e1 += p * single_ev[idx];
                if idx != r_idx {
                    e_np_num += p * single_ev[idx];
                }
            }
            ev_1[extra_r] = e1;
            ev_nonpair[extra_r] = if p_r < 1.0 - 1e-15 {
                e_np_num / (1.0 - p_r)
            } else {
                e1
            };
            ev_pair_nosplit[extra_r] = single_ev[r_idx];
        }

        if (is_ace && !rules.resplit_aces) || rules.max_split_hands == 2 {
            return 2.0 * ev_1[1];
        }

        let force_resplit_policy = td_policy.map(|tp| tp.want_resplit);
        let max_extra_splits = (rules.max_split_hands - 2) as usize;

        #[allow(clippy::too_many_arguments)]
        fn resplit_dp(
            hands: usize,
            splits_left: usize,
            n_r: usize,
            max_extra: usize,
            p_r_arr: &[f64],
            ev_1: &[f64],
            ev_nonpair: &[f64],
            ev_pair_nosplit: &[f64],
            force_resplit_policy: Option<bool>,
        ) -> f64 {
            if hands == 0 {
                return 0.0;
            }
            let extra_r = (n_r - 1).min(max_extra);
            if splits_left == 0 {
                return (hands as f64) * ev_1[extra_r];
            }
            let p_r = p_r_arr[extra_r];
            if p_r <= 0.0 {
                return (hands as f64) * ev_1[extra_r];
            }
            let no_pair = ev_nonpair[extra_r]
                + resplit_dp(
                    hands - 1,
                    splits_left,
                    n_r,
                    max_extra,
                    p_r_arr,
                    ev_1,
                    ev_nonpair,
                    ev_pair_nosplit,
                    force_resplit_policy,
                );
            // If we draw `r`, total `r` cards on the table increases to `n_r + 1`.
            let on_pair_keep = ev_pair_nosplit[extra_r]
                + resplit_dp(
                    hands - 1,
                    splits_left,
                    (n_r + 1).min(max_extra + 1),
                    max_extra,
                    p_r_arr,
                    ev_1,
                    ev_nonpair,
                    ev_pair_nosplit,
                    force_resplit_policy,
                );
            let on_pair_split = resplit_dp(
                hands + 1,
                splits_left - 1,
                (n_r + 1).min(max_extra + 1),
                max_extra,
                p_r_arr,
                ev_1,
                ev_nonpair,
                ev_pair_nosplit,
                force_resplit_policy,
            );
            let on_pair = match force_resplit_policy {
                Some(true) => on_pair_split,
                Some(false) => on_pair_keep,
                None => on_pair_keep.max(on_pair_split),
            };
            (1.0 - p_r) * no_pair + p_r * on_pair
        }

        resplit_dp(
            2,
            max_extra_splits,
            2,
            max_extra,
            &p_r_arr,
            &ev_1,
            &ev_nonpair,
            &ev_pair_nosplit,
            force_resplit_policy,
        )
    }
}

/// Weighted accumulator for aggregating per-composition EVs into Total-Dependent cells.
#[derive(Clone, Copy, Default)]
struct CellAccum {
    weight: f64,
    stand: f64,
    hit: f64,
    double: f64,
    split: f64,
    surrender: f64,
    has_split: bool,
    has_surrender: bool,
}

impl CellAccum {
    fn add(
        &mut self,
        w: f64,
        stand: f64,
        hit: f64,
        double: f64,
        split: Option<f64>,
        surrender: Option<f64>,
    ) {
        self.weight += w;
        self.stand += w * stand;
        self.hit += w * hit;
        self.double += w * double;
        if let Some(sp) = split {
            self.split += w * sp;
            self.has_split = true;
        }
        if let Some(sr) = surrender {
            self.surrender += w * sr;
            self.has_surrender = true;
        }
    }

    fn finalize(&self) -> CellDecision {
        if self.weight <= 0.0 {
            return build_cell_decision(0.0, 0.0, None, None, None);
        }
        let inv = 1.0 / self.weight;
        let ev_s = self.stand * inv;
        let ev_h = self.hit * inv;
        let ev_d = self.double * inv;
        let ev_p = if self.has_split {
            Some(self.split * inv)
        } else {
            None
        };
        let ev_r = if self.has_surrender {
            Some(self.surrender * inv)
        } else {
            None
        };
        build_cell_decision(ev_s, ev_h, Some(ev_d), ev_p, ev_r)
    }
}

/// Per-upcard complete exact finite-shoe evaluation result.
struct UpcardSolveData {
    u: u8,
    fresh_dealer: DealerOutcomes,
    hard_col: [CellDecision; 17],
    soft_col: [CellDecision; 9],
    pair_col: [CellDecision; NUM_VALUES],
    td_ev_contrib: f64,
    cd_ev_contrib: f64,
    cd_exceptions: Vec<CompositionException>,
}

/// Exact finite-shoe combinatorial DP solver (`num_decks >= 1`), using a default 4-thread capped pool.
pub fn solve_finite_shoe(rules: &Rules) -> SolveResult {
    solve_finite_shoe_with_threads(rules, 4)
}

/// Exact finite-shoe combinatorial DP solver (`num_decks >= 1`), parallelized across the 10 dealer
/// upcards inside a strictly capped Rayon pool (`game_eval::build_capped_pool`).
pub fn solve_finite_shoe_with_threads(rules: &Rules, threads: usize) -> SolveResult {
    assert!(
        rules.num_decks >= 1,
        "solve_finite_shoe requires num_decks >= 1"
    );
    let base_shoe = ShoeCounts::from_decks(rules.num_decks);
    let pool = build_capped_pool(threads).expect("build capped rayon pool");

    let upcard_results: Vec<UpcardSolveData> = pool.install(|| {
        (1u8..=10)
            .into_par_iter()
            .map(|u| solve_single_upcard(u, &base_shoe, rules))
            .collect()
    });

    let empty_cell = build_cell_decision(0.0, 0.0, None, None, None);
    let mut hard = [[empty_cell; NUM_VALUES]; 17];
    let mut soft = [[empty_cell; NUM_VALUES]; 9];
    let mut pair = [[empty_cell; NUM_VALUES]; NUM_VALUES];
    let mut fresh_dealer_outcomes = [DealerOutcomes::default(); NUM_VALUES];

    let mut td_ev = 0.0;
    let mut cd_ev = 0.0;
    let mut cd_exceptions = Vec::new();

    for res in upcard_results {
        let u_idx = val_to_idx(res.u);
        fresh_dealer_outcomes[u_idx] = res.fresh_dealer;
        for (row, &cell) in hard.iter_mut().zip(&res.hard_col) {
            row[u_idx] = cell;
        }
        for (row, &cell) in soft.iter_mut().zip(&res.soft_col) {
            row[u_idx] = cell;
        }
        for (row, &cell) in pair.iter_mut().zip(&res.pair_col) {
            row[u_idx] = cell;
        }
        td_ev += res.td_ev_contrib;
        cd_ev += res.cd_ev_contrib;
        cd_exceptions.extend(res.cd_exceptions);
    }

    cd_exceptions.sort_by(|a, b| {
        (b.ev_gain_hand * b.hand_probability)
            .partial_cmp(&(a.ev_gain_hand * a.hand_probability))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Exact finite-shoe Insurance EV when dealer shows Ace.
    let mut after_ace = base_shoe;
    after_ace.remove(1);
    let p_hole_ten = after_ace.prob(10);
    let insurance_ev = 3.0 * p_hole_ten - 1.0;

    let table = StrategyTable {
        rules: *rules,
        hard,
        soft,
        pair,
        overall_ev: td_ev,
        insurance_ev,
    };

    SolveResult {
        table,
        cd_ev,
        fresh_dealer_outcomes,
        cd_exceptions,
    }
}

fn solve_single_upcard(u: u8, base_shoe: &ShoeCounts, rules: &Rules) -> UpcardSolveData {
    let mut sc_u = *base_shoe;
    let p_u = sc_u.prob(u);
    sc_u.remove(u);

    let mut dealer_cache: HashMap<[u16; NUM_VALUES], DealerOutcomes> = HashMap::with_capacity(8192);
    let fresh_dealer = *dealer_cache
        .entry(sc_u.counts)
        .or_insert_with(|| dealer_outcomes_finite(u, &sc_u, rules));

    // Build exact finite-shoe player multiset DAG for all 2+ card hands.
    let main_dag = UpcardDag::build(u, &sc_u, rules, None, &mut dealer_cache);

    // Build exact finite-shoe split DAGs for each pair rank `r = 1..=10`.
    let mut split_data = Vec::with_capacity(NUM_VALUES);
    for r in 1u8..=10 {
        split_data.push(SplitRankData::build(u, r, &sc_u, rules, &mut dealer_cache));
    }

    // Collect deal probabilities and exact `p_dbj` for all 55 unordered 2-card player hands `(c1, c2)`.
    struct DealInfo {
        c1: u8,
        c2: u8,
        p_deal: f64,
        p_dbj_raw: f64,
        node_id: u32,
        surrender_ev: Option<f64>,
    }

    let mut deals = Vec::with_capacity(55);
    for c1 in 1u8..=10 {
        for c2 in c1..=10 {
            let mut sc = sc_u;
            let p1 = sc.prob(c1);
            if p1 == 0.0 {
                continue;
            }
            sc.remove(c1);
            let p2 = sc.prob(c2);
            if p2 == 0.0 {
                continue;
            }
            sc.remove(c2);

            let mult = if c1 == c2 { 1.0 } else { 2.0 };
            let p_deal = p_u * mult * p1 * p2;
            let p_dbj_raw = if u == 1 {
                sc.prob(10)
            } else if u == 10 {
                sc.prob(1)
            } else {
                0.0
            };
            let node_id = main_dag.two_card_id[val_to_idx(c1)][val_to_idx(c2)];
            let surrender_ev = if rules.late_surrender {
                if rules.dealer_peek {
                    Some(-0.5)
                } else {
                    Some(-0.5 - 0.5 * p_dbj_raw)
                }
            } else {
                None
            };

            deals.push(DealInfo {
                c1,
                c2,
                p_deal,
                p_dbj_raw,
                node_id,
                surrender_ev,
            });
        }
    }

    // Helper: aggregate deals into TD hard/soft/pair cells given per-node Hit EV and per-rank Split EV.
    let aggregate_td = |hit_vec: &[f64], split_evs: &[f64; NUM_VALUES]| {
        let mut hard_acc = [CellAccum::default(); 17];
        let mut soft_acc = [CellAccum::default(); 9];
        let mut pair_acc = [CellAccum::default(); NUM_VALUES];

        for d in &deals {
            if d.c1 == 1 && d.c2 == 10 {
                continue;
            }
            let iu = d.node_id as usize;
            let ev_s = main_dag.nodes[iu].ev_stand;
            let ev_h = hit_vec[iu];
            let ev_d = main_dag.ev_double[iu];
            let w = if rules.dealer_peek {
                d.p_deal * (1.0 - d.p_dbj_raw)
            } else {
                d.p_deal
            };

            if d.c1 == d.c2 {
                let r_idx = val_to_idx(d.c1);
                pair_acc[r_idx].add(w, ev_s, ev_h, ev_d, Some(split_evs[r_idx]), d.surrender_ev);
                // Only populate soft[12] (A,A), hard[4] (2,2), and hard[20] (T,T) from pairs,
                // because those three totals have no non-pair 2-card hands.
                if d.c1 == 1 {
                    soft_acc[0].add(w, ev_s, ev_h, ev_d, None, d.surrender_ev);
                } else if d.c1 == 2 {
                    hard_acc[0].add(w, ev_s, ev_h, ev_d, None, d.surrender_ev);
                } else if d.c1 == 10 {
                    hard_acc[16].add(w, ev_s, ev_h, ev_d, None, d.surrender_ev);
                }
            } else if d.c1 == 1 {
                let total = (11 + d.c2) as usize;
                soft_acc[total - 12].add(w, ev_s, ev_h, ev_d, None, d.surrender_ev);
            } else {
                let total = (d.c1 + d.c2) as usize;
                hard_acc[total - 4].add(w, ev_s, ev_h, ev_d, None, d.surrender_ev);
            }
        }

        let empty_cell = build_cell_decision(0.0, 0.0, None, None, None);
        let mut hard_col = [empty_cell; 17];
        let mut soft_col = [empty_cell; 9];
        let mut pair_col = [empty_cell; NUM_VALUES];
        for i in 0..17 {
            hard_col[i] = hard_acc[i].finalize();
        }
        for i in 0..9 {
            soft_col[i] = soft_acc[i].finalize();
        }
        for i in 0..NUM_VALUES {
            pair_col[i] = pair_acc[i].finalize();
        }
        (hard_col, soft_col, pair_col)
    };

    // Pass 1: exact CD split EVs -> initial TD strategy.
    let mut split_cd = [0.0f64; NUM_VALUES];
    for r in 1u8..=10 {
        split_cd[val_to_idx(r)] = split_data[val_to_idx(r)].eval_split(r, rules, None);
    }
    let (mut hard_col, mut soft_col, mut pair_col) = aggregate_td(&main_dag.ev_hit_cd, &split_cd);

    // Pass 2+: exact TD policy iteration (evaluate exact finite-shoe EV of the TD policy itself,
    // including 3+ card Hit/Stand and post-split TD play, until fixed point — typically 1–2 passes).
    let mut td_hit_vec = main_dag.ev_hit_cd.clone();
    let mut split_td = split_cd;
    for _ in 0..4 {
        let mut stand_hard = [false; 22];
        let mut stand_soft = [false; 22];
        let mut dbl_hard = [false; 22];
        let mut dbl_soft = [false; 22];
        stand_hard[21] = true;
        stand_soft[21] = true;

        for total in 4usize..=20 {
            let cell = hard_col[total - 4];
            stand_hard[total] = cell.ev_stand >= cell.ev_hit;
            dbl_hard[total] = cell.best_legal_action(true, false, false) == Action::Double;
        }
        for total in 12usize..=20 {
            let cell = soft_col[total - 12];
            stand_soft[total] = cell.ev_stand >= cell.ev_hit;
            dbl_soft[total] = cell.best_legal_action(true, false, false) == Action::Double;
        }

        let (new_hit, _) = main_dag.eval_td_policy(&stand_hard, &stand_soft);
        let mut new_split = [0.0f64; NUM_VALUES];
        for r in 1u8..=10 {
            let r_idx = val_to_idx(r);
            let want_resplit =
                pair_col[r_idx].best_legal_action(rules.double_after_split, true, false)
                    == Action::Split;
            new_split[r_idx] = split_data[r_idx].eval_split(
                r,
                rules,
                Some(TdSplitPolicy {
                    stand_hard: &stand_hard,
                    stand_soft: &stand_soft,
                    dbl_hard: &dbl_hard,
                    dbl_soft: &dbl_soft,
                    want_resplit,
                }),
            );
        }

        let (nh, ns, np) = aggregate_td(&new_hit, &new_split);
        let changed = (0..17).any(|i| nh[i].best != hard_col[i].best || nh[i].fallback != hard_col[i].fallback)
            || (0..9).any(|i| ns[i].best != soft_col[i].best || ns[i].fallback != soft_col[i].fallback)
            || (0..NUM_VALUES).any(|i| np[i].best != pair_col[i].best || np[i].fallback != pair_col[i].fallback);

        td_hit_vec = new_hit;
        split_td = new_split;
        hard_col = nh;
        soft_col = ns;
        pair_col = np;

        if !changed {
            break;
        }
    }

    // Compute exact TD and CD EV contributions plus 2-card CD exceptions.
    let mut td_ev_contrib = 0.0;
    let mut cd_ev_contrib = 0.0;
    let mut cd_exceptions = Vec::new();

    for d in &deals {
        if d.c1 == 1 && d.c2 == 10 {
            let v = (1.0 - d.p_dbj_raw) * rules.blackjack_payout;
            td_ev_contrib += d.p_deal * v;
            cd_ev_contrib += d.p_deal * v;
            continue;
        }

        let iu = d.node_id as usize;
        let ev_s = main_dag.nodes[iu].ev_stand;
        let ev_d = main_dag.ev_double[iu];
        let is_pair = d.c1 == d.c2;

        let cd_cell = build_cell_decision(
            ev_s,
            main_dag.ev_hit_cd[iu],
            Some(ev_d),
            is_pair.then(|| split_cd[val_to_idx(d.c1)]),
            d.surrender_ev,
        );
        let td_eval_cell = build_cell_decision(
            ev_s,
            td_hit_vec[iu],
            Some(ev_d),
            is_pair.then(|| split_td[val_to_idx(d.c1)]),
            d.surrender_ev,
        );
        let td_cell = if is_pair {
            pair_col[val_to_idx(d.c1)]
        } else if d.c1 == 1 {
            soft_col[(11 + d.c2 - 12) as usize]
        } else {
            hard_col[(d.c1 + d.c2 - 4) as usize]
        };

        let cd_play_ev = cd_cell.best_ev();
        let td_play_ev = td_eval_cell.ev_for_action(td_cell.best);

        if rules.dealer_peek {
            cd_ev_contrib += d.p_deal * (-d.p_dbj_raw + (1.0 - d.p_dbj_raw) * cd_play_ev);
            td_ev_contrib += d.p_deal * (-d.p_dbj_raw + (1.0 - d.p_dbj_raw) * td_play_ev);
        } else {
            cd_ev_contrib += d.p_deal * cd_play_ev;
            td_ev_contrib += d.p_deal * td_play_ev;
        }

        if cd_cell.best != td_cell.best && (cd_play_ev - td_play_ev) > 1e-6 {
            let prob = if rules.dealer_peek {
                d.p_deal * (1.0 - d.p_dbj_raw)
            } else {
                d.p_deal
            };
            cd_exceptions.push(CompositionException {
                card1: d.c1,
                card2: d.c2,
                dealer_upcard: u,
                td_action: td_cell.best,
                cd_action: cd_cell.best,
                ev_gain_hand: cd_play_ev - td_play_ev,
                hand_probability: prob,
            });
        }
    }

    UpcardSolveData {
        u,
        fresh_dealer,
        hard_col,
        soft_col,
        pair_col,
        td_ev_contrib,
        cd_ev_contrib,
        cd_exceptions,
    }
}

/// Difference in a single strategy cell between a variant ruleset and the baseline ruleset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategyDiffCell {
    pub hand_label: String,
    pub dealer_upcard: u8,
    pub base_code: String,
    pub variant_code: String,
}

/// Summary comparing a variant ruleset against the standard baseline ruleset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VariantComparison {
    pub name: String,
    pub rules_label: String,
    pub baseline_ev: f64,
    pub variant_ev: f64,
    pub ev_delta: f64,
    pub diffs: Vec<StrategyDiffCell>,
}

/// Compares `variant` against `baseline` and returns exact EV delta and every changed chart cell.
pub fn diff_strategies(
    name: impl Into<String>,
    baseline: &StrategyTable,
    variant: &StrategyTable,
) -> VariantComparison {
    let mut diffs = Vec::new();

    for total in 5u8..=20 {
        for &u in &UPCARD_DISPLAY_ORDER {
            let b = baseline.hard[(total - 4) as usize][val_to_idx(u)].code();
            let v = variant.hard[(total - 4) as usize][val_to_idx(u)].code();
            if b != v {
                diffs.push(StrategyDiffCell {
                    hand_label: format!("Hard {}", total),
                    dealer_upcard: u,
                    base_code: b.to_string(),
                    variant_code: v.to_string(),
                });
            }
        }
    }

    for total in 13u8..=20 {
        for &u in &UPCARD_DISPLAY_ORDER {
            let b = baseline.soft[(total - 12) as usize][val_to_idx(u)].code();
            let v = variant.soft[(total - 12) as usize][val_to_idx(u)].code();
            if b != v {
                diffs.push(StrategyDiffCell {
                    hand_label: format!("Soft A,{}", total - 11),
                    dealer_upcard: u,
                    base_code: b.to_string(),
                    variant_code: v.to_string(),
                });
            }
        }
    }

    for r in 1u8..=10 {
        for &u in &UPCARD_DISPLAY_ORDER {
            let b = baseline.pair[val_to_idx(r)][val_to_idx(u)].code();
            let v = variant.pair[val_to_idx(r)][val_to_idx(u)].code();
            if b != v {
                let lbl = val_label(r);
                diffs.push(StrategyDiffCell {
                    hand_label: format!("Pair {},{}", lbl, lbl),
                    dealer_upcard: u,
                    base_code: b.to_string(),
                    variant_code: v.to_string(),
                });
            }
        }
    }

    VariantComparison {
        name: name.into(),
        rules_label: variant.rules.short_label(),
        baseline_ev: baseline.overall_ev,
        variant_ev: variant.overall_ev,
        ev_delta: variant.overall_ev - baseline.overall_ev,
        diffs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dealer_outcomes_sum_to_one_infinite_and_finite_peek_and_enhc() {
        let s17 = Rules::standard_6d();
        let h17 = s17.with_h17();
        let enhc = s17.with_enhc();
        let base_shoe = ShoeCounts::from_decks(6);

        for u in 1u8..=10 {
            for rules in [&s17, &h17, &enhc] {
                let inf = dealer_outcomes_infinite(u, rules);
                assert!((inf.sum() - 1.0).abs() < 1e-12);

                let mut sc = base_shoe;
                sc.remove(u);
                let fin = dealer_outcomes_finite(u, &sc, rules);
                assert!((fin.sum() - 1.0).abs() < 1e-12);
                if rules.dealer_peek {
                    assert_eq!(fin.p_natural_bj, 0.0);
                    assert_eq!(inf.p_natural_bj, 0.0);
                } else if u == 1 {
                    assert!((fin.p_natural_bj - 96.0 / 311.0).abs() < 1e-12);
                    assert!((inf.p_natural_bj - 4.0 / 13.0).abs() < 1e-12);
                } else if u == 10 {
                    assert!((fin.p_natural_bj - 24.0 / 311.0).abs() < 1e-12);
                    assert!((inf.p_natural_bj - 1.0 / 13.0).abs() < 1e-12);
                } else {
                    assert_eq!(fin.p_natural_bj, 0.0);
                }
            }
        }
    }

    #[test]
    fn cond_draw_prob_sums_to_one_under_peek() {
        let mut sc = ShoeCounts::from_decks(1);
        sc.remove(1);
        for excluded in [None, Some(10), Some(1)] {
            let sum: f64 = (1u8..=10).map(|c| cond_draw_prob(&sc, c, excluded)).sum();
            assert!((sum - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn standard_6d_1d_and_infinite_deck_known_benchmarks() {
        let inf = solve(&Rules::standard_6d().with_decks(0));
        let d6 = solve(&Rules::standard_6d());
        let d1 = solve(&Rules::standard_6d().with_decks(1));
        let d8 = solve(&Rules::standard_6d().with_decks(8));

        // Exact fresh-shoe benchmarks:
        // - 6D S17 DAS 3:2 peek no-surrender: ~ -0.405%
        // - 1D S17 DAS 3:2 peek no-surrender: ~ +0.140% (CD ~ +0.18%)
        // - Infinite deck S17 DAS 3:2 peek:   ~ -0.512%
        assert!(
            (d6.table.overall_ev - (-0.00405)).abs() < 0.0003,
            "unexpected 6D EV: {}",
            d6.table.overall_ev
        );
        assert!(
            (d1.table.overall_ev - 0.0014).abs() < 0.0003,
            "unexpected 1D EV: {}",
            d1.table.overall_ev
        );
        assert!(
            d1.cd_ev > d1.table.overall_ev,
            "1D CD EV ({}) should exceed TD EV ({})",
            d1.cd_ev,
            d1.table.overall_ev
        );
        assert!(
            (inf.table.overall_ev - (-0.00512)).abs() < 0.0003,
            "unexpected InfD EV: {}",
            inf.table.overall_ev
        );
        assert!(
            d1.table.overall_ev > d6.table.overall_ev && d6.table.overall_ev > d8.table.overall_ev
        );
        assert!(d8.table.overall_ev > inf.table.overall_ev);

        // Insurance EV exact formulas: -23/311 for 6D, -1/13 for InfD.
        assert!((d6.table.insurance_ev - (-23.0 / 311.0)).abs() < 1e-12);
        assert!((inf.table.insurance_ev - (-1.0 / 13.0)).abs() < 1e-12);

        // Key canonical 6D S17 DAS basic strategy cells:
        assert_eq!(d6.table.hard[16 - 4][val_to_idx(10)].best, Action::Hit);
        assert_eq!(d6.table.hard[12 - 4][val_to_idx(4)].best, Action::Stand);
        assert_eq!(d6.table.hard[12 - 4][val_to_idx(3)].best, Action::Hit);
        assert_eq!(d6.table.hard[11 - 4][val_to_idx(1)].best, Action::Hit);
        assert_eq!(d6.table.pair[val_to_idx(8)][val_to_idx(10)].best, Action::Split);
        assert_eq!(d6.table.pair[val_to_idx(1)][val_to_idx(1)].best, Action::Split);
        assert_eq!(d6.table.pair[val_to_idx(10)][val_to_idx(6)].best, Action::Stand);

        // 1D S17 DAS canonical pair exception: 7,7 vs T is Stand while Hard 14 vs T is Hit.
        assert_eq!(d1.table.pair[val_to_idx(7)][val_to_idx(10)].best, Action::Stand);
        assert_eq!(d1.table.hard[14 - 4][val_to_idx(10)].best, Action::Hit);
    }

    #[test]
    fn h17_late_surrender_enhc_and_6to5_ev_shifts_match_theory() {
        let base = solve(&Rules::standard_6d());
        let h17 = solve(&Rules::standard_6d().with_h17());
        let ls = solve(&Rules::standard_6d().with_late_surrender());
        let bj65 = solve(&Rules::standard_6d().with_6to5());
        let ndas = solve(&Rules::standard_6d().with_no_das());
        let enhc = solve(&Rules::standard_6d().with_enhc());

        let dh17 = h17.table.overall_ev - base.table.overall_ev;
        assert!((-0.0026..-0.0018).contains(&dh17), "H17 delta: {dh17}");

        let dls = ls.table.overall_ev - base.table.overall_ev;
        assert!((0.0005..0.0010).contains(&dls), "LS delta: {dls}");

        let d65 = bj65.table.overall_ev - base.table.overall_ev;
        assert!((-0.0145..-0.0135).contains(&d65), "6:5 delta: {d65}");

        let dndas = ndas.table.overall_ev - base.table.overall_ev;
        assert!((-0.0017..-0.0011).contains(&dndas), "NDAS delta: {dndas}");

        // ENHC hurts player by ~0.11% on 6D S17 DAS and flips 11 vs T & 8,8 vs T/A & A,A vs A.
        let denhc = enhc.table.overall_ev - base.table.overall_ev;
        assert!((-0.0014..-0.0008).contains(&denhc), "ENHC delta: {denhc}");
        assert_eq!(enhc.table.hard[11 - 4][val_to_idx(10)].best, Action::Hit);
        assert_eq!(enhc.table.pair[val_to_idx(8)][val_to_idx(10)].best, Action::Hit);
        assert_eq!(enhc.table.pair[val_to_idx(1)][val_to_idx(1)].best, Action::Hit);
    }
}
