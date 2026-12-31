//! Exact Dynamic Programming & Finite-Shoe Combinatorial Solvers for Blackjack.
//!
//! Supports both:
//! - Exact stationary infinite-deck DP (`num_decks == 0`)
//! - Exact finite-shoe combinatorial DP (`num_decks >= 1`), with exact finite-shoe dealer
//!   outcome probabilities, Total-Dependent (TD) Basic Strategy extraction, Composition-Dependent
//!   (CD) exception detection, and rule-variant strategy diffing.

#![forbid(unsafe_code)]

use bj_core::{
    idx_to_val, val_label, val_to_idx, Action, CellDecision, Rules, ShoeCounts, StrategyTable,
    NUM_VALUES, UPCARD_DISPLAY_ORDER,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Exact dealer terminal outcome probabilities conditioned on NO dealer natural blackjack:
/// `[P(17), P(18), P(19), P(20), P(21), P(bust)]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DealerOutcomes {
    pub probs: [f64; 6],
}

impl DealerOutcomes {
    #[inline]
    pub fn p_bust(&self) -> f64 {
        self.probs[5]
    }

    #[inline]
    pub fn sum(&self) -> f64 {
        self.probs.iter().sum()
    }

    /// Exact EV of standing with `player_total` (`<= 21`) against this dealer distribution.
    #[inline]
    pub fn ev_stand(&self, player_total: u8) -> f64 {
        if player_total > 21 {
            return -1.0;
        }
        let mut ev = self.probs[5]; // dealer busts -> player wins +1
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

/// Computes exact dealer terminal probabilities under infinite-deck stationary draws,
/// conditioned on NO dealer natural blackjack if `rules.dealer_peek` is true.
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

    // Condition on hole card (excluding natural BJ when dealer peeks).
    let mut norm = 0.0;
    let mut out = [0.0f64; 6];
    for (idx, &p) in card_p.iter().enumerate() {
        let hole = idx_to_val(idx);
        if rules.dealer_peek && ((upcard == 1 && hole == 10) || (upcard == 10 && hole == 1)) {
            continue;
        }
        norm += p;
        let nh = (upcard + hole) as usize;
        let na = usize::from(upcard == 1 || hole == 1);
        for k in 0..6 {
            out[k] += p * dp[nh][na][k];
        }
    }
    for v in &mut out {
        *v /= norm;
    }
    DealerOutcomes { probs: out }
}

/// Computes exact finite-shoe dealer terminal outcome probabilities given `counts`
/// (which must ALREADY have `upcard` and the player's dealt cards removed),
/// conditioned on NO dealer natural blackjack when `rules.dealer_peek` is true.
pub fn dealer_outcomes_finite(
    upcard: u8,
    counts: &ShoeCounts,
    rules: &Rules,
) -> DealerOutcomes {
    let mut sc = *counts;
    let mut out = [0.0f64; 6];

    // Total legal non-BJ hole cards.
    let mut non_bj_total = sc.total;
    if rules.dealer_peek {
        if upcard == 1 {
            non_bj_total -= sc.count(10) as u32;
        } else if upcard == 10 {
            non_bj_total -= sc.count(1) as u32;
        }
    }
    if non_bj_total == 0 {
        return DealerOutcomes { probs: out };
    }

    let inv_non_bj = 1.0 / (non_bj_total as f64);
    for idx in 0..NUM_VALUES {
        let hole = idx_to_val(idx);
        if rules.dealer_peek && ((upcard == 1 && hole == 10) || (upcard == 10 && hole == 1)) {
            continue;
        }
        let cnt = sc.counts[idx];
        if cnt == 0 {
            continue;
        }
        let p_hole = (cnt as f64) * inv_non_bj;
        sc.remove(hole);
        dealer_recurse(
            upcard + hole,
            upcard == 1 || hole == 1,
            &mut sc,
            p_hole,
            rules.dealer_hits_soft_17,
            &mut out,
        );
        sc.add(hole);
    }

    DealerOutcomes { probs: out }
}

fn dealer_recurse(
    hard_sum: u8,
    has_ace: bool,
    sc: &mut ShoeCounts,
    prob: f64,
    h17: bool,
    out: &mut [f64; 6],
) {
    let is_soft = has_ace && hard_sum <= 11;
    let total = if is_soft { hard_sum + 10 } else { hard_sum };

    if total >= 18 || (total == 17 && (!is_soft || !h17)) {
        out[(total - 17) as usize] += prob;
        return;
    }

    let inv_total = 1.0 / (sc.total as f64);
    for idx in 0..NUM_VALUES {
        let cnt = sc.counts[idx];
        if cnt == 0 {
            continue;
        }
        let c = idx_to_val(idx);
        let p_next = prob * (cnt as f64) * inv_total;
        let nh = hard_sum + c;
        if nh > 21 {
            out[5] += p_next;
        } else {
            sc.remove(c);
            dealer_recurse(nh, has_ace || c == 1, sc, p_next, h17, out);
            sc.add(c);
        }
    }
}

/// Player EV tables computed via backward induction against a fixed dealer outcome distribution
/// and stationary draw probabilities `card_p`.
#[derive(Clone, Debug)]
struct PlayerDp {
    /// Optimal hit/stand EV for `[hard_sum 0..=21][has_ace 0..2]` (no double/split/surrender).
    ev_best_hs: [[f64; 2]; 22],
    /// EV of hitting from `[hard_sum 0..=21][has_ace 0..2]` then playing optimally (hit/stand).
    ev_hit: [[f64; 2]; 22],
    /// EV of standing from `[hard_sum 0..=21][has_ace 0..2]`.
    ev_stand: [[f64; 2]; 22],
    /// EV of doubling from `[hard_sum 0..=21][has_ace 0..2]`.
    ev_double: [[f64; 2]; 22],
}

impl PlayerDp {
    fn solve(dealer: &DealerOutcomes, card_p: &[f64; NUM_VALUES]) -> Self {
        let mut ev_stand = [[0.0f64; 2]; 22];
        let mut ev_hit = [[0.0f64; 2]; 22];
        let mut ev_double = [[0.0f64; 2]; 22];
        let mut ev_best_hs = [[0.0f64; 2]; 22];

        for hard_sum in (1usize..=21).rev() {
            // Compute `has_ace = true` before `false`? Notice adding an Ace moves `false -> true`
            // with strictly larger `hard_sum` (`hard_sum + 1`), so iterating `hard_sum` descending
            // guarantees all successor states `(hard_sum + c, _)` are already computed!
            for has_ace in [true, false] {
                let ai = usize::from(has_ace);
                let is_soft = has_ace && hard_sum <= 11;
                let total = if is_soft { hard_sum + 10 } else { hard_sum } as u8;

                let stand = dealer.ev_stand(total);
                ev_stand[hard_sum][ai] = stand;

                if total == 21 {
                    ev_hit[hard_sum][ai] = -1.0; // strictly dominated by standing on 21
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

    /// Optimal EV of a 2-card hand `(c1, c2)` when doubling is controlled by `can_double`
    /// and splitting/surrender are not available.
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

    /// Exact multi-hand resplit EV `V(2, max_splits)` for splitting pair `(r, r)`.
    fn ev_split(&self, r: u8, card_p: &[f64; NUM_VALUES], rules: &Rules) -> f64 {
        if rules.max_split_hands < 2 {
            return f64::NEG_INFINITY;
        }

        let is_ace = r == 1;
        let p_r = card_p[val_to_idx(r)];

        // Single post-split hand EV when NO further splits are permitted.
        let single_hand_ev = |c: u8| -> f64 {
            if is_ace && !rules.hit_split_aces {
                // 1 card on split Ace -> must stand immediately (A+10 is regular 21, 1:1).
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

    // If best is Surrender and fallback is Split (e.g., 8,8 vs A in H17 LS if split < -0.5),
    // keep `fallback` as Split when Split > max(Stand, Hit) so `Rp` is reported accurately.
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
    /// Exact Composition-Dependent EV (2-card initial composition awareness).
    pub cd_ev: f64,
    /// Exact dealer outcome distributions from a fresh shoe for each upcard (`index = val - 1`).
    pub fresh_dealer_outcomes: [DealerOutcomes; NUM_VALUES],
    /// List of 2-card Composition-Dependent exceptions (sorted by weighted EV gain descending).
    pub cd_exceptions: Vec<CompositionException>,
}

/// Solves Blackjack for any `Rules` (`num_decks == 0` for infinite deck, `num_decks >= 1` for finite shoe).
pub fn solve(rules: &Rules) -> SolveResult {
    if rules.num_decks == 0 {
        solve_infinite_deck(rules)
    } else {
        solve_finite_shoe(rules)
    }
}

/// Exact infinite-deck stationary DP solver.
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

    let surr = if rules.late_surrender {
        Some(-0.5)
    } else {
        None
    };

    for u_idx in 0..NUM_VALUES {
        let dp = &dps[u_idx];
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
                let p_dbj = if rules.dealer_peek && u == 1 {
                    card_p[val_to_idx(10)]
                } else if rules.dealer_peek && u == 10 {
                    card_p[val_to_idx(1)]
                } else {
                    0.0
                };

                let ev_deal = if is_bj {
                    (1.0 - p_dbj) * rules.blackjack_payout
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
                    -p_dbj + (1.0 - p_dbj) * play_ev
                };
                overall_ev += p_deal * ev_deal;
            }
        }
    }

    // Insurance EV: 3 * P(ten) - 1 = 3*(4/13) - 1 = -1/13.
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

/// Weighted accumulator for aggregating per-composition EVs into Total-Dependent cells.
#[derive(Clone, Copy, Default)]
struct CellAccum {
    weight: f64,
    stand: f64,
    hit: f64,
    double: f64,
    split: f64,
    has_split: bool,
}

impl CellAccum {
    fn add(&mut self, w: f64, stand: f64, hit: f64, double: f64, split: Option<f64>) {
        self.weight += w;
        self.stand += w * stand;
        self.hit += w * hit;
        self.double += w * double;
        if let Some(sp) = split {
            self.split += w * sp;
            self.has_split = true;
        }
    }

    fn finalize(&self, late_surrender: bool) -> CellDecision {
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
        let surr = if late_surrender { Some(-0.5) } else { None };
        build_cell_decision(ev_s, ev_h, Some(ev_d), ev_p, surr)
    }
}

/// Per-initial-state `(c1, c2, u)` exact evaluation record.
#[derive(Clone, Copy)]
struct InitialStateEval {
    c1: u8,
    c2: u8,
    u: u8,
    p_deal: f64,
    p_dbj: f64,
    ev_stand: f64,
    ev_hit: f64,
    ev_double: f64,
    ev_split: Option<f64>,
}

/// Exact finite-shoe combinatorial DP solver (`num_decks >= 1`).
///
/// For every initial 2-card player hand `(c1, c2)` and dealer upcard `u`, removes `{c1, c2, u}`
/// from the `num_decks`-deck shoe, computes the **exact** finite-shoe dealer terminal outcome
/// distribution, and solves the exact player DP for Stand, Hit, Double, Surrender, and Split.
pub fn solve_finite_shoe(rules: &Rules) -> SolveResult {
    assert!(rules.num_decks >= 1, "solve_finite_shoe requires num_decks >= 1");
    let base_shoe = ShoeCounts::from_decks(rules.num_decks);

    // Fresh-shoe dealer outcomes (for reference/reporting).
    let mut fresh_dealer_outcomes = [DealerOutcomes::default(); NUM_VALUES];
    for (idx, slot) in fresh_dealer_outcomes.iter_mut().enumerate() {
        let u = idx_to_val(idx);
        let mut sc = base_shoe;
        sc.remove(u);
        *slot = dealer_outcomes_finite(u, &sc, rules);
    }

    // Build all 550 initial `(c1, c2, u)` triples with `1 <= c1 <= c2 <= 10`.
    let mut triples = Vec::with_capacity(550);
    for c1 in 1u8..=10 {
        for c2 in c1..=10 {
            for u in 1u8..=10 {
                triples.push((c1, c2, u));
            }
        }
    }

    // Evaluate all 550 triples in parallel.
    let evals: Vec<InitialStateEval> = triples
        .par_iter()
        .map(|&(c1, c2, u)| {
            let mut sc = base_shoe;
            let p1 = sc.prob(c1);
            if p1 == 0.0 {
                return InitialStateEval {
                    c1,
                    c2,
                    u,
                    p_deal: 0.0,
                    p_dbj: 0.0,
                    ev_stand: 0.0,
                    ev_hit: 0.0,
                    ev_double: 0.0,
                    ev_split: None,
                };
            }
            sc.remove(c1);
            let p2 = sc.prob(c2);
            if p2 == 0.0 {
                return InitialStateEval {
                    c1,
                    c2,
                    u,
                    p_deal: 0.0,
                    p_dbj: 0.0,
                    ev_stand: 0.0,
                    ev_hit: 0.0,
                    ev_double: 0.0,
                    ev_split: None,
                };
            }
            sc.remove(c2);
            let pu = sc.prob(u);
            if pu == 0.0 {
                return InitialStateEval {
                    c1,
                    c2,
                    u,
                    p_deal: 0.0,
                    p_dbj: 0.0,
                    ev_stand: 0.0,
                    ev_hit: 0.0,
                    ev_double: 0.0,
                    ev_split: None,
                };
            }
            sc.remove(u);

            let mult = if c1 == c2 { 1.0 } else { 2.0 };
            let p_deal = mult * p1 * p2 * pu;

            let p_dbj = if rules.dealer_peek && u == 1 {
                sc.prob(10)
            } else if rules.dealer_peek && u == 10 {
                sc.prob(1)
            } else {
                0.0
            };

            if c1 == 1 && c2 == 10 {
                return InitialStateEval {
                    c1,
                    c2,
                    u,
                    p_deal,
                    p_dbj,
                    ev_stand: rules.blackjack_payout,
                    ev_hit: -1.0,
                    ev_double: -2.0,
                    ev_split: None,
                };
            }

            let dealer = dealer_outcomes_finite(u, &sc, rules);
            let mut card_p = [0.0f64; NUM_VALUES];
            for (idx, slot) in card_p.iter_mut().enumerate() {
                *slot = sc.prob(idx_to_val(idx));
            }
            let dp = PlayerDp::solve(&dealer, &card_p);
            let hs = (c1 + c2) as usize;
            let ai = usize::from(c1 == 1 || c2 == 1);

            let ev_split = if c1 == c2 {
                Some(dp.ev_split(c1, &card_p, rules))
            } else {
                None
            };

            InitialStateEval {
                c1,
                c2,
                u,
                p_deal,
                p_dbj,
                ev_stand: dp.ev_stand[hs][ai],
                ev_hit: dp.ev_hit[hs][ai],
                ev_double: dp.ev_double[hs][ai],
                ev_split,
            }
        })
        .collect();

    // Aggregate into Total-Dependent cells.
    let mut hard_acc = [[CellAccum::default(); NUM_VALUES]; 17];
    let mut soft_acc = [[CellAccum::default(); NUM_VALUES]; 9];
    let mut pair_acc = [[CellAccum::default(); NUM_VALUES]; NUM_VALUES];

    for e in &evals {
        if e.p_deal <= 0.0 || (e.c1 == 1 && e.c2 == 10) {
            continue;
        }
        let u_idx = val_to_idx(e.u);
        let w = e.p_deal * (1.0 - e.p_dbj);
        if e.c1 == e.c2 {
            pair_acc[val_to_idx(e.c1)][u_idx].add(w, e.ev_stand, e.ev_hit, e.ev_double, e.ev_split);
            // Also populate soft[0] (A,A) and hard[4] (2,2) so fallback lookups always have exact EVs.
            if e.c1 == 1 {
                soft_acc[0][u_idx].add(w, e.ev_stand, e.ev_hit, e.ev_double, None);
            } else {
                let total = (e.c1 + e.c2) as usize;
                hard_acc[total - 4][u_idx].add(w, e.ev_stand, e.ev_hit, e.ev_double, None);
            }
        } else if e.c1 == 1 {
            let total = (11 + e.c2) as usize;
            soft_acc[total - 12][u_idx].add(w, e.ev_stand, e.ev_hit, e.ev_double, None);
        } else {
            let total = (e.c1 + e.c2) as usize;
            hard_acc[total - 4][u_idx].add(w, e.ev_stand, e.ev_hit, e.ev_double, None);
        }
    }

    let empty_cell = build_cell_decision(0.0, 0.0, None, None, None);
    let mut hard = [[empty_cell; NUM_VALUES]; 17];
    let mut soft = [[empty_cell; NUM_VALUES]; 9];
    let mut pair = [[empty_cell; NUM_VALUES]; NUM_VALUES];

    for u_idx in 0..NUM_VALUES {
        for i in 0..17 {
            hard[i][u_idx] = hard_acc[i][u_idx].finalize(rules.late_surrender);
        }
        for i in 0..9 {
            soft[i][u_idx] = soft_acc[i][u_idx].finalize(rules.late_surrender);
        }
        for i in 0..NUM_VALUES {
            pair[i][u_idx] = pair_acc[i][u_idx].finalize(rules.late_surrender);
        }
    }

    // Compute both exact TD EV and exact CD EV, plus detect CD exceptions.
    let surr = if rules.late_surrender {
        Some(-0.5)
    } else {
        None
    };
    let mut td_ev = 0.0;
    let mut cd_ev = 0.0;
    let mut cd_exceptions = Vec::new();

    for e in &evals {
        if e.p_deal <= 0.0 {
            continue;
        }
        if e.c1 == 1 && e.c2 == 10 {
            let v = (1.0 - e.p_dbj) * rules.blackjack_payout;
            td_ev += e.p_deal * v;
            cd_ev += e.p_deal * v;
            continue;
        }

        let u_idx = val_to_idx(e.u);
        let cd_cell = build_cell_decision(
            e.ev_stand,
            e.ev_hit,
            Some(e.ev_double),
            e.ev_split,
            surr,
        );
        let td_cell = if e.c1 == e.c2 {
            pair[val_to_idx(e.c1)][u_idx]
        } else if e.c1 == 1 {
            soft[(11 + e.c2 - 12) as usize][u_idx]
        } else {
            hard[(e.c1 + e.c2 - 4) as usize][u_idx]
        };

        let cd_play_ev = cd_cell.best_ev();
        let td_play_ev = cd_cell.ev_for_action(td_cell.best);

        cd_ev += e.p_deal * (-e.p_dbj + (1.0 - e.p_dbj) * cd_play_ev);
        td_ev += e.p_deal * (-e.p_dbj + (1.0 - e.p_dbj) * td_play_ev);

        if cd_cell.best != td_cell.best && (cd_play_ev - td_play_ev) > 1e-6 {
            cd_exceptions.push(CompositionException {
                card1: e.c1,
                card2: e.c2,
                dealer_upcard: e.u,
                td_action: td_cell.best,
                cd_action: cd_cell.best,
                ev_gain_hand: cd_play_ev - td_play_ev,
                hand_probability: e.p_deal * (1.0 - e.p_dbj),
            });
        }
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
    fn dealer_outcomes_sum_to_one_infinite_and_finite() {
        let s17 = Rules::standard_6d();
        let h17 = s17.with_h17();
        let base_shoe = ShoeCounts::from_decks(6);

        for u in 1u8..=10 {
            let inf_s17 = dealer_outcomes_infinite(u, &s17);
            let inf_h17 = dealer_outcomes_infinite(u, &h17);
            assert!((inf_s17.sum() - 1.0).abs() < 1e-12);
            assert!((inf_h17.sum() - 1.0).abs() < 1e-12);

            let mut sc = base_shoe;
            sc.remove(u);
            let fin_s17 = dealer_outcomes_finite(u, &sc, &s17);
            let fin_h17 = dealer_outcomes_finite(u, &sc, &h17);
            assert!((fin_s17.sum() - 1.0).abs() < 1e-12);
            assert!((fin_h17.sum() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn standard_6d_and_infinite_deck_known_benchmarks() {
        let inf = solve(&Rules::standard_6d().with_decks(0));
        let d6 = solve(&Rules::standard_6d());
        let d1 = solve(&Rules::standard_6d().with_decks(1));
        let d8 = solve(&Rules::standard_6d().with_decks(8));

        // Known published EVs (Wizard of Odds / Griffin):
        // - 6D S17 DAS 3:2 peek no-surrender: ~ -0.43%
        // - Infinite deck S17 DAS 3:2 peek:   ~ -0.49%
        // - 1D S17 DAS 3:2 peek:              ~ +0.01% to +0.05%
        assert!(
            (d6.table.overall_ev - (-0.0043)).abs() < 0.0005,
            "unexpected 6D EV: {}",
            d6.table.overall_ev
        );
        assert!(
            (inf.table.overall_ev - (-0.0049)).abs() < 0.0005,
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
        assert_eq!(d6.table.hard[11 - 4][val_to_idx(1)].best, Action::Hit); // 6D S17: 11 vs A is Hit!
        assert_eq!(d6.table.pair[val_to_idx(8)][val_to_idx(10)].best, Action::Split);
        assert_eq!(d6.table.pair[val_to_idx(1)][val_to_idx(1)].best, Action::Split);
        assert_eq!(d6.table.pair[val_to_idx(10)][val_to_idx(6)].best, Action::Stand);
    }

    #[test]
    fn h17_late_surrender_and_6to5_ev_shifts_match_theory() {
        let base = solve(&Rules::standard_6d());
        let h17 = solve(&Rules::standard_6d().with_h17());
        let ls = solve(&Rules::standard_6d().with_late_surrender());
        let bj65 = solve(&Rules::standard_6d().with_6to5());
        let ndas = solve(&Rules::standard_6d().with_no_das());

        // H17 hurts player by ~0.22%.
        let dh17 = h17.table.overall_ev - base.table.overall_ev;
        assert!((-0.0026..-0.0018).contains(&dh17), "H17 delta: {dh17}");

        // Late surrender helps player by ~0.07% - 0.08%.
        let dls = ls.table.overall_ev - base.table.overall_ev;
        assert!((0.0005..0.0010).contains(&dls), "LS delta: {dls}");

        // 6:5 Blackjack hurts player by ~1.39%.
        let d65 = bj65.table.overall_ev - base.table.overall_ev;
        assert!((-0.0145..-0.0135).contains(&d65), "6:5 delta: {d65}");

        // No-DAS hurts player by ~0.13% - 0.15%.
        let dndas = ndas.table.overall_ev - base.table.overall_ev;
        assert!((-0.0017..-0.0011).contains(&dndas), "NDAS delta: {dndas}");
    }
}
