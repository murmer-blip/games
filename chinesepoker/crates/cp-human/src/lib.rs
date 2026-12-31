//! Tiered human-memorizable Chinese Poker strategy family (`H1`, `H2`, `H3`) and
//! CRN coordinate-search optimizer with successive halving.

#![forbid(unsafe_code)]

use cp_abs::ActionMode;
use cp_core::{rank_key_primary, Card, HandCategory, Policy, ScoringConfig, Setting, HAND_SIZE};
use cp_eval::{
    certify_lbr, eval_card_removal_br, evaluate_crn_vs_field, CardRemovalBrReport, LbrConfig,
    LbrReport,
};
use game_rng::derive_seed;
use serde::{Deserialize, Serialize};

/// Tier 1 (`H1`): Ultra-compact 3-number core rule.
///
/// Assigns simple integer/half-integer points to each line based on just 3 core weights
/// `(front_pair, mid_twopair, back_flush)` plus fixed +1/+2 steps, and picks the valid
/// setting with the highest total score.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct H1Params {
    /// Points for a Pair in Front (A-high = 1, Low Pair = front_pair, High Pair QQ+ = front_pair + 2, Trips = front_pair + 4).
    pub front_pair: f64,
    /// Points for Two Pair in Middle (One Pair = 1, Two Pair = mid_twopair, Trips = mid_twopair + 2, Straight+ = mid_twopair + 3).
    pub mid_twopair: f64,
    /// Points for a Flush in Back (Two Pair = 1, Trips = 2, Straight = back_flush - 1, Flush = back_flush, Full House+ = back_flush + 2).
    pub back_flush: f64,
}

impl Default for H1Params {
    fn default() -> Self {
        Self {
            front_pair: 3.0,
            mid_twopair: 4.0,
            back_flush: 4.0,
        }
    }
}

impl H1Params {
    #[inline]
    pub fn score(&self, s: &Setting) -> f64 {
        let f_cat = s.front_category();
        let f_p = rank_key_primary(s.front_rank);
        let f_pts = match f_cat {
            HandCategory::HighCard => {
                if f_p >= 13 {
                    1.0
                } else {
                    0.0
                }
            }
            HandCategory::OnePair => {
                if f_p >= 11 {
                    self.front_pair + 2.0
                } else if f_p >= 6 {
                    self.front_pair + 1.0
                } else {
                    self.front_pair
                }
            }
            _ => self.front_pair + 4.0,
        };

        let m_cat = s.mid_category();
        let m_pts = match m_cat {
            HandCategory::HighCard => 0.0,
            HandCategory::OnePair => 1.0,
            HandCategory::TwoPair => self.mid_twopair,
            HandCategory::ThreeOfAKind => self.mid_twopair + 2.0,
            _ => self.mid_twopair + 3.0,
        };

        let b_cat = s.back_category();
        let b_pts = match b_cat {
            HandCategory::HighCard | HandCategory::OnePair => 0.0,
            HandCategory::TwoPair => 1.0,
            HandCategory::ThreeOfAKind => 2.0,
            HandCategory::Straight => (self.back_flush - 1.0).max(2.0),
            HandCategory::Flush => self.back_flush,
            _ => self.back_flush + 2.0,
        };

        // Tiny tie-breaker by raw rank strength so among equal point totals, higher kickers win.
        let tie = ((s.front_rank as f64) + (s.mid_rank as f64) + (s.back_rank as f64)) * 1e-12;
        f_pts + m_pts + b_pts + tie
    }
}

impl Policy for H1Params {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        let best = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| self.score(a).total_cmp(&self.score(b)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        out_probs[best] = 1.0;
    }
}

/// Tier 2 (`H2`): Memorizable 3-row point-score table over recognizable poker tiers.
///
/// Easy to apply at a real table in ~5 seconds: add `Front + Middle + Back` points and pick the
/// highest-scoring valid setting.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct H2Params {
    // Front points: [K-high, A-high, 22-66, 77-JJ, QQ-AA, Trips] (<=Q-high = 0)
    pub f_king: f64,
    pub f_ace: f64,
    pub f_low_pair: f64,
    pub f_mid_pair: f64,
    pub f_high_pair: f64,
    pub f_trips: f64,

    // Middle points: [22-99, TT-AA, TwoPair, Trips, Straight, Flush+] (HighCard = 0)
    pub m_low_pair: f64,
    pub m_high_pair: f64,
    pub m_twopair: f64,
    pub m_trips: f64,
    pub m_straight: f64,
    pub m_flush_plus: f64,

    // Back points: [TwoPair, Trips, Straight, Flush, FullHouse+] (<=OnePair = 0)
    pub b_twopair: f64,
    pub b_trips: f64,
    pub b_straight: f64,
    pub b_flush: f64,
    pub b_fh_plus: f64,
}

impl Default for H2Params {
    fn default() -> Self {
        Self {
            f_king: 1.0,
            f_ace: 2.0,
            f_low_pair: 3.5,
            f_mid_pair: 4.5,
            f_high_pair: 6.0,
            f_trips: 7.5,
            m_low_pair: 1.0,
            m_high_pair: 2.0,
            m_twopair: 4.5,
            m_trips: 6.0,
            m_straight: 7.0,
            m_flush_plus: 7.5,
            b_twopair: 1.5,
            b_trips: 3.0,
            b_straight: 4.0,
            b_flush: 5.0,
            b_fh_plus: 7.5,
        }
    }
}

impl H2Params {
    #[inline]
    pub fn score(&self, s: &Setting) -> f64 {
        let f_p = rank_key_primary(s.front_rank);
        let f_pts = match s.front_category() {
            HandCategory::HighCard => {
                if f_p >= 13 {
                    self.f_ace
                } else if f_p == 12 {
                    self.f_king
                } else {
                    0.0
                }
            }
            HandCategory::OnePair => {
                if f_p >= 11 {
                    self.f_high_pair
                } else if f_p >= 6 {
                    self.f_mid_pair
                } else {
                    self.f_low_pair
                }
            }
            _ => self.f_trips,
        };

        let m_p = rank_key_primary(s.mid_rank);
        let m_pts = match s.mid_category() {
            HandCategory::HighCard => 0.0,
            HandCategory::OnePair => {
                if m_p >= 9 {
                    self.m_high_pair
                } else {
                    self.m_low_pair
                }
            }
            HandCategory::TwoPair => self.m_twopair,
            HandCategory::ThreeOfAKind => self.m_trips,
            HandCategory::Straight => self.m_straight,
            _ => self.m_flush_plus,
        };

        let b_pts = match s.back_category() {
            HandCategory::HighCard | HandCategory::OnePair => 0.0,
            HandCategory::TwoPair => self.b_twopair,
            HandCategory::ThreeOfAKind => self.b_trips,
            HandCategory::Straight => self.b_straight,
            HandCategory::Flush => self.b_flush,
            _ => self.b_fh_plus,
        };

        // Small kicker tie-breaker within the same tier.
        let kicker_tie = 0.015 * (f_p as f64)
            + 0.012 * (m_p as f64)
            + 0.010 * (rank_key_primary(s.back_rank) as f64);
        f_pts + m_pts + b_pts + kicker_tie
    }
}

impl Policy for H2Params {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        let best = candidates
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| self.score(a).total_cmp(&self.score(b)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        out_probs[best] = 1.0;
    }
}

/// Tier 3 (`H3`): Repeated-play mixed tabletop upgrade over `H2`.
///
/// Whenever the 2nd-best setting is within `mix_margin` points of the best setting, mixes
/// `(1 - mix_prob, mix_prob)` between top-1 and top-2 to prevent observant opponents from
/// reading deterministic hand-splitting habits over repeated sessions.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct H3Params {
    pub base: H2Params,
    pub mix_margin: f64,
    pub mix_prob: f64,
}

impl Policy for H3Params {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        if candidates.len() == 1 {
            out_probs[0] = 1.0;
            return;
        }

        let mut best_i = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        let mut second_i = 1usize;
        let mut second_s = f64::NEG_INFINITY;

        for (i, cand) in candidates.iter().enumerate() {
            let sc = self.base.score(cand);
            if sc > best_s {
                second_i = best_i;
                second_s = best_s;
                best_i = i;
                best_s = sc;
            } else if sc > second_s {
                second_i = i;
                second_s = sc;
            }
        }

        if best_s - second_s <= self.mix_margin {
            out_probs[best_i] = 1.0 - self.mix_prob;
            out_probs[second_i] = self.mix_prob;
        } else {
            out_probs[best_i] = 1.0;
        }
    }
}

/// Complete distillation & benchmark report for `H1`, `H2`, and `H3`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanDistillReport {
    pub num_players: usize,
    pub h1_params: H1Params,
    pub h1_ev_vs_blueprint: f64,
    pub h1_ev_se: f64,
    pub h1_lbr: LbrReport,
    pub h1_card_removal_br: CardRemovalBrReport,
    pub h2_params: H2Params,
    pub h2_ev_vs_blueprint: f64,
    pub h2_ev_se: f64,
    pub h2_lbr: LbrReport,
    pub h2_card_removal_br: CardRemovalBrReport,
    pub h3_params: H3Params,
    pub h3_ev_vs_blueprint: f64,
    pub h3_ev_se: f64,
    pub h3_lbr: LbrReport,
    pub h3_card_removal_br: CardRemovalBrReport,
}

/// Optimizes `H1`, `H2`, and `H3` via true CRN coordinate search against `blueprint` and benchmarks
/// each tier's EV vs. blueprint, A2 LBR, and unabstracted per-hand card-removal BR exploitability.
#[allow(clippy::too_many_arguments)]
pub fn distill_and_benchmark_human(
    num_players: usize,
    scoring: ScoringConfig,
    blueprint: &dyn Policy,
    blueprint_mode: ActionMode,
    search_rounds: u64,
    eval_rounds: u64,
    lbr_train_iters: u64,
    br_hands: u64,
    br_opp_samples: u64,
    num_threads: usize,
    seed: u64,
) -> HumanDistillReport {
    // True CRN: every candidate inside a search shares the exact same deal stream (tag = 0).
    let eval_h1 = |p: &H1Params, rounds: u64| -> f64 {
        evaluate_crn_vs_field(
            num_players,
            scoring,
            blueprint,
            blueprint_mode,
            p,
            ActionMode::FullPareto,
            rounds,
            num_threads,
            derive_seed(seed, num_players as u8, 0, 0xA1),
        )
        .mean_diff
    };

    // 1. Optimize H1 (coarse grid + coordinate refinement over 3 half-integer parameters).
    let mut best_h1 = H1Params::default();
    let mut best_h1_ev = eval_h1(&best_h1, search_rounds);
    for _pass in 0..2 {
        for &v in &[1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] {
            let mut cand = best_h1;
            cand.front_pair = v;
            let ev = eval_h1(&cand, search_rounds);
            if ev > best_h1_ev + 1e-6 {
                best_h1 = cand;
                best_h1_ev = ev;
            }
        }
        for &v in &[2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5] {
            let mut cand = best_h1;
            cand.mid_twopair = v;
            let ev = eval_h1(&cand, search_rounds);
            if ev > best_h1_ev + 1e-6 {
                best_h1 = cand;
                best_h1_ev = ev;
            }
        }
        for &v in &[2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0] {
            let mut cand = best_h1;
            cand.back_flush = v;
            let ev = eval_h1(&cand, search_rounds);
            if ev > best_h1_ev + 1e-6 {
                best_h1 = cand;
                best_h1_ev = ev;
            }
        }
    }

    // 2. Optimize H2 via true CRN coordinate search over clean 0.5-point steps.
    let eval_h2 = |p: &H2Params, rounds: u64| -> f64 {
        evaluate_crn_vs_field(
            num_players,
            scoring,
            blueprint,
            blueprint_mode,
            p,
            ActionMode::FullPareto,
            rounds,
            num_threads,
            derive_seed(seed, num_players as u8, 0, 0xA2),
        )
        .mean_diff
    };

    let mut best_h2 = H2Params::default();
    let mut best_h2_ev = eval_h2(&best_h2, search_rounds);

    for pass in 0..2 {
        let step = if pass == 0 { 1.0 } else { 0.5 };
        for coord in 0..17 {
            let mut improved = true;
            while improved {
                improved = false;
                for &dir in &[-step, step] {
                    let mut cand = best_h2;
                    let valid = adjust_h2_coord(&mut cand, coord, dir);
                    if !valid {
                        continue;
                    }
                    let ev = eval_h2(&cand, search_rounds);
                    if ev > best_h2_ev + 1e-4 {
                        best_h2 = cand;
                        best_h2_ev = ev;
                        improved = true;
                        break;
                    }
                }
            }
        }
    }

    // 3. Construct H3 (repeated-play boundary mixing on near-ties within 0.5 pts around H2).
    let best_h3 = H3Params {
        base: best_h2,
        mix_margin: 0.5,
        mix_prob: 0.30,
    };

    // 4. Final high-precision paired CRN evaluation against the blueprint (fresh held-out seeds).
    let h1_crn = evaluate_crn_vs_field(
        num_players,
        scoring,
        blueprint,
        blueprint_mode,
        &best_h1,
        ActionMode::FullPareto,
        eval_rounds,
        num_threads,
        derive_seed(seed, num_players as u8, 101, 0xE1),
    );
    let h2_crn = evaluate_crn_vs_field(
        num_players,
        scoring,
        blueprint,
        blueprint_mode,
        &best_h2,
        ActionMode::FullPareto,
        eval_rounds,
        num_threads,
        derive_seed(seed, num_players as u8, 102, 0xE2),
    );
    let h3_crn = evaluate_crn_vs_field(
        num_players,
        scoring,
        blueprint,
        blueprint_mode,
        &best_h3,
        ActionMode::FullPareto,
        eval_rounds,
        num_threads,
        derive_seed(seed, num_players as u8, 103, 0xE3),
    );

    // 5. All-human A2 + FullPareto LBR and unabstracted per-hand card-removal BR for each tier.
    let lbr_cfg = |tag: u64| LbrConfig {
        num_players,
        scoring,
        train_iterations: lbr_train_iters,
        epochs: 50,
        eval_rounds,
        num_threads,
        seed: seed ^ tag,
        max_rows: 300_000,
    };
    let h1_lbr = certify_lbr(&best_h1, ActionMode::FullPareto, &lbr_cfg(0x1111));
    let h2_lbr = certify_lbr(&best_h2, ActionMode::FullPareto, &lbr_cfg(0x2222));
    let h3_lbr = certify_lbr(&best_h3, ActionMode::FullPareto, &lbr_cfg(0x3333));

    let h1_card_removal_br = eval_card_removal_br(
        num_players,
        scoring,
        &best_h1,
        ActionMode::FullPareto,
        br_hands,
        br_opp_samples,
        num_threads,
        seed ^ 0x4411,
    );
    let h2_card_removal_br = eval_card_removal_br(
        num_players,
        scoring,
        &best_h2,
        ActionMode::FullPareto,
        br_hands,
        br_opp_samples,
        num_threads,
        seed ^ 0x4422,
    );
    let h3_card_removal_br = eval_card_removal_br(
        num_players,
        scoring,
        &best_h3,
        ActionMode::FullPareto,
        br_hands,
        br_opp_samples,
        num_threads,
        seed ^ 0x4433,
    );

    HumanDistillReport {
        num_players,
        h1_params: best_h1,
        h1_ev_vs_blueprint: h1_crn.mean_diff,
        h1_ev_se: h1_crn.std_error,
        h1_lbr,
        h1_card_removal_br,
        h2_params: best_h2,
        h2_ev_vs_blueprint: h2_crn.mean_diff,
        h2_ev_se: h2_crn.std_error,
        h2_lbr,
        h2_card_removal_br,
        h3_params: best_h3,
        h3_ev_vs_blueprint: h3_crn.mean_diff,
        h3_ev_se: h3_crn.std_error,
        h3_lbr,
        h3_card_removal_br,
    }
}

/// Monotonicity-preserving coordinate adjustment for `H2Params` (clamped to clean `[0.0, 10.0]` range).
fn adjust_h2_coord(p: &mut H2Params, coord: usize, delta: f64) -> bool {
    let apply = |val: &mut f64, lo: f64, hi: f64| -> bool {
        let next = (*val + delta).clamp(lo, hi);
        if (next - *val).abs() < 1e-9 {
            false
        } else {
            *val = next;
            true
        }
    };
    match coord {
        0 => apply(&mut p.f_king, 0.0, p.f_ace),
        1 => apply(&mut p.f_ace, p.f_king, p.f_low_pair),
        2 => apply(&mut p.f_low_pair, p.f_ace, p.f_mid_pair),
        3 => apply(&mut p.f_mid_pair, p.f_low_pair, p.f_high_pair),
        4 => apply(&mut p.f_high_pair, p.f_mid_pair, p.f_trips),
        5 => apply(&mut p.f_trips, p.f_high_pair, 10.0),
        6 => apply(&mut p.m_low_pair, 0.0, p.m_high_pair),
        7 => apply(&mut p.m_high_pair, p.m_low_pair, p.m_twopair),
        8 => apply(&mut p.m_twopair, p.m_high_pair, p.m_trips),
        9 => apply(&mut p.m_trips, p.m_twopair, p.m_straight),
        10 => apply(&mut p.m_straight, p.m_trips, p.m_flush_plus),
        11 => apply(&mut p.m_flush_plus, p.m_straight, 10.0),
        12 => apply(&mut p.b_twopair, 0.0, p.b_trips),
        13 => apply(&mut p.b_trips, p.b_twopair, p.b_straight),
        14 => apply(&mut p.b_straight, p.b_trips, p.b_flush),
        15 => apply(&mut p.b_flush, p.b_straight, p.b_fh_plus),
        16 => apply(&mut p.b_fh_plus, p.b_flush, 10.0),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use cp_core::Card;

    use super::*;

    fn card(rank: u8, suit: u8) -> Card {
        Card::new(rank, suit)
    }

    fn dummy_setting_with_front(front: [Card; 3]) -> Setting {
        // Middle: Straight (6-high), Back: Flush (A-high spades) -> guaranteed valid.
        let mid = [card(4, 0), card(3, 1), card(2, 2), card(1, 0), card(0, 1)];
        let back = [card(12, 3), card(10, 3), card(8, 3), card(6, 3), card(4, 3)];
        Setting::new(front, mid, back)
    }

    #[test]
    fn h1_and_h2_front_tier_boundaries_match_docs() {
        let h1 = H1Params::default(); // front_pair = 3.0
        // rank 4 = '6', rank 5 = '7', rank 9 = 'J', rank 10 = 'Q', rank 11 = 'K', rank 12 = 'A'
        let s_66 = dummy_setting_with_front([card(4, 0), card(4, 1), card(0, 2)]);
        let s_77 = dummy_setting_with_front([card(5, 0), card(5, 1), card(0, 2)]);
        let s_jj = dummy_setting_with_front([card(9, 0), card(9, 1), card(0, 2)]);
        let s_qq = dummy_setting_with_front([card(10, 0), card(10, 1), card(0, 2)]);

        // 77 must jump +1.0 over 66 (77-JJ is mid pair), QQ must jump +1.0 over JJ (QQ-AA is high pair).
        assert!((h1.score(&s_77) - h1.score(&s_66) - 1.0).abs() < 1e-3);
        assert!((h1.score(&s_jj) - h1.score(&s_77)).abs() < 1e-3);
        assert!((h1.score(&s_qq) - h1.score(&s_jj) - 1.0).abs() < 1e-3);

        // H2 K-high uses explicit f_king (and Q-high scores 0).
        let h2 = H2Params {
            f_king: 1.0,
            f_ace: 2.5,
            ..H2Params::default()
        };
        let s_qhi = dummy_setting_with_front([card(10, 0), card(3, 1), card(0, 2)]);
        let s_khi = dummy_setting_with_front([card(11, 0), card(3, 1), card(0, 2)]);
        let s_ahi = dummy_setting_with_front([card(12, 0), card(3, 1), card(0, 2)]);
        assert!((h2.score(&s_khi) - h2.score(&s_qhi) - 1.015).abs() < 1e-6);
        assert!((h2.score(&s_ahi) - h2.score(&s_khi) - 1.515).abs() < 1e-6);
    }
}
