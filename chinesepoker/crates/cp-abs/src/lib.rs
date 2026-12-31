//! Strategic action abstraction, A1/A2 infoset keys, and fallback heuristic for Chinese Poker.

#![forbid(unsafe_code)]

use cp_core::{
    rank_key_primary, Card, HandCategory, NaturalHand, Policy, ScoringConfig, Setting, HAND_SIZE,
};
use serde::{Deserialize, Serialize};

/// Action-set mode used during training (`Abstract`) vs LBR verification (`FullPareto`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ActionMode {
    /// Up to 8 canonical strategic Pareto-frontier archetypes (used for A1 blueprint training).
    Abstract,
    /// Full Pareto-undominated frontier up to 24 settings (used for A2 LBR certification).
    FullPareto,
}

/// Maximum number of actions in `ActionMode::Abstract`.
pub const MAX_ABSTRACT_ACTIONS: usize = 8;
/// Maximum number of actions in `ActionMode::FullPareto`.
pub const MAX_FULL_PARETO_ACTIONS: usize = 24;

/// Named strategic archetype labels for telemetry and human interpretation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Archetype {
    MaxBack = 0,
    BackHeavy = 1,
    Balanced = 2,
    MidHeavy = 3,
    FrontHeavy = 4,
    MaxFront = 5,
    FrontBackSplit = 6,
    ScoopProxy = 7,
}

impl Archetype {
    pub const COUNT: usize = 8;

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxBack => "MaxBack",
            Self::BackHeavy => "BackHeavy",
            Self::Balanced => "Balanced",
            Self::MidHeavy => "MidHeavy",
            Self::FrontHeavy => "FrontHeavy",
            Self::MaxFront => "MaxFront",
            Self::FrontBackSplit => "FrontBackSplit",
            Self::ScoopProxy => "ScoopProxy",
        }
    }
}

/// Approximate Front line win probability proxy in `[0.02, 0.99]` for archetype selection and fallback.
#[inline]
pub fn approx_front_win_prob(front_rank: u32) -> f64 {
    let cat = HandCategory::from_rank_key(front_rank);
    let p = rank_key_primary(front_rank) as f64; // 1..=13 (2..=A)
    match cat {
        HandCategory::HighCard => {
            // High card in Front: Q-high ~ 0.16, K-high ~ 0.25, A-high ~ 0.38
            (0.03 + 0.028 * (p - 1.0).max(0.0)).clamp(0.03, 0.42)
        }
        HandCategory::OnePair => {
            // Pair in Front: 22 ~ 0.48, 66 ~ 0.62, TT ~ 0.78, AA ~ 0.93
            (0.45 + 0.038 * (p - 1.0)).clamp(0.45, 0.94)
        }
        HandCategory::ThreeOfAKind => (0.95 + 0.003 * p).clamp(0.95, 0.99),
        _ => 0.99,
    }
}

/// Approximate Middle line win probability proxy in `[0.02, 0.99]`.
#[inline]
pub fn approx_mid_win_prob(mid_rank: u32) -> f64 {
    let cat = HandCategory::from_rank_key(mid_rank);
    let p = rank_key_primary(mid_rank) as f64; // 1..=13
    match cat {
        HandCategory::HighCard => (0.02 + 0.006 * p).clamp(0.02, 0.10),
        HandCategory::OnePair => (0.12 + 0.026 * (p - 1.0)).clamp(0.12, 0.44),
        HandCategory::TwoPair => (0.48 + 0.024 * (p - 1.0)).clamp(0.48, 0.78),
        HandCategory::ThreeOfAKind => (0.79 + 0.007 * (p - 1.0)).clamp(0.79, 0.88),
        HandCategory::Straight => (0.88 + 0.004 * (p - 4.0).max(0.0)).clamp(0.88, 0.93),
        HandCategory::Flush => (0.93 + 0.003 * (p - 5.0).max(0.0)).clamp(0.93, 0.96),
        HandCategory::FullHouse => (0.96 + 0.002 * p).clamp(0.96, 0.985),
        HandCategory::FourOfAKind => 0.992,
        HandCategory::StraightFlush => 0.998,
    }
}

/// Approximate Back line win probability proxy in `[0.02, 0.99]`.
#[inline]
pub fn approx_back_win_prob(back_rank: u32) -> f64 {
    let cat = HandCategory::from_rank_key(back_rank);
    let p = rank_key_primary(back_rank) as f64; // 1..=13
    match cat {
        HandCategory::HighCard => 0.02,
        HandCategory::OnePair => (0.03 + 0.008 * p).clamp(0.03, 0.14),
        HandCategory::TwoPair => (0.16 + 0.018 * (p - 1.0)).clamp(0.16, 0.38),
        HandCategory::ThreeOfAKind => (0.40 + 0.010 * (p - 1.0)).clamp(0.40, 0.52),
        HandCategory::Straight => (0.53 + 0.012 * (p - 4.0).max(0.0)).clamp(0.53, 0.65),
        HandCategory::Flush => (0.66 + 0.015 * (p - 5.0).max(0.0)).clamp(0.66, 0.80),
        HandCategory::FullHouse => (0.82 + 0.011 * (p - 1.0)).clamp(0.82, 0.95),
        HandCategory::FourOfAKind => (0.96 + 0.002 * p).clamp(0.96, 0.988),
        HandCategory::StraightFlush => 0.996,
    }
}

/// Approximate 1-6 expected value proxy for a setting (assuming independent opponent lines).
#[inline]
pub fn approx_16_ev(s: &Setting) -> f64 {
    if s.natural != NaturalHand::None {
        return s.natural.bonus_units() as f64;
    }
    let pf = approx_front_win_prob(s.front_rank);
    let pm = approx_mid_win_prob(s.mid_rank);
    let pb = approx_back_win_prob(s.back_rank);
    let line_ev = (2.0 * pf - 1.0) + (2.0 * pm - 1.0) + (2.0 * pb - 1.0);
    let scoop_ev = 3.0 * (pf * pm * pb - (1.0 - pf) * (1.0 - pm) * (1.0 - pb));
    line_ev + scoop_ev
}

/// Selects candidate settings from the Pareto frontier according to `mode`.
///
/// Always returns at least 1 setting (for any non-empty `pareto`).
pub fn select_actions(pareto: &[Setting], mode: ActionMode, out: &mut Vec<Setting>) {
    out.clear();
    if pareto.is_empty() {
        return;
    }
    if pareto.len() == 1 {
        out.push(pareto[0]);
        return;
    }

    match mode {
        ActionMode::FullPareto => {
            if pareto.len() <= MAX_FULL_PARETO_ACTIONS {
                out.extend_from_slice(pareto);
            } else {
                // Keep top settings by approx_16_ev plus extremes.
                let mut scored: Vec<(usize, f64)> = pareto
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (i, approx_16_ev(s)))
                    .collect();
                scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let mut chosen = Vec::with_capacity(MAX_FULL_PARETO_ACTIONS);
            // Always include MaxBack (index 0), MaxFront, and any declare-natural option.
            chosen.push(0usize);
            if let Some((nat_i, _)) = pareto
                .iter()
                .enumerate()
                .find(|(_, s)| s.natural != NaturalHand::None)
            {
                if !chosen.contains(&nat_i) {
                    chosen.push(nat_i);
                }
            }
            let max_f = pareto
                .iter()
                .enumerate()
                .max_by_key(|(_, s)| (s.front_rank, s.mid_rank, s.back_rank))
                .map(|(i, _)| i)
                .unwrap_or(0);
            if !chosen.contains(&max_f) {
                chosen.push(max_f);
            }
                for (i, _) in scored {
                    if chosen.len() >= MAX_FULL_PARETO_ACTIONS {
                        break;
                    }
                    if !chosen.contains(&i) {
                        chosen.push(i);
                    }
                }
                for i in chosen {
                    out.push(pareto[i]);
                }
            }
            // Canonical semantic ordering: highest approx_16_ev first so action indices
            // align consistently across hands sharing an infoset key.
            out.sort_unstable_by(|a, b| {
                approx_16_ev(b)
                    .total_cmp(&approx_16_ev(a))
                    .then_with(|| b.back_rank.cmp(&a.back_rank))
                    .then_with(|| b.mid_rank.cmp(&a.mid_rank))
                    .then_with(|| b.front_rank.cmp(&a.front_rank))
            });
        }
        ActionMode::Abstract => {
            // 7 linear weightings over (pf, pm, pb) + 1 nonlinear 1-6 scoop proxy.
            const WEIGHTS: [(f64, f64, f64); 7] = [
                (0.05, 0.15, 1.00), // MaxBack
                (0.35, 0.65, 1.00), // BackHeavy
                (1.00, 1.00, 1.00), // Balanced
                (0.50, 1.35, 0.70), // MidHeavy
                (1.40, 0.85, 0.55), // FrontHeavy
                (2.50, 0.60, 0.30), // MaxFront
                (1.30, 0.45, 1.15), // FrontBackSplit (punt Middle)
            ];

            let mut chosen_idx: Vec<usize> = Vec::with_capacity(MAX_ABSTRACT_ACTIONS);
            for &(wf, wm, wb) in &WEIGHTS {
                let mut best_i = 0usize;
                let mut best_v = f64::NEG_INFINITY;
                for (i, s) in pareto.iter().enumerate() {
                    let v = wf * approx_front_win_prob(s.front_rank)
                        + wm * approx_mid_win_prob(s.mid_rank)
                        + wb * approx_back_win_prob(s.back_rank);
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                if !chosen_idx.contains(&best_i) {
                    chosen_idx.push(best_i);
                }
            }

            // 8th archetype: ScoopProxy (exact 1-6 independent-line proxy).
            let mut best_i = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for (i, s) in pareto.iter().enumerate() {
                let v = approx_16_ev(s);
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            if !chosen_idx.contains(&best_i) {
                chosen_idx.push(best_i);
            }

            // Always preserve any declare-natural option (when --naturals is enabled).
            if let Some((nat_i, _)) = pareto
                .iter()
                .enumerate()
                .find(|(_, s)| s.natural != NaturalHand::None)
            {
                if !chosen_idx.contains(&nat_i) {
                    if chosen_idx.len() >= MAX_ABSTRACT_ACTIONS {
                        chosen_idx.pop();
                    }
                    chosen_idx.push(nat_i);
                }
            }

            for i in chosen_idx {
                out.push(pareto[i]);
            }
            // Canonical semantic ordering: Action 0 = best approx_16_ev, Action 1 = 2nd best, etc.
            out.sort_unstable_by(|a, b| {
                approx_16_ev(b)
                    .total_cmp(&approx_16_ev(a))
                    .then_with(|| b.back_rank.cmp(&a.back_rank))
                    .then_with(|| b.mid_rank.cmp(&a.mid_rank))
                    .then_with(|| b.front_rank.cmp(&a.front_rank))
            });
        }
    }
}

/// Coarse Front tier (`0..6`) for A1 infoset key.
#[inline]
pub fn front_tier_a1(front_rank: u32) -> u64 {
    let cat = HandCategory::from_rank_key(front_rank);
    let p = rank_key_primary(front_rank); // 1..=13 (2..=A)
    match cat {
        HandCategory::HighCard => {
            if p >= 13 {
                2 // A-high
            } else if p >= 11 {
                1 // Q/K-high
            } else {
                0 // <= J-high
            }
        }
        HandCategory::OnePair => {
            if p >= 11 {
                5 // QQ-AA
            } else if p >= 6 {
                4 // 77-JJ
            } else {
                3 // 22-66
            }
        }
        _ => 5, // Trips grouped with top tier in A1 (very rare in Front)
    }
}

/// Coarse Middle tier (`0..7`) for A1 infoset key.
#[inline]
pub fn mid_tier_a1(mid_rank: u32) -> u64 {
    let cat = HandCategory::from_rank_key(mid_rank);
    let p = rank_key_primary(mid_rank);
    match cat {
        HandCategory::HighCard => 0,
        HandCategory::OnePair => {
            if p >= 9 {
                2 // TT-AA
            } else {
                1 // 22-99
            }
        }
        HandCategory::TwoPair => 3,
        HandCategory::ThreeOfAKind => 4,
        HandCategory::Straight => 5,
        _ => 6, // Flush+
    }
}

/// Coarse Back tier (`0..7`) for A1 infoset key.
#[inline]
pub fn back_tier_a1(back_rank: u32) -> u64 {
    match HandCategory::from_rank_key(back_rank) {
        HandCategory::HighCard | HandCategory::OnePair => 0,
        HandCategory::TwoPair => 1,
        HandCategory::ThreeOfAKind => 2,
        HandCategory::Straight => 3,
        HandCategory::Flush => 4,
        HandCategory::FullHouse => 5,
        HandCategory::FourOfAKind | HandCategory::StraightFlush => 6,
    }
}

/// Finer Front tier (`0..10`) for A2 LBR infoset key.
#[inline]
fn front_tier_a2(front_rank: u32) -> u64 {
    let cat = HandCategory::from_rank_key(front_rank);
    let p = rank_key_primary(front_rank);
    match cat {
        HandCategory::HighCard => {
            if p >= 13 {
                3 // A-high
            } else if p == 12 {
                2 // K-high
            } else if p == 11 {
                1 // Q-high
            } else {
                0 // <= J-high
            }
        }
        HandCategory::OnePair => {
            if p >= 12 {
                8 // KK-AA
            } else if p >= 10 {
                7 // JJ-QQ
            } else if p >= 8 {
                6 // 99-TT
            } else if p >= 5 {
                5 // 66-88
            } else {
                4 // 22-55
            }
        }
        _ => 9, // Trips
    }
}

/// Finer Middle tier (`0..10`) for A2 LBR infoset key.
#[inline]
fn mid_tier_a2(mid_rank: u32) -> u64 {
    let cat = HandCategory::from_rank_key(mid_rank);
    let p = rank_key_primary(mid_rank);
    match cat {
        HandCategory::HighCard => 0,
        HandCategory::OnePair => {
            if p >= 11 {
                3 // QQ-AA
            } else if p >= 7 {
                2 // 88-JJ
            } else {
                1 // 22-77
            }
        }
        HandCategory::TwoPair => {
            if p >= 10 {
                5 // JJ+ two pair
            } else {
                4 // low/mid two pair
            }
        }
        HandCategory::ThreeOfAKind => 6,
        HandCategory::Straight => 7,
        HandCategory::Flush => 8,
        _ => 9, // FullHouse+
    }
}

/// Finer Back tier (`0..10`) for A2 LBR infoset key.
#[inline]
fn back_tier_a2(back_rank: u32) -> u64 {
    let cat = HandCategory::from_rank_key(back_rank);
    let p = rank_key_primary(back_rank);
    match cat {
        HandCategory::HighCard | HandCategory::OnePair => 0,
        HandCategory::TwoPair => {
            if p >= 11 {
                2 // QQ+ two pair
            } else {
                1 // lower two pair
            }
        }
        HandCategory::ThreeOfAKind => 3,
        HandCategory::Straight => 4,
        HandCategory::Flush => {
            if p >= 12 {
                6 // K/A-high flush
            } else {
                5 // <= Q-high flush
            }
        }
        HandCategory::FullHouse => {
            if p >= 9 {
                8 // TT+ full house
            } else {
                7 // 22-99 full house
            }
        }
        HandCategory::FourOfAKind | HandCategory::StraightFlush => 9,
    }
}

/// Computes the compact **A1** infoset key for a hand's canonically-sorted candidate settings.
///
/// Guaranteed never to equal `u64::MAX` (`game_store::EMPTY_KEY`).
pub fn infoset_key_a1(candidates: &[Setting]) -> u64 {
    debug_assert!(!candidates.is_empty());
    // Action 0 is the top approx_16_ev setting; Action 1 (if present) is the closest alternative.
    let s0 = &candidates[0];
    let n_act = (candidates.len().min(31)) as u64;
    let f0 = front_tier_a1(s0.front_rank); // 0..6 (3 bits)
    let m0 = mid_tier_a1(s0.mid_rank); // 0..7 (3 bits)
    let b0 = back_tier_a1(s0.back_rank); // 0..7 (3 bits)

    let (alt_dir, alt_gap) = if candidates.len() >= 2 {
        let s1 = &candidates[1];
        // 3 bits: which lines s1 improves over s0 (front / mid / back).
        let dir = u64::from(s1.front_rank > s0.front_rank)
            | (u64::from(s1.mid_rank > s0.mid_rank) << 1)
            | (u64::from(s1.back_rank > s0.back_rank) << 2);
        let diff = (approx_16_ev(s0) - approx_16_ev(s1)).max(0.0);
        let gap = if diff < 0.05 {
            0u64
        } else if diff < 0.15 {
            1
        } else if diff < 0.35 {
            2
        } else {
            3
        };
        (dir, gap)
    } else {
        (0, 0)
    };

    let s_max_f = candidates
        .iter()
        .max_by_key(|s| (s.front_rank, s.mid_rank, s.back_rank))
        .unwrap();
    let mf = front_tier_a1(s_max_f.front_rank); // 0..6 (3 bits)

    let has_natural = u64::from(candidates.iter().any(|s| s.natural != NaturalHand::None));

    // Pack into 24 bits + tag bit 1 so it is never EMPTY_KEY (u64::MAX).
    let key = 1u64
        | (n_act << 1)
        | (f0 << 6)
        | (m0 << 9)
        | (b0 << 12)
        | (alt_dir << 15)
        | (alt_gap << 18)
        | (mf << 20)
        | (has_natural << 23);
    debug_assert_ne!(key, u64::MAX);
    key
}

/// Computes the finer **A2** infoset key for LBR exploitability certification.
///
/// Guaranteed never to equal `u64::MAX` (`game_store::EMPTY_KEY`).
pub fn infoset_key_a2(candidates: &[Setting]) -> u64 {
    debug_assert!(!candidates.is_empty());
    let s0 = &candidates[0];
    let n_act = (candidates.len().min(31)) as u64;
    let f0 = front_tier_a2(s0.front_rank); // 0..10 (4 bits)
    let m0 = mid_tier_a2(s0.mid_rank); // 0..10 (4 bits)
    let b0 = back_tier_a2(s0.back_rank); // 0..10 (4 bits)

    let (f1, m1, b1, alt_gap) = if candidates.len() >= 2 {
        let s1 = &candidates[1];
        let diff = (approx_16_ev(s0) - approx_16_ev(s1)).max(0.0);
        let gap = if diff < 0.04 {
            0u64
        } else if diff < 0.12 {
            1
        } else if diff < 0.30 {
            2
        } else {
            3
        };
        (
            front_tier_a2(s1.front_rank),
            mid_tier_a2(s1.mid_rank),
            back_tier_a2(s1.back_rank),
            gap,
        )
    } else {
        (f0, m0, b0, 0)
    };

    let has_natural = u64::from(candidates.iter().any(|s| s.natural != NaturalHand::None));

    let key = 2u64
        | (n_act << 2)
        | (f0 << 7)
        | (m0 << 11)
        | (b0 << 15)
        | (f1 << 19)
        | (m1 << 23)
        | (b1 << 27)
        | (alt_gap << 31)
        | (has_natural << 33);
    debug_assert_ne!(key, u64::MAX);
    key
}

/// Fallback heuristic policy for unvisited infosets: selects the candidate maximizing `approx_16_ev`.
#[derive(Copy, Clone, Debug, Default)]
pub struct FallbackPolicy;

impl Policy for FallbackPolicy {
    fn action_probs(
        &self,
        _hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    ) {
        debug_assert_eq!(candidates.len(), out_probs.len());
        out_probs.fill(0.0);
        if candidates.is_empty() {
            return;
        }
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, s) in candidates.iter().enumerate() {
            let v = approx_16_ev(s);
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        out_probs[best_i] = 1.0;
    }
}

/// Generates candidates and selects actions according to `mode`.
#[inline]
pub fn legal_settings(
    hand: &[Card; HAND_SIZE],
    cfg: ScoringConfig,
    mode: ActionMode,
    out: &mut Vec<Setting>,
) {
    let pareto = cp_core::generate_pareto_candidates(hand, cfg);
    select_actions(&pareto, mode, out);
}

#[cfg(test)]
mod tests {
    use cp_core::{deal_hands, Xoshiro256PlusPlus};

    use super::*;

    #[test]
    fn abstract_and_full_pareto_invariants() {
        let mut rng = Xoshiro256PlusPlus::from_seed(77);
        let cfg = ScoringConfig::default();
        let mut abs_out = Vec::new();
        let mut full_out = Vec::new();

        for _ in 0..100 {
            let hands = deal_hands(4, &mut rng);
            for h in &hands {
                legal_settings(h, cfg, ActionMode::Abstract, &mut abs_out);
                legal_settings(h, cfg, ActionMode::FullPareto, &mut full_out);
                assert!(!abs_out.is_empty() && abs_out.len() <= MAX_ABSTRACT_ACTIONS);
                assert!(!full_out.is_empty() && full_out.len() <= MAX_FULL_PARETO_ACTIONS);
                let k1 = infoset_key_a1(&abs_out);
                let k2 = infoset_key_a2(&full_out);
                assert_ne!(k1, u64::MAX);
                assert_ne!(k2, u64::MAX);
            }
        }
    }
}
