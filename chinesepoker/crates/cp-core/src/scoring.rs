//! Chinese Poker setting representation, 1-6 scoring, foul rules, and optional royalties/naturals.

use serde::{Deserialize, Serialize};

use crate::card::{Card, HAND_SIZE};
use crate::eval::{eval_3card, eval_5card, is_royal_flush, rank_key_primary, HandCategory};

/// Scoring configuration.
///
/// Default is Standard Chinese Poker **1–6 scoring** with **royalties OFF** and **naturals OFF**.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct ScoringConfig {
    /// Optional Classic/American royalties bonus table (disabled by default).
    pub royalties: bool,
    /// Optional Natural 13-card hands (Dragon, Three Flushes, Three Straights, Six Pairs; disabled by default).
    pub naturals: bool,
}

/// Natural 13-card hand classification (only used when `ScoringConfig::naturals == true`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum NaturalHand {
    None = 0,
    SixPairs = 1,
    ThreeStraights = 2,
    ThreeFlushes = 3,
    Dragon = 4,
}

impl NaturalHand {
    /// Bonus units per opponent for a declared natural (when `--naturals` is enabled).
    #[inline]
    pub const fn bonus_units(self) -> i32 {
        match self {
            Self::None => 0,
            Self::SixPairs | Self::ThreeStraights | Self::ThreeFlushes => 3,
            Self::Dragon => 13,
        }
    }
}

/// A complete 13-card Chinese Poker setting (`Front = 3, Middle = 5, Back = 5`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Setting {
    pub front: [Card; 3],
    pub middle: [Card; 5],
    pub back: [Card; 5],
    pub front_rank: u32,
    pub mid_rank: u32,
    pub back_rank: u32,
    pub fouled: bool,
    pub natural: NaturalHand,
}

impl Setting {
    /// Constructs a `Setting` from `(front, middle, back)` and evaluates ranks & foul status.
    #[inline]
    pub fn new(front: [Card; 3], middle: [Card; 5], back: [Card; 5]) -> Self {
        let front_rank = eval_3card(front);
        let mid_rank = eval_5card(middle);
        let back_rank = eval_5card(back);
        let fouled = back_rank < mid_rank || mid_rank < front_rank;
        Self {
            front,
            middle,
            back,
            front_rank,
            mid_rank,
            back_rank,
            fouled,
            natural: NaturalHand::None,
        }
    }

    /// Constructs a `Setting` with precomputed ranks (for fast inner loops).
    #[inline]
    pub const fn from_parts(
        front: [Card; 3],
        middle: [Card; 5],
        back: [Card; 5],
        front_rank: u32,
        mid_rank: u32,
        back_rank: u32,
    ) -> Self {
        let fouled = back_rank < mid_rank || mid_rank < front_rank;
        Self {
            front,
            middle,
            back,
            front_rank,
            mid_rank,
            back_rank,
            fouled,
            natural: NaturalHand::None,
        }
    }

    #[inline]
    pub const fn front_category(&self) -> HandCategory {
        HandCategory::from_rank_key(self.front_rank)
    }

    #[inline]
    pub const fn mid_category(&self) -> HandCategory {
        HandCategory::from_rank_key(self.mid_rank)
    }

    #[inline]
    pub const fn back_category(&self) -> HandCategory {
        HandCategory::from_rank_key(self.back_rank)
    }
}

/// Checks whether `rank_counts` (summing to 13) can be partitioned into two 5-card straights
/// and one 3-card straight (where Ace can be low in A-2-3 or A-2-3-4-5, or high in Q-K-A / T-J-Q-K-A).
fn is_three_straights(rank_counts: &[u8; 13]) -> bool {
    const STRAIGHT_5: [[usize; 5]; 10] = [
        [12, 0, 1, 2, 3], // A-2-3-4-5
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
        [3, 4, 5, 6, 7],
        [4, 5, 6, 7, 8],
        [5, 6, 7, 8, 9],
        [6, 7, 8, 9, 10],
        [7, 8, 9, 10, 11],
        [8, 9, 10, 11, 12], // T-J-Q-K-A
    ];
    const STRAIGHT_3: [[usize; 3]; 12] = [
        [12, 0, 1], // A-2-3
        [0, 1, 2],
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [4, 5, 6],
        [5, 6, 7],
        [6, 7, 8],
        [7, 8, 9],
        [8, 9, 10],
        [9, 10, 11],
        [10, 11, 12], // Q-K-A
    ];

    for (i, s1) in STRAIGHT_5.iter().enumerate() {
        if !s1.iter().all(|&r| rank_counts[r] >= 1) {
            continue;
        }
        let mut rem1 = *rank_counts;
        for &r in s1 {
            rem1[r] -= 1;
        }
        for s2 in &STRAIGHT_5[i..] {
            if !s2.iter().all(|&r| rem1[r] >= 1) {
                continue;
            }
            let mut rem2 = rem1;
            for &r in s2 {
                rem2[r] -= 1;
            }
            for s3 in &STRAIGHT_3 {
                if s3.iter().all(|&r| rem2[r] >= 1) {
                    return true;
                }
            }
        }
    }
    false
}

/// Detects whether a 13-card hand qualifies for a Natural (only used when `cfg.naturals` is enabled).
pub fn detect_natural(hand: &[Card; HAND_SIZE]) -> NaturalHand {
    let mut rank_counts = [0u8; 13];
    let mut suit_counts = [0u8; 4];
    for &c in hand {
        rank_counts[c.rank() as usize] += 1;
        suit_counts[c.suit() as usize] += 1;
    }

    // Dragon: all 13 ranks present once.
    if rank_counts.iter().all(|&c| c == 1) {
        return NaturalHand::Dragon;
    }

    // Three Flushes: suit counts can be partitioned into {3, 5, 5}.
    // Possible multisets of non-zero suit counts: {13}, {10, 3}, {8, 5}, {5, 5, 3}.
    let mut sc = suit_counts;
    sc.sort_unstable();
    let is_three_flushes = matches!(
        sc,
        [0, 0, 0, 13] | [0, 0, 3, 10] | [0, 0, 5, 8] | [0, 3, 5, 5]
    );
    if is_three_flushes {
        return NaturalHand::ThreeFlushes;
    }

    // Three Straights: 13 cards partitionable into (5-card straight, 5-card straight, 3-card straight).
    if is_three_straights(&rank_counts) {
        return NaturalHand::ThreeStraights;
    }

    // Six Pairs: 6 pairs (or 4 pairs + 1 quad, etc.) -> sum(count / 2) == 6.
    let pairs: u8 = rank_counts.iter().map(|&c| c / 2).sum();
    if pairs == 6 {
        return NaturalHand::SixPairs;
    }

    NaturalHand::None
}

/// Optional Classic Chinese Poker royalty bonus for a non-fouled setting (only active when `cfg.royalties == true`).
///
/// Classic royalty schedule:
/// - Front: Trips +3 (66+ pairs are NOT royaltied in classic 1-6; Trips in front = +3).
/// - Middle: Full House +2, Quads +8, Straight Flush +10, Royal Flush +20.
/// - Back: Quads +4, Straight Flush +5, Royal Flush +10.
#[inline]
pub fn setting_royalty_units(s: &Setting) -> i32 {
    if s.fouled {
        return 0;
    }
    let mut total = 0i32;

    // Front royalties: Three of a Kind (+3)
    if s.front_category() == HandCategory::ThreeOfAKind {
        total += 3;
    }

    // Middle royalties
    match s.mid_category() {
        HandCategory::FullHouse => total += 2,
        HandCategory::FourOfAKind => total += 8,
        HandCategory::StraightFlush => {
            if is_royal_flush(s.mid_rank) {
                total += 20;
            } else {
                total += 10;
            }
        }
        _ => {}
    }

    // Back royalties
    match s.back_category() {
        HandCategory::FourOfAKind => total += 4,
        HandCategory::StraightFlush => {
            if is_royal_flush(s.back_rank) {
                total += 10;
            } else {
                total += 5;
            }
        }
        _ => {}
    }

    // Note: rank_key_primary unused warning prevention if needed
    let _ = rank_key_primary;
    total
}

/// Pairwise line comparison result (`+1`, `0`, `-1`).
#[inline]
fn cmp_line(a: u32, b: u32) -> i32 {
    match a.cmp(&b) {
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
    }
}

/// Detailed pairwise showdown breakdown between player `a` and player `b` (from `a`'s perspective).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PairOutcome {
    pub front: i32,
    pub middle: i32,
    pub back: i32,
    pub scooped_by_a: bool,
    pub scooped_by_b: bool,
    pub total_units: i32,
}

/// Computes exact pairwise score from `a`'s perspective against `b`.
///
/// Standard 1–6 scoring (when `cfg.royalties == false && cfg.naturals == false`):
/// - Foul vs Foul: `0`
/// - Foul vs Valid: `-6` (valid player gets `+6`)
/// - Valid vs Valid: `front + middle + back` (`+1/-1/0` each), plus `+3` if `a` wins all 3 lines
///   (total `+6`), or `-3` if `b` wins all 3 lines (total `-6`).
#[inline]
pub fn score_pair_detailed(a: &Setting, b: &Setting, cfg: ScoringConfig) -> PairOutcome {
    if cfg.naturals && (a.natural != NaturalHand::None || b.natural != NaturalHand::None) {
        let units = match a.natural.cmp(&b.natural) {
            std::cmp::Ordering::Greater => a.natural.bonus_units(),
            std::cmp::Ordering::Less => -b.natural.bonus_units(),
            std::cmp::Ordering::Equal => 0,
        };
        return PairOutcome {
            front: 0,
            middle: 0,
            back: 0,
            scooped_by_a: false,
            scooped_by_b: false,
            total_units: units,
        };
    }

    match (a.fouled, b.fouled) {
        (true, true) => PairOutcome {
            front: 0,
            middle: 0,
            back: 0,
            scooped_by_a: false,
            scooped_by_b: false,
            total_units: 0,
        },
        (true, false) => {
            let roy = if cfg.royalties {
                -setting_royalty_units(b)
            } else {
                0
            };
            PairOutcome {
                front: -1,
                middle: -1,
                back: -1,
                scooped_by_a: false,
                scooped_by_b: true,
                total_units: -6 + roy,
            }
        }
        (false, true) => {
            let roy = if cfg.royalties {
                setting_royalty_units(a)
            } else {
                0
            };
            PairOutcome {
                front: 1,
                middle: 1,
                back: 1,
                scooped_by_a: true,
                scooped_by_b: false,
                total_units: 6 + roy,
            }
        }
        (false, false) => {
            let f = cmp_line(a.front_rank, b.front_rank);
            let m = cmp_line(a.mid_rank, b.mid_rank);
            let bk = cmp_line(a.back_rank, b.back_rank);
            let sum = f + m + bk;
            let scooped_by_a = f == 1 && m == 1 && bk == 1;
            let scooped_by_b = f == -1 && m == -1 && bk == -1;
            let scoop_bonus = if scooped_by_a {
                3
            } else if scooped_by_b {
                -3
            } else {
                0
            };
            let roy = if cfg.royalties {
                setting_royalty_units(a) - setting_royalty_units(b)
            } else {
                0
            };
            PairOutcome {
                front: f,
                middle: m,
                back: bk,
                scooped_by_a,
                scooped_by_b,
                total_units: sum + scoop_bonus + roy,
            }
        }
    }
}

/// Fast pairwise score from `a`'s perspective against `b` (units).
#[inline]
pub fn score_pair(a: &Setting, b: &Setting, cfg: ScoringConfig) -> i32 {
    score_pair_detailed(a, b, cfg).total_units
}

/// Computes total zero-sum payoff for each player in a `num_players`-player showdown (`2..=4`).
#[inline]
pub fn score_table(settings: &[Setting], cfg: ScoringConfig) -> [i32; 4] {
    let p = settings.len();
    debug_assert!((2..=4).contains(&p));
    let mut totals = [0i32; 4];
    for i in 0..p {
        for j in (i + 1)..p {
            let s = score_pair(&settings[i], &settings[j], cfg);
            totals[i] += s;
            totals[j] -= s;
        }
    }
    totals
}
