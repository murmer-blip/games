//! Ultra-fast exact 5-card and 3-card poker hand evaluators with unified monotonic rank keys.

use serde::{Deserialize, Serialize};

use crate::card::Card;

/// Standard poker hand category (`0..=8`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum HandCategory {
    HighCard = 0,
    OnePair = 1,
    TwoPair = 2,
    ThreeOfAKind = 3,
    Straight = 4,
    Flush = 5,
    FullHouse = 6,
    FourOfAKind = 7,
    StraightFlush = 8,
}

impl HandCategory {
    pub const COUNT: usize = 9;

    #[inline]
    pub const fn from_rank_key(key: u32) -> Self {
        match key >> 20 {
            0 => Self::HighCard,
            1 => Self::OnePair,
            2 => Self::TwoPair,
            3 => Self::ThreeOfAKind,
            4 => Self::Straight,
            5 => Self::Flush,
            6 => Self::FullHouse,
            7 => Self::FourOfAKind,
            _ => Self::StraightFlush,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HighCard => "HighCard",
            Self::OnePair => "OnePair",
            Self::TwoPair => "TwoPair",
            Self::ThreeOfAKind => "Trips",
            Self::Straight => "Straight",
            Self::Flush => "Flush",
            Self::FullHouse => "FullHouse",
            Self::FourOfAKind => "Quads",
            Self::StraightFlush => "StraightFlush",
        }
    }
}

/// Extracts the primary rank (`1..=13`, i.e. `2..=A`) from a rank key.
#[inline]
pub const fn rank_key_primary(key: u32) -> u8 {
    ((key >> 16) & 0xF) as u8
}

/// Evaluates a 3-card Front hand (High Card, One Pair, or Three of a Kind — no straights or flushes).
///
/// Virtual 4th and 5th kickers are encoded as `0` (strictly below `2` which is `1`), so comparing
/// `eval_5card(middle) >= eval_3card(front)` is exact for Chinese Poker's `Middle >= Front` rule.
#[inline]
pub fn eval_3card(cards: [Card; 3]) -> u32 {
    let mut r0 = cards[0].rank1();
    let mut r1 = cards[1].rank1();
    let mut r2 = cards[2].rank1();

    // Sort descending: r0 >= r1 >= r2
    if r0 < r1 {
        std::mem::swap(&mut r0, &mut r1);
    }
    if r1 < r2 {
        std::mem::swap(&mut r1, &mut r2);
    }
    if r0 < r1 {
        std::mem::swap(&mut r0, &mut r1);
    }

    if r0 == r2 {
        // Three of a kind
        (3u32 << 20) | (r0 << 16)
    } else if r0 == r1 {
        // Pair on r0, kicker r2
        (1u32 << 20) | (r0 << 16) | (r2 << 12)
    } else if r1 == r2 {
        // Pair on r1, kicker r0
        (1u32 << 20) | (r1 << 16) | (r0 << 12)
    } else {
        // High card
        (r0 << 16) | (r1 << 12) | (r2 << 8)
    }
}

/// Checks if a 13-bit rank mask (bit 0 = 2 .. bit 12 = A) is a 5-card straight.
/// Returns `Some(high_rank1)` where `5-high` wheel returns `4` and `A-high` returns `13`.
#[inline]
const fn straight_high_from_mask(mask: u16) -> Option<u32> {
    // Wheel A-2-3-4-5: bits 12, 0, 1, 2, 3 -> 0b1_0000_0000_1111 = 0x100F
    if mask == 0x100F {
        return Some(4); // 5-high (rank1 of '5' is 4)
    }
    let tz = mask.trailing_zeros();
    if (mask >> tz) == 0b1_1111 {
        // Highest bit is tz + 4; 1-based rank is tz + 5.
        Some(tz + 5)
    } else {
        None
    }
}

/// Evaluates a standard 5-card poker hand, returning a monotonic `u32` rank key.
#[inline]
pub fn eval_5card(cards: [Card; 5]) -> u32 {
    let s0 = cards[0].suit();
    let is_flush = s0 == cards[1].suit()
        && s0 == cards[2].suit()
        && s0 == cards[3].suit()
        && s0 == cards[4].suit();

    let mut counts = [0u8; 13];
    let mut rank_mask = 0u16;
    for c in cards {
        let r = c.rank() as usize;
        counts[r] += 1;
        rank_mask |= 1u16 << r;
    }

    let unique = rank_mask.count_ones();
    if unique == 5 {
        if let Some(high) = straight_high_from_mask(rank_mask) {
            let cat = if is_flush { 8u32 } else { 4u32 };
            return (cat << 20) | (high << 16);
        }
        // Pack 5 distinct ranks descending.
        let mut packed = 0u32;
        let mut m = rank_mask;
        for _ in 0..5 {
            let top = 15 - m.leading_zeros();
            m &= !(1u16 << top);
            packed = (packed << 4) | (top + 1);
        }
        let cat = if is_flush { 5u32 } else { 0u32 };
        return (cat << 20) | packed;
    }

    // Paired hand: extract quad, trip, pairs, singles in descending rank order.
    let mut quad = 0u32;
    let mut trip = 0u32;
    let mut pair_hi = 0u32;
    let mut pair_lo = 0u32;
    let mut singles = [0u32; 3];
    let mut n_singles = 0usize;

    let mut m = rank_mask;
    while m != 0 {
        let r = (15 - m.leading_zeros()) as usize;
        m &= !(1u16 << r);
        let r1 = (r + 1) as u32;
        match counts[r] {
            4 => quad = r1,
            3 => trip = r1,
            2 => {
                if pair_hi == 0 {
                    pair_hi = r1;
                } else {
                    pair_lo = r1;
                }
            }
            1 => {
                singles[n_singles] = r1;
                n_singles += 1;
            }
            _ => unreachable!(),
        }
    }

    if quad != 0 {
        (7u32 << 20) | (quad << 16) | (singles[0] << 12)
    } else if trip != 0 && pair_hi != 0 {
        (6u32 << 20) | (trip << 16) | (pair_hi << 12)
    } else if trip != 0 {
        (3u32 << 20) | (trip << 16) | (singles[0] << 12) | (singles[1] << 8)
    } else if pair_lo != 0 {
        (2u32 << 20) | (pair_hi << 16) | (pair_lo << 12) | (singles[0] << 8)
    } else {
        (1u32 << 20)
            | (pair_hi << 16)
            | (singles[0] << 12)
            | (singles[1] << 8)
            | (singles[2] << 4)
    }
}

/// Checks if a 5-card rank key is a Royal Flush (`A`-high Straight Flush).
#[inline]
pub const fn is_royal_flush(rank_key: u32) -> bool {
    rank_key == ((8u32 << 20) | (13u32 << 16))
}
