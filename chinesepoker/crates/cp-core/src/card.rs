//! Compact 52-card representation and deck dealing helpers.

use std::fmt;

use game_rng::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

/// Standard 52-card deck size.
pub const DECK_SIZE: usize = 52;
/// Cards dealt per player in standard Chinese Poker.
pub const HAND_SIZE: usize = 13;

/// Compact card identifier in `0..52`.
///
/// Encoding: `id = rank * 4 + suit`, where:
/// - `rank` in `0..13` (`0 = 2, 1 = 3, ..., 8 = T, 9 = J, 10 = Q, 11 = K, 12 = A`)
/// - `suit` in `0..4` (`0 = c, 1 = d, 2 = h, 3 = s`)
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Default, Serialize, Deserialize)]
pub struct Card(pub u8);

impl Card {
    #[inline]
    pub const fn new(rank: u8, suit: u8) -> Self {
        debug_assert!(rank < 13 && suit < 4);
        Self(rank * 4 + suit)
    }

    #[inline]
    pub const fn from_id(id: u8) -> Self {
        debug_assert!(id < 52);
        Self(id)
    }

    /// Rank in `0..13` (`0 = 2 .. 12 = A`).
    #[inline]
    pub const fn rank(self) -> u8 {
        self.0 >> 2
    }

    /// 1-based rank value in `1..=13` (`1 = 2 .. 13 = A`), reserving `0` for virtual 3-card kickers.
    #[inline]
    pub const fn rank1(self) -> u32 {
        ((self.0 >> 2) + 1) as u32
    }

    /// Suit in `0..4`.
    #[inline]
    pub const fn suit(self) -> u8 {
        self.0 & 3
    }

    /// Bitmask with a single bit set at `self.0` (`u64` deck bitset).
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }
}

const RANK_CHARS: [char; 13] = [
    '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
];
const SUIT_CHARS: [char; 4] = ['c', 'd', 'h', 's'];

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}{}",
            RANK_CHARS[self.rank() as usize],
            SUIT_CHARS[self.suit() as usize]
        )
    }
}

impl fmt::Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Deals `num_players` disjoint 13-card hands (`2 <= num_players <= 4`), each sorted descending by card ID.
pub fn deal_hands(num_players: usize, rng: &mut Xoshiro256PlusPlus) -> [[Card; HAND_SIZE]; 4] {
    debug_assert!((2..=4).contains(&num_players));
    let mut deck = [Card(0); DECK_SIZE];
    for (i, slot) in deck.iter_mut().enumerate() {
        *slot = Card(i as u8);
    }
    let cards_needed = num_players * HAND_SIZE;
    // Partial Fisher-Yates shuffle for only the cards needed.
    for i in 0..cards_needed {
        let j = i + rng.gen_range_u64((DECK_SIZE - i) as u64) as usize;
        deck.swap(i, j);
    }

    let mut hands = [[Card(0); HAND_SIZE]; 4];
    for (p, hand) in hands.iter_mut().enumerate().take(num_players) {
        hand.copy_from_slice(&deck[p * HAND_SIZE..(p + 1) * HAND_SIZE]);
        hand.sort_unstable_by(|a, b| b.cmp(a));
    }
    hands
}

/// Deals a single 13-card opponent hand from the remaining 39 cards not present in `excluded_mask`.
pub fn deal_opponent_hand_excluding(
    excluded_mask: u64,
    rng: &mut Xoshiro256PlusPlus,
) -> [Card; HAND_SIZE] {
    let mut pool = [Card(0); DECK_SIZE - HAND_SIZE];
    let mut len = 0usize;
    for id in 0..DECK_SIZE as u8 {
        if (excluded_mask & (1u64 << id)) == 0 {
            pool[len] = Card(id);
            len += 1;
        }
    }
    debug_assert_eq!(len, DECK_SIZE - HAND_SIZE);
    for i in 0..HAND_SIZE {
        let j = i + rng.gen_range_u64((len - i) as u64) as usize;
        pool.swap(i, j);
    }
    let mut hand = [Card(0); HAND_SIZE];
    hand.copy_from_slice(&pool[..HAND_SIZE]);
    hand.sort_unstable_by(|a, b| b.cmp(a));
    hand
}

/// Computes the 52-bit mask of a 13-card hand.
#[inline]
pub fn hand_mask(hand: &[Card; HAND_SIZE]) -> u64 {
    let mut m = 0u64;
    for &c in hand {
        m |= c.bit();
    }
    m
}
