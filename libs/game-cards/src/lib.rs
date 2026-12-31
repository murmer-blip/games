//! Compact standard 52-card playing-card representation and multi-deck shoe utilities.

#![forbid(unsafe_code)]

use std::fmt;

use game_rng::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

/// Standard 52-card deck size.
pub const DECK_SIZE: usize = 52;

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

    /// 1-based rank value in `1..=13` (`1 = 2 .. 13 = A`), reserving `0` for virtual kickers.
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

    /// Blackjack pip value in `1..=10` (`1 = Ace, 2..=9 = pip, 10 = T/J/Q/K`).
    #[inline]
    pub const fn blackjack_value(self) -> u8 {
        let r = self.rank();
        if r == 12 {
            1
        } else if r >= 8 {
            10
        } else {
            r + 2
        }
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

/// Returns an ordered standard 52-card deck.
#[inline]
pub fn standard_deck() -> [Card; DECK_SIZE] {
    let mut deck = [Card(0); DECK_SIZE];
    for (i, slot) in deck.iter_mut().enumerate() {
        *slot = Card(i as u8);
    }
    deck
}

/// Reusable multi-deck playing-card shoe backed by `Xoshiro256PlusPlus`.
#[derive(Clone, Debug)]
pub struct Shoe {
    cards: Vec<Card>,
    pos: usize,
    num_decks: u8,
}

impl Shoe {
    /// Creates an unshuffled multi-deck shoe (`num_decks >= 1`).
    pub fn new(num_decks: u8) -> Self {
        assert!(num_decks >= 1, "Shoe requires at least 1 deck");
        let mut cards = Vec::with_capacity(num_decks as usize * DECK_SIZE);
        for _ in 0..num_decks {
            for id in 0..DECK_SIZE as u8 {
                cards.push(Card(id));
            }
        }
        Self {
            cards,
            pos: 0,
            num_decks,
        }
    }

    /// Creates and immediately shuffles a multi-deck shoe.
    pub fn new_shuffled(num_decks: u8, rng: &mut Xoshiro256PlusPlus) -> Self {
        let mut shoe = Self::new(num_decks);
        shoe.shuffle(rng);
        shoe
    }

    /// Resets the shoe position to 0 and performs a full Fisher-Yates shuffle.
    #[inline]
    pub fn shuffle(&mut self, rng: &mut Xoshiro256PlusPlus) {
        self.pos = 0;
        rng.shuffle(&mut self.cards);
    }

    /// Number of decks in this shoe.
    #[inline]
    pub const fn num_decks(&self) -> u8 {
        self.num_decks
    }

    /// Total number of cards in this shoe (`num_decks * 52`).
    #[inline]
    pub fn total_cards(&self) -> usize {
        self.cards.len()
    }

    /// Number of undealt cards remaining in this shoe.
    #[inline]
    pub fn remaining(&self) -> usize {
        self.cards.len() - self.pos
    }

    /// Returns `true` if remaining cards are at or below `cut_card_remaining`.
    #[inline]
    pub fn needs_reshuffle(&self, cut_card_remaining: usize) -> bool {
        self.remaining() <= cut_card_remaining
    }

    /// Deals the next card from the shoe, auto-reshuffling if exhausted.
    #[inline]
    pub fn deal(&mut self, rng: &mut Xoshiro256PlusPlus) -> Card {
        if self.pos >= self.cards.len() {
            self.shuffle(rng);
        }
        let card = self.cards[self.pos];
        self.pos += 1;
        card
    }

    /// Partial Fisher-Yates draw of `n` cards from a fresh shoe without shuffling the full shoe.
    ///
    /// Resets `self.pos = 0` and guarantees the first `n` cards are uniformly sampled without
    /// replacement from the full `num_decks * 52` shoe, ideal for independent fresh-shoe rounds.
    #[inline]
    pub fn reset_fresh_round(&mut self) {
        self.pos = 0;
    }

    /// Deals one card using incremental Fisher-Yates from the remaining slice `cards[pos..]`.
    ///
    /// Combine with `reset_fresh_round()` at the start of each round for O(cards_dealt) fresh-shoe
    /// sampling (e.g., ~6 swaps per Blackjack round instead of 312).
    #[inline]
    pub fn deal_lazy(&mut self, rng: &mut Xoshiro256PlusPlus) -> Card {
        if self.pos >= self.cards.len() {
            self.pos = 0;
        }
        let rem = self.cards.len() - self.pos;
        let offset = rng.gen_range_u64(rem as u64) as usize;
        self.cards.swap(self.pos, self.pos + offset);
        let card = self.cards[self.pos];
        self.pos += 1;
        card
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_encoding_and_blackjack_values() {
        let two_c = Card::new(0, 0);
        assert_eq!(two_c.to_string(), "2c");
        assert_eq!(two_c.blackjack_value(), 2);

        let ten_s = Card::new(8, 3);
        assert_eq!(ten_s.to_string(), "Ts");
        assert_eq!(ten_s.blackjack_value(), 10);

        let king_h = Card::new(11, 2);
        assert_eq!(king_h.to_string(), "Kh");
        assert_eq!(king_h.blackjack_value(), 10);

        let ace_d = Card::new(12, 1);
        assert_eq!(ace_d.to_string(), "Ad");
        assert_eq!(ace_d.blackjack_value(), 1);
        assert_eq!(ace_d.rank1(), 13);
    }

    #[test]
    fn shoe_composition_and_lazy_dealing() {
        let mut rng = Xoshiro256PlusPlus::from_seed(42);
        let mut shoe = Shoe::new_shuffled(6, &mut rng);
        assert_eq!(shoe.total_cards(), 312);
        assert_eq!(shoe.remaining(), 312);

        let mut counts = [0u32; 11];
        for _ in 0..312 {
            let c = shoe.deal(&mut rng);
            counts[c.blackjack_value() as usize] += 1;
        }
        assert_eq!(shoe.remaining(), 0);
        for &cnt in &counts[1..=9] {
            assert_eq!(cnt, 24);
        }
        assert_eq!(counts[10], 96);

        // Lazy dealing over a full 1-deck shoe deals every card exactly once.
        let mut lazy = Shoe::new(1);
        lazy.reset_fresh_round();
        let mut seen = 0u64;
        for _ in 0..52 {
            let c = lazy.deal_lazy(&mut rng);
            assert_eq!(seen & c.bit(), 0);
            seen |= c.bit();
        }
        assert_eq!(seen.count_ones(), 52);
    }
}
