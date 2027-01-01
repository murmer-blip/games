//! Chinese Poker 13-card dealing helpers built on shared `game-cards`.

pub use game_cards::{standard_deck, Card, DECK_SIZE};
use game_rng::Xoshiro256PlusPlus;

/// Cards dealt per player in standard Chinese Poker.
pub const HAND_SIZE: usize = 13;

/// Deals `num_players` disjoint 13-card hands (`2 <= num_players <= 4`), each sorted descending by card ID.
pub fn deal_hands(num_players: usize, rng: &mut Xoshiro256PlusPlus) -> [[Card; HAND_SIZE]; 4] {
    debug_assert!((2..=4).contains(&num_players));
    let mut deck = standard_deck();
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
