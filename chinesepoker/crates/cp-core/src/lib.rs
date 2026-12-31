//! Core Chinese Poker rules, exact 3-card and 5-card hand evaluation, 1-6 scoring,
//! and fast Pareto-undominated candidate setting generation.

#![forbid(unsafe_code)]

pub mod candidates;
pub mod card;
pub mod eval;
pub mod scoring;

pub use candidates::generate_pareto_candidates;
pub use card::{deal_hands, deal_opponent_hand_excluding, hand_mask, Card, DECK_SIZE, HAND_SIZE};
pub use eval::{eval_3card, eval_5card, is_royal_flush, rank_key_primary, HandCategory};
pub use game_rng::{derive_seed, SplitMix64, Xoshiro256PlusPlus};
pub use scoring::{
    detect_natural, score_pair, score_pair_detailed, score_table, setting_royalty_units,
    NaturalHand, PairOutcome, ScoringConfig, Setting,
};

/// Generic policy trait for choosing a setting distribution over a hand's candidate settings.
pub trait Policy: Sync {
    /// Writes a probability distribution over `candidates` into `out_probs` (`out_probs.len() == candidates.len()`).
    fn action_probs(
        &self,
        hand: &[Card; HAND_SIZE],
        candidates: &[Setting],
        out_probs: &mut [f64],
    );
}
