//! Canonical Liar's Dice round state machine, `game_cfr::Game` implementation, and blueprint policy.

#![forbid(unsafe_code)]

pub mod policy;
pub mod state;
pub mod traverse;

pub use policy::{BlueprintPolicy, StoreRef};
pub use state::{step_state, LiarsDiceState, Phase};
pub use traverse::{
    compute_config_hash, create_a1_dense_table, encode_full_history_key, recommended_a1_capacity,
    recommended_a1_capacity_for_mode, ContinuationPayoff, KeyMode, LiarsDiceGame,
};
