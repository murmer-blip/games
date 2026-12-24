//! Generic External-Sampling MCCFR engine with Linear-CFR epochs and Kuhn poker reference.

#![forbid(unsafe_code)]

pub mod es_mccfr;
pub mod game;
pub mod kuhn;
pub mod regret;

pub use es_mccfr::{run_es_mccfr, MccfrConfig, MccfrRunStats};
pub use game::{build_capped_pool, clamp_solver_threads, Game, MAX_SOLVER_THREADS};
pub use kuhn::{
    evaluate_kuhn, extract_kuhn_strategy, KuhnAction, KuhnCard, KuhnEval, KuhnPoker, KuhnState,
    KuhnStrategy, KUHN_GAME_VALUE_P0, KUHN_NUM_INFOSETS,
};
pub use regret::{
    fill_uniform, linear_cfr_scale_factor, normalize_or_uniform, normalize_strategy,
    regret_matching,
};
