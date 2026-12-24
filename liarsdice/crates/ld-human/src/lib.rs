//! Human-memorizable strategy family `H(theta)` (H1, H2, H3), blueprint seeding/distillation,
//! coordinate search optimization with successive halving and paired CRN, LBR exploitability
//! selection, universal cross-P optimization, and JSON export.

#![forbid(unsafe_code)]

pub mod distill;
pub mod family;
pub mod optimize;

pub use distill::{seed_from_blueprint, SeedConfig};
pub use family::{
    default_b_pure, default_b_wild, round_half, HumanLevel, HumanParams, HumanPolicy,
    UniversalHumanParams, BOUNDARY_EPS,
};
pub use optimize::{
    evaluate_human_level, optimize_human_for_p, optimize_universal_human, write_human_json,
    HumanLevelResult, HumanReport, OptimizeConfig,
};
