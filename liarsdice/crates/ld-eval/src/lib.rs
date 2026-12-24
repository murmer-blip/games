//! Parallel self-play evaluation, paired CRN comparisons, Learned Best Response (LBR),
//! off-equilibrium cross-play, and JSON/CSV strategy exporters for Liar's Dice.

#![forbid(unsafe_code)]

pub mod lbr;
pub mod selfplay;
pub mod stats;

pub use lbr::{
    certify_policy_lbr, certify_policy_lbr_hit_aware, train_lbr_seat, train_lbr_seat_hit_aware,
    LbrConfig, LbrPolicy, LbrReport, LbrSeatResult, LBR_HARD_GAIN_THRESHOLD, LBR_LOWER_BOUND_NOTE,
    LBR_TARGET_GAIN_THRESHOLD,
};
pub use selfplay::{
    evaluate_candidate_vs_field_crn_fast, evaluate_one_vs_field_all_seats_crn,
    evaluate_one_vs_field_all_seats_crn_hit_aware, evaluate_seat_crn, evaluate_seat_crn_hit_aware,
    simulate_blueprint_selfplay, simulate_blueprint_selfplay_with_telemetry, simulate_selfplay,
    simulate_selfplay_hit_aware, simulate_selfplay_with_telemetry, AllSeatsCrnResult,
    CallCurveEntry, CrnComparison, HitAwarePolicy, PlainPolicy, RaiseEntry, SelfPlayStats,
    TelemetryTables, Z_95,
};
pub use stats::{
    run_crossplay, write_call_curve_csv, write_crossplay_json, write_open_vs_next_json,
    write_opening_csv, write_raise_csv, write_summary_json, AlwaysMinRaisePolicy, CrossPlayReport,
    CrossPlayScenario, HonestOnlyPolicy, ManiacPolicy, OpenVsNextComparison, SummaryExport,
};
