//! Production CLI library for the Liar's Dice CFR solver, LBR certifier, evaluator,
//! human strategy optimizer, and loser-opens continuation experiment.

#![forbid(unsafe_code)]

pub mod cmd_calibrate;
pub mod cmd_continuation;
pub mod cmd_eval;
pub mod cmd_human;
pub mod cmd_solve;
pub mod cmd_tiny;
pub mod io;

use anyhow::Result;
use clap::{Parser, Subcommand};

pub use cmd_calibrate::{run_calibrate, CalibrateArgs, CalibrationReport};
pub use cmd_continuation::{
    run_continuation, solve_continuation_values, ContinuationArgs, ContinuationReport,
};
pub use cmd_eval::{
    run_compare_models, run_eval, run_lbr, CompareModelsArgs, EvalArgs, LbrArgs,
};
pub use cmd_human::{run_human, HumanArgs, UniversalHumanReport};
pub use cmd_solve::{run_solve, SolveArgs, SolveSummary};
pub use cmd_tiny::{run_tiny, TinyArgs, TinyVerificationReport};
pub use io::{AbstractionArg, CallModelArg};

/// Production CLI for solving, certifying, evaluating, and distilling Liar's Dice blueprints.
#[derive(Parser, Debug, Clone)]
#[command(name = "ld-cli", version, about = "Liar's Dice MCCFR solver and analysis suite")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug, Clone)]
pub enum Command {
    /// Phase 0 exact & MCCFR verification (Kuhn poker, Tiny T2, Tiny T3 OpenCw & NextOnly, LBR vs Exact BR).
    Tiny(TinyArgs),

    /// Phase 1 hardware calibration & 12h/15h compute budget projection (P=4 & P=8 A1 Dense + A2 LBR).
    Calibrate(CalibrateArgs),

    /// Train or resume an A1 Dense or A2 Hash ES-MCCFR blueprint with periodic quiescent checkpoints.
    Solve(SolveArgs),

    /// Certify a trained blueprint via per-seat Learned Best Response (LBR) with paired CRN.
    Lbr(LbrArgs),

    /// Run self-play telemetry, off-equilibrium cross-play, and export summary JSON + CSV tables.
    Eval(EvalArgs),

    /// Compare OpenCw vs NextOnly SummaryExport JSONs for the same player count P.
    CompareModels(CompareModelsArgs),

    /// Optimize per-P and universal human-memorizable H(theta) strategies (H1, H2, H3).
    Human(HumanArgs),

    /// Run the Fable §3.3 / §5.3 loser-opens seat-continuation fixed-point experiment.
    Continuation(ContinuationArgs),
}

/// Dispatches a parsed `Cli` command.
pub fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Tiny(ref args) => run_tiny(args),
        Command::Calibrate(ref args) => run_calibrate(args),
        Command::Solve(ref args) => run_solve(args),
        Command::Lbr(ref args) => run_lbr(args),
        Command::Eval(ref args) => run_eval(args),
        Command::CompareModels(ref args) => run_compare_models(args),
        Command::Human(ref args) => run_human(args),
        Command::Continuation(ref args) => run_continuation(args),
    }
}
