//! Common I/O, blueprint loading, memory reporting, and argument parsing helpers for `ld-cli`.

use std::path::Path;

use anyhow::{bail, Context, Result};
pub use game_eval::{
    ensure_parent_dir, read_process_rss_mb, write_file_atomic_with, write_json_atomic,
};
pub use game_store::{dense_table_memory_bytes, hash_table_memory_bytes};
use game_store::{
    load_dense, load_hash, CheckpointHeader, DenseTable, HashTable, InfoSetStore, StoreStats,
};
use ld_abs::ActionMode;
use ld_core::{CallModel, Policy, Rules};
use ld_eval::{
    certify_policy_lbr_hit_aware, simulate_blueprint_selfplay,
    simulate_blueprint_selfplay_with_telemetry, LbrConfig, LbrReport, SelfPlayStats,
    TelemetryTables,
};
use ld_game::{BlueprintPolicy, KeyMode, LiarsDiceGame};
use serde::Serialize;

/// Abstraction tier selectable from the CLI.
#[derive(Copy, Clone, Debug, Eq, PartialEq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AbstractionArg {
    /// Dense bijective A1 abstraction backed by `DenseTable`.
    A1,
    /// Open-addressing A2 abstraction backed by `HashTable`.
    A2,
}

impl AbstractionArg {
    #[inline]
    pub const fn to_key_mode(self) -> KeyMode {
        match self {
            Self::A1 => KeyMode::A1Dense,
            Self::A2 => KeyMode::A2Hash,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A1 => "a1",
            Self::A2 => "a2",
        }
    }
}

/// Call model selectable from the CLI.
#[derive(Copy, Clone, Debug, Eq, PartialEq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CallModelArg {
    /// Clockwise out-of-turn calling (`CallModel::OpenCw`).
    Open,
    /// Strict next-player-only calling (`CallModel::NextOnly`).
    Next,
}

impl CallModelArg {
    #[inline]
    pub const fn to_call_model(self) -> CallModel {
        match self {
            Self::Open => CallModel::OpenCw,
            Self::Next => CallModel::NextOnly,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Next => "next",
        }
    }
}

/// Loaded blueprint policy supporting both `A1Dense` (`DenseTable`) and `A2Hash` (`HashTable`)
/// while retaining concrete monomorphized access for hit-aware self-play and LBR certification.
pub enum LoadedBlueprint {
    Dense(BlueprintPolicy<DenseTable>, CheckpointHeader),
    Hash(BlueprintPolicy<HashTable>, CheckpointHeader),
}

impl LoadedBlueprint {
    /// Loads a blueprint checkpoint from `path`, validating its `StoreKind` and `config_hash`
    /// against `(rules, abstraction, ActionMode::Abstract)`.
    pub fn load(path: &Path, rules: Rules, abstraction: AbstractionArg) -> Result<Self> {
        let key_mode = abstraction.to_key_mode();
        let game = LiarsDiceGame::new(rules, key_mode, ActionMode::Abstract);
        let expected_hash = game.config_hash();

        match abstraction {
            AbstractionArg::A1 => {
                let (table, header) = load_dense(path, expected_hash).with_context(|| {
                    format!(
                        "failed to load A1 DenseTable blueprint {} (P={}, {:?}, expected config_hash={expected_hash:#018x})",
                        path.display(),
                        rules.p,
                        rules.call_model
                    )
                })?;
                let bp = BlueprintPolicy::from_game(table, &game);
                Ok(Self::Dense(bp, header))
            }
            AbstractionArg::A2 => {
                let (table, header) = load_hash(path, expected_hash).with_context(|| {
                    format!(
                        "failed to load A2 HashTable blueprint {} (P={}, {:?}, expected config_hash={expected_hash:#018x})",
                        path.display(),
                        rules.p,
                        rules.call_model
                    )
                })?;
                let bp = BlueprintPolicy::from_game(table, &game);
                Ok(Self::Hash(bp, header))
            }
        }
    }

    /// Returns the checkpoint header metadata.
    #[inline]
    pub const fn header(&self) -> CheckpointHeader {
        match self {
            Self::Dense(_, h) | Self::Hash(_, h) => *h,
        }
    }

    /// Returns backing store statistics.
    pub fn store_stats(&self) -> StoreStats {
        match self {
            Self::Dense(bp, _) => bp.store().stats(),
            Self::Hash(bp, _) => bp.store().stats(),
        }
    }

    /// Returns a `&dyn Policy` view of the loaded blueprint.
    #[inline]
    pub fn as_policy(&self) -> &dyn Policy {
        match self {
            Self::Dense(bp, _) => bp,
            Self::Hash(bp, _) => bp,
        }
    }

    /// Runs symmetric self-play with exact fallback tracking.
    pub fn simulate_selfplay(
        &self,
        action_mode: ActionMode,
        rounds: u64,
        num_threads: usize,
        seed: u64,
    ) -> SelfPlayStats {
        match self {
            Self::Dense(bp, _) => {
                simulate_blueprint_selfplay(bp, action_mode, rounds, num_threads, seed)
            }
            Self::Hash(bp, _) => {
                simulate_blueprint_selfplay(bp, action_mode, rounds, num_threads, seed)
            }
        }
    }

    /// Runs symmetric self-play with telemetry aggregation and exact fallback tracking.
    pub fn simulate_selfplay_with_telemetry(
        &self,
        action_mode: ActionMode,
        rounds: u64,
        num_threads: usize,
        seed: u64,
    ) -> (SelfPlayStats, TelemetryTables) {
        match self {
            Self::Dense(bp, _) => simulate_blueprint_selfplay_with_telemetry(
                bp,
                action_mode,
                rounds,
                num_threads,
                seed,
            ),
            Self::Hash(bp, _) => simulate_blueprint_selfplay_with_telemetry(
                bp,
                action_mode,
                rounds,
                num_threads,
                seed,
            ),
        }
    }

    /// Runs multi-seat LBR certification with hit-aware blueprint queries.
    pub fn certify_lbr(&self, rules: &Rules, cfg: &LbrConfig) -> LbrReport {
        match self {
            Self::Dense(bp, _) => certify_policy_lbr_hit_aware(rules, bp, cfg),
            Self::Hash(bp, _) => certify_policy_lbr_hit_aware(rules, bp, cfg),
        }
    }
}

/// Upper bound on valid 1-based Linear-CFR epoch values (matches `ld-cfr` / `ld-store` `SCALING_BIT`).
pub const MAX_EPOCHS: u32 = (1u32 << 31) - 1;

/// Validates that `epochs` lies in `1..=MAX_EPOCHS`.
pub fn validate_epochs(epochs: u32) -> Result<()> {
    if !(1..=MAX_EPOCHS).contains(&epochs) {
        bail!("--epochs ({epochs}) must be in 1..={MAX_EPOCHS}");
    }
    Ok(())
}

/// Generous default `(hash_buckets, max_rows, capacity_floats)` for escalated A2 `HashTable` solves.
pub fn default_a2_capacity(p: u8) -> (usize, usize, usize) {
    if p <= 5 {
        // ~67M buckets (805 MB), 32M rows (512 MB), 1.28B floats (5.12 GB f32) -> ~6.4 GB total
        (1usize << 26, 32_000_000, 1_280_000_000)
    } else {
        // ~134M buckets (1.61 GB), 64M rows (1.02 GB), 2.56B floats (10.24 GB f32) -> ~12.9 GB total
        (1usize << 27, 64_000_000, 2_560_000_000)
    }
}

/// Parses a comma-separated list of standard player counts (`4..=8`) with deduplication checks.
pub fn parse_p_list(raw: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let p: u8 = trimmed
            .parse()
            .with_context(|| format!("invalid player count '{trimmed}' in --p-list '{raw}'"))?;
        if !(4..=8).contains(&p) {
            bail!("player count {p} in --p-list must be in 4..=8");
        }
        if out.contains(&p) {
            bail!("duplicate player count {p} in --p-list '{raw}'");
        }
        out.push(p);
    }
    if out.is_empty() {
        bail!("--p-list must contain at least one player count in 4..=8");
    }
    Ok(out)
}
