#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# End-to-end Pig exact solve, verification, Monte Carlo CRN eval, human distillation, and variants pipeline.
THREADS="${THREADS:-4}"
GAMES_PER_SEAT="${GAMES_PER_SEAT:-200000}"
OUT_DIR="${OUT_DIR:-out}"

mkdir -p "$OUT_DIR"

echo "=== 1. Exact linear-system & zero-exploitability verification ==="
cargo run --release -p pig-cli -- verify --out "$OUT_DIR/verify.json"

echo "=== 2. Exact optimal solve (Standard 2-player 1-die Pig, target=100) ==="
cargo run --release -p pig-cli -- solve --target 100 --variant one-die --out "$OUT_DIR/solve_standard.json"

echo "=== 3. Monte Carlo self-play, paired CRN, & classic baselines ==="
cargo run --release -p pig-cli -- eval --target 100 --variant one-die \
  --games-per-seat "$GAMES_PER_SEAT" \
  --threads "$THREADS" \
  --out "$OUT_DIR/eval_standard.json"

echo "=== 4. Human-memorizable strategy distillation (H1/H2/H3) ==="
cargo run --release -p pig-cli -- human --target 100 --variant one-die \
  --threads "$THREADS" \
  --out "$OUT_DIR/human_standard.json"

echo "=== 5. Optional variants (target scaling 25..200 & Two-Dice Pig) ==="
cargo run --release -p pig-cli -- variants \
  --mc-games-per-seat 100000 \
  --threads "$THREADS" \
  --out "$OUT_DIR/variants.json"

echo "=== Pipeline complete! Artifacts saved under $OUT_DIR/ ==="
