#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# End-to-end exact solve, verification, human-strategy distillation, and variant comparison
# for 3x3 Tic-Tac-Toe. Runs completely and exactly in < 1 second.
OUT_DIR="${OUT_DIR:-out}"
mkdir -p "$OUT_DIR"

echo "=== 1. Exact solve (Standard 3x3 Tic-Tac-Toe) ==="
cargo run --release -p ttt-cli -- solve --variant standard --out "$OUT_DIR/solve_standard.json"

echo "=== 2. Independent verification (Bellman, raw vs D4 symmetry, alpha-beta) ==="
cargo run --release -p ttt-cli -- verify --variant standard --out "$OUT_DIR/verify_standard.json"
cargo run --release -p ttt-cli -- verify --variant misere --out "$OUT_DIR/verify_misere.json"
cargo run --release -p ttt-cli -- verify --variant wild --out "$OUT_DIR/verify_wild.json"

echo "=== 3. Exhaustive human-memorizable strategy verification ==="
cargo run --release -p ttt-cli -- human --out "$OUT_DIR/human_standard.json"

echo "=== 4. Optional variants comparison (standard, misere, wild) ==="
cargo run --release -p ttt-cli -- variants --out "$OUT_DIR/variants.json"

echo "=== Pipeline complete! Artifacts saved under $OUT_DIR/ ==="
