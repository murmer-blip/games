#!/usr/bin/env bash
set -euo pipefail

# End-to-end resumable Chinese Poker pipeline (defaults: P=4, standard 1-6 scoring, no royalties/naturals).
THREADS="${THREADS:-4}"
SOLVE_ITERS="${SOLVE_ITERS:-2000000}"
SOLVE_EPOCHS="${SOLVE_EPOCHS:-200}"
LBR_ITERS="${LBR_ITERS:-500000}"
EVAL_ROUNDS="${EVAL_ROUNDS:-200000}"
OUT_DIR="${OUT_DIR:-out}"

mkdir -p "$OUT_DIR"

echo "=== 1. Tiny-game exact oracle verification ==="
cargo run --release -p cp-cli -- tiny --threads "$THREADS" --out "$OUT_DIR/tiny.json"

echo "=== 2. Phase-0 calibration (P=4) ==="
cargo run --release -p cp-cli -- calibrate -p 4 --iterations 20000 --threads "$THREADS" --out "$OUT_DIR/calibrate_p4.json"

echo "=== 3. ES-MCCFR solve (P=4, standard 1-6) ==="
cargo run --release -p cp-cli -- solve -p 4 \
  --iterations "$SOLVE_ITERS" \
  --epochs "$SOLVE_EPOCHS" \
  --threads "$THREADS" \
  --checkpoint "$OUT_DIR/bp_p4.bin" \
  --resume \
  --out "$OUT_DIR/solve_p4.json"

echo "=== 4. LBR & Card-Removal BR certification (P=4) ==="
cargo run --release -p cp-cli -- lbr -p 4 \
  --checkpoint "$OUT_DIR/bp_p4.bin" \
  --train-iterations "$LBR_ITERS" \
  --eval-rounds "$EVAL_ROUNDS" \
  --threads "$THREADS" \
  --out "$OUT_DIR/lbr_p4.json"

echo "=== 5. Self-play telemetry & cross-play (P=4) ==="
cargo run --release -p cp-cli -- eval -p 4 \
  --checkpoint "$OUT_DIR/bp_p4.bin" \
  --rounds "$EVAL_ROUNDS" \
  --crossplay-rounds 100000 \
  --threads "$THREADS" \
  --out "$OUT_DIR/eval_p4.json"

echo "=== 6. Human-memorizable strategy distillation (H1/H2/H3) ==="
cargo run --release -p cp-cli -- human -p 4 \
  --checkpoint "$OUT_DIR/bp_p4.bin" \
  --search-rounds 25000 \
  --eval-rounds "$EVAL_ROUNDS" \
  --lbr-iterations "$LBR_ITERS" \
  --threads "$THREADS" \
  --out "$OUT_DIR/human_p4.json"

echo "=== Pipeline complete! Artifacts saved under $OUT_DIR/ ==="
