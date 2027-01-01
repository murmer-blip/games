#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

THREADS="${THREADS:-4}"
VERIFY_HANDS="${VERIFY_HANDS:-200000000}"
VERIFY_1D_HANDS="${VERIFY_1D_HANDS:-100000000}"
HUMAN_HANDS="${HUMAN_HANDS:-20000000}"

cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo run --release -p bj-cli -- all \
  --out-dir out \
  --verify-hands "$VERIFY_HANDS" \
  --human-hands "$HUMAN_HANDS" \
  --threads "$THREADS"
cargo run --release -p bj-cli -- verify \
  --decks 1 \
  --hands "$VERIFY_1D_HANDS" \
  --threads "$THREADS" \
  --seed 2027 \
  --out out/verify_1d_s17.json
