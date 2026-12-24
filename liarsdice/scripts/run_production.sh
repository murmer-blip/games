#!/usr/bin/env bash
set -euo pipefail
export TZ="Asia/Bangkok"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
BIN="${REPO_ROOT}/target/release/ld-cli"
OUT="${REPO_ROOT}/out"
THREADS="${THREADS:-20}"
if [[ "${THREADS}" -gt 21 ]]; then
    THREADS=21
fi
if [[ "${THREADS}" -lt 1 ]]; then
    THREADS=1
fi

mkdir -p "${OUT}"/{blueprints,lbr,eval,compare,human,continuation}

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S ICT')" "$*"
}

ensure_build() {
    log "Building release binary ld-cli (THREADS=${THREADS})..."
    cargo build --release -p ld-cli
    if [[ ! -x "${BIN}" ]]; then
        log "ERROR: expected release binary at ${BIN}"
        exit 1
    fi
}

run_p() {
    local p="$1"
    local open_iters="$2"
    local next_iters="$3"
    local lbr_open_iters="$4"
    local lbr_next_iters="$5"

    log "================ Starting P=${p} ================"

    # 1. OpenCw solve
    local bp_open="${OUT}/blueprints/blueprint_P${p}.bin"
    if [[ ! -f "${bp_open}.done" ]]; then
        local resume_args=()
        if [[ -f "${bp_open}" ]]; then
            resume_args=(--resume "${bp_open}")
            log "Resuming OpenCw P=${p} from ${bp_open}"
        else
            log "Solving OpenCw P=${p} (${open_iters} iters, 200 epochs, ${THREADS} threads)..."
        fi
        "${BIN}" solve --p "${p}" --call-model open --abstraction a1 \
            --iterations "${open_iters}" --epochs 200 --threads "${THREADS}" \
            --seed "$((20261224 + p))" --checkpoint-secs 900 \
            --out "${bp_open}" "${resume_args[@]}" \
            > "${OUT}/blueprints/solve_P${p}.json.tmp"
        mv -f "${OUT}/blueprints/solve_P${p}.json.tmp" "${OUT}/blueprints/solve_P${p}.json"
        date '+%Y-%m-%d %H:%M:%S ICT' > "${bp_open}.done"
        log "Finished OpenCw solve P=${p}"
    fi

    # 2. NextOnly solve
    local bp_next="${OUT}/blueprints/blueprint_P${p}_next.bin"
    if [[ ! -f "${bp_next}.done" ]]; then
        local resume_args=()
        if [[ -f "${bp_next}" ]]; then
            resume_args=(--resume "${bp_next}")
            log "Resuming NextOnly P=${p} from ${bp_next}"
        else
            log "Solving NextOnly P=${p} (${next_iters} iters, 200 epochs, ${THREADS} threads)..."
        fi
        "${BIN}" solve --p "${p}" --call-model next --abstraction a1 \
            --iterations "${next_iters}" --epochs 200 --threads "${THREADS}" \
            --seed "$((20262224 + p))" --checkpoint-secs 900 \
            --out "${bp_next}" "${resume_args[@]}" \
            > "${OUT}/blueprints/solve_P${p}_next.json.tmp"
        mv -f "${OUT}/blueprints/solve_P${p}_next.json.tmp" "${OUT}/blueprints/solve_P${p}_next.json"
        date '+%Y-%m-%d %H:%M:%S ICT' > "${bp_next}.done"
        log "Finished NextOnly solve P=${p}"
    fi

    # 3. OpenCw LBR certification (A2 + FullLegal, all P seats)
    local lbr_open="${OUT}/lbr/lbr_P${p}.json"
    if [[ ! -f "${lbr_open}" ]]; then
        log "Certifying OpenCw P=${p} via LBR (${lbr_open_iters} iters/seat, cap 360s/seat, 4M eval rounds)..."
        "${BIN}" lbr --p "${p}" --call-model open --abstraction a1 \
            --blueprint "${bp_open}" \
            --secs-per-seat 360 --iters-per-seat "${lbr_open_iters}" \
            --eval-rounds 4000000 --threads "${THREADS}" \
            --seed "$((9000 + p))" --out "${lbr_open}"
        log "Finished OpenCw LBR P=${p}"
    fi

    # 4. NextOnly LBR certification (A2 + FullLegal, all P seats)
    local lbr_next="${OUT}/lbr/lbr_P${p}_next.json"
    if [[ ! -f "${lbr_next}" ]]; then
        log "Certifying NextOnly P=${p} via LBR (${lbr_next_iters} iters/seat, cap 150s/seat, 4M eval rounds)..."
        "${BIN}" lbr --p "${p}" --call-model next --abstraction a1 \
            --blueprint "${bp_next}" \
            --secs-per-seat 150 --iters-per-seat "${lbr_next_iters}" \
            --eval-rounds 4000000 --threads "${THREADS}" \
            --seed "$((9100 + p))" --out "${lbr_next}"
        log "Finished NextOnly LBR P=${p}"
    fi

    # 5. Eval + Telemetry + Cross-Play (100M self-play + 10M cross-play)
    local sum_open="${OUT}/eval/summary_P${p}.json"
    if [[ ! -f "${sum_open}" ]]; then
        log "Evaluating OpenCw P=${p} (100M self-play + 10M cross-play)..."
        "${BIN}" eval --p "${p}" --call-model open --abstraction a1 \
            --blueprint "${bp_open}" --lbr-json "${lbr_open}" \
            --rounds 100000000 --crossplay-rounds 10000000 \
            --threads "${THREADS}" --seed "$((7000 + p))" \
            --out-dir "${OUT}/eval"
    fi

    local sum_next="${OUT}/eval/summary_P${p}_next.json"
    if [[ ! -f "${sum_next}" ]]; then
        log "Evaluating NextOnly P=${p} (100M self-play + 10M cross-play)..."
        "${BIN}" eval --p "${p}" --call-model next --abstraction a1 \
            --blueprint "${bp_next}" --lbr-json "${lbr_next}" \
            --rounds 100000000 --crossplay-rounds 10000000 \
            --threads "${THREADS}" --seed "$((7100 + p))" \
            --out-dir "${OUT}/eval" --suffix "_next"
    fi

    # 6. Compare OpenCw vs NextOnly
    local cmp_json="${OUT}/compare/open_vs_next_P${p}.json"
    if [[ ! -f "${cmp_json}" ]]; then
        log "Comparing OpenCw vs NextOnly P=${p}..."
        "${BIN}" compare-models \
            --open-summary "${sum_open}" \
            --next-summary "${sum_next}" \
            --out "${cmp_json}"
    fi

    log "================ Completed P=${p} ================"
}

log "Starting full production Liar's Dice pipeline (THREADS=${THREADS})"
ensure_build

run_p 4 400000000 250000000 6000000 2500000
run_p 5 450000000 300000000 6500000 2500000
run_p 6 550000000 350000000 7000000 3000000
run_p 7 650000000 400000000 7500000 3000000
run_p 8 800000000 450000000 8000000 3500000

# Phase 5a: Human-memorizable strategy optimization (per-P + universal across P=4..8)
if [[ ! -f "${OUT}/human/human_universal.json" ]]; then
    log "================ Starting Phase 5a: Human Distillation (P=4..8) ================"
    "${BIN}" human --call-model open --abstraction a1 \
        --blueprint-dir "${OUT}/blueprints" --blueprint-pattern "blueprint_P{P}.bin" \
        --p-list "4,5,6,7,8" --out-dir "${OUT}/human" \
        --seed-rounds 2000000 --screen-rounds 250000 --confirm-rounds 2000000 \
        --all-human-rounds 2000000 --lbr-secs-per-seat 30 --lbr-iters-per-seat 600000 \
        --lbr-eval-rounds 2000000 --top-k 5 --threads "${THREADS}" --seed 5001
    log "Finished Phase 5a: Human Distillation"
fi

# Phase 5b: Loser-opens seat-continuation fixed-point experiment (P=4 and P=6)
for p in 4 6; do
    cont_out="${OUT}/continuation/continuation_P${p}.json"
    if [[ ! -f "${cont_out}" ]]; then
        log "================ Starting Phase 5b: Continuation Fixed-Point P=${p} ================"
        "${BIN}" continuation --p "${p}" --call-model open --abstraction a1 \
            --baseline-blueprint "${OUT}/blueprints/blueprint_P${p}.bin" \
            --baseline-summary "${OUT}/eval/summary_P${p}.json" \
            --discount 0.99 --fp-iters 2 --solve-secs 600 --eval-rounds 20000000 \
            --threads "${THREADS}" --seed "$((8000 + p))" --out "${cont_out}"
        log "Finished Phase 5b: Continuation P=${p}"
    fi
done

log "ALL PRODUCTION PHASES COMPLETED SUCCESSFULLY!"
