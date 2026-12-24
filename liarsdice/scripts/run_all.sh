#!/usr/bin/env bash
# End-to-end Liar's Dice CFR solver & analysis driver (Phases 0-5).
#
# Usage:
#   ./scripts/run_all.sh                 # Run all phases 0..5
#   ./scripts/run_all.sh 0 1             # Run only Phase 0 and Phase 1
#   FORCE=1 ./scripts/run_all.sh 3 4     # Re-run Phase 3 and Phase 4 ignoring existing outputs
#
# Environment overrides:
#   THREADS=20               Worker threads (strictly clamped to <= 21)
#   OUT_DIR=out              Root output directory
#   ABSTRACTION=a1           Blueprint abstraction (a1 | a2)
#   P_LIST="4 5 6 7 8"       Player counts to process
#   FORCE=0                  Set to 1 to overwrite completed outputs

set -euo pipefail

export TZ="Asia/Bangkok"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

THREADS="${THREADS:-20}"
if [[ "${THREADS}" -gt 21 ]]; then
    THREADS=21
fi
if [[ "${THREADS}" -lt 1 ]]; then
    THREADS=1
fi

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out}"
ABSTRACTION="${ABSTRACTION:-a1}"
P_LIST="${P_LIST:-4 5 6 7 8}"
FORCE="${FORCE:-0}"

# Phase 1 calibration defaults
CALIBRATE_SECS="${CALIBRATE_SECS:-120}"
CALIBRATE_LBR_SECS="${CALIBRATE_LBR_SECS:-20}"

# Phase 2 solve defaults
SOLVE_ITERS_OPEN="${SOLVE_ITERS_OPEN:-400000000}"
SOLVE_ITERS_NEXT="${SOLVE_ITERS_NEXT:-200000000}"
SOLVE_EPOCHS="${SOLVE_EPOCHS:-200}"
SOLVE_TIME_LIMIT_OPEN="${SOLVE_TIME_LIMIT_OPEN:-}"
SOLVE_TIME_LIMIT_NEXT="${SOLVE_TIME_LIMIT_NEXT:-}"
CHECKPOINT_SECS="${CHECKPOINT_SECS:-900}"

# Phase 3 LBR defaults
LBR_SECS_OPEN="${LBR_SECS_OPEN:-300}"
LBR_SECS_NEXT="${LBR_SECS_NEXT:-120}"
LBR_ITERS="${LBR_ITERS:-500000000}"
LBR_EVAL_ROUNDS="${LBR_EVAL_ROUNDS:-4000000}"

# Phase 4 eval defaults
EVAL_ROUNDS="${EVAL_ROUNDS:-100000000}"
CROSSPLAY_ROUNDS="${CROSSPLAY_ROUNDS:-10000000}"

# Phase 5 human & continuation defaults
HUMAN_SEED_ROUNDS="${HUMAN_SEED_ROUNDS:-1000000}"
HUMAN_SCREEN_ROUNDS="${HUMAN_SCREEN_ROUNDS:-200000}"
HUMAN_CONFIRM_ROUNDS="${HUMAN_CONFIRM_ROUNDS:-2000000}"
HUMAN_ALL_ROUNDS="${HUMAN_ALL_ROUNDS:-1000000}"
HUMAN_LBR_SECS="${HUMAN_LBR_SECS:-20}"
HUMAN_LBR_EVAL_ROUNDS="${HUMAN_LBR_EVAL_ROUNDS:-2000000}"
HUMAN_TOP_K="${HUMAN_TOP_K:-5}"

CONT_DISCOUNT="${CONT_DISCOUNT:-0.99}"
CONT_FP_ITERS="${CONT_FP_ITERS:-2}"
CONT_SOLVE_SECS="${CONT_SOLVE_SECS:-600}"
CONT_EVAL_ROUNDS="${CONT_EVAL_ROUNDS:-20000000}"

timestamp() {
    date "+%Y-%m-%d %H:%M:%S ICT"
}

log() {
    printf '[%s] %s\n' "$(timestamp)" "$*"
}

atomic_write_text() {
    local target="$1"
    local content="$2"
    mkdir -p "$(dirname "${target}")"
    local tmp="${target}.tmp.$$"
    printf '%s\n' "${content}" > "${tmp}"
    mv -f "${tmp}" "${target}"
}

BIN="${REPO_ROOT}/target/release/ld-cli"

ensure_build() {
    log "Building release binary ld-cli (THREADS=${THREADS})..."
    cargo build --release -p ld-cli
    if [[ ! -x "${BIN}" ]]; then
        log "ERROR: expected release binary at ${BIN}"
        exit 1
    fi
}

mkdir -p \
    "${OUT_DIR}/phase0" \
    "${OUT_DIR}/phase1" \
    "${OUT_DIR}/blueprints" \
    "${OUT_DIR}/lbr" \
    "${OUT_DIR}/eval" \
    "${OUT_DIR}/compare" \
    "${OUT_DIR}/human" \
    "${OUT_DIR}/continuation"

phase_0() {
    log "=== Phase 0: Tiny Exact & MCCFR Verification ==="
    local out_json="${OUT_DIR}/phase0/tiny_report.json"
    if [[ "${FORCE}" != "1" && -f "${out_json}" ]]; then
        log "Phase 0 already complete (${out_json}); skipping (set FORCE=1 to re-run)."
        return 0
    fi
    "${BIN}" tiny --threads "${THREADS}" --out "${out_json}"
    if command -v uv >/dev/null 2>&1 && [[ -f "${REPO_ROOT}/scripts/lp_check.py" ]]; then
        local lp_out="${OUT_DIR}/phase0/lp_check.json"
        log "Running independent LP verification (scripts/lp_check.py)..."
        if uv run --with scipy --with numpy python3 "${REPO_ROOT}/scripts/lp_check.py" > "${lp_out}.tmp.$$"; then
            mv -f "${lp_out}.tmp.$$" "${lp_out}"
            log "LP verification saved to ${lp_out}"
        else
            rm -f "${lp_out}.tmp.$$"
            log "WARN: optional uv LP check failed or offline; continuing."
        fi
    fi
    log "Phase 0 complete."
}

phase_1() {
    log "=== Phase 1: Hardware Calibration & 12h/15h Budget Projection ==="
    local out_json="${OUT_DIR}/phase1/calibration.json"
    if [[ "${FORCE}" != "1" && -f "${out_json}" ]]; then
        log "Phase 1 already complete (${out_json}); skipping (set FORCE=1 to re-run)."
        return 0
    fi
    "${BIN}" calibrate \
        --secs "${CALIBRATE_SECS}" \
        --lbr-secs "${CALIBRATE_LBR_SECS}" \
        --threads "${THREADS}" \
        --out "${out_json}"
    log "Phase 1 complete -> ${out_json}"
}

run_one_solve() {
    local p="$1"
    local model="$2"
    local suffix="$3"
    local iters="$4"
    local time_limit="$5"
    local seed="$6"

    local bp_path="${OUT_DIR}/blueprints/blueprint_P${p}${suffix}.bin"
    local done_marker="${bp_path}.done"
    local summary_json="${OUT_DIR}/blueprints/solve_P${p}${suffix}.json"

    if [[ "${FORCE}" != "1" && -f "${done_marker}" && -f "${bp_path}" ]]; then
        log "Solve P=${p} (${model}) already complete (${bp_path}); skipping."
        return 0
    fi

    local cmd=(
        "${BIN}" solve
        --p "${p}"
        --call-model "${model}"
        --abstraction "${ABSTRACTION}"
        --iterations "${iters}"
        --epochs "${SOLVE_EPOCHS}"
        --threads "${THREADS}"
        --seed "${seed}"
        --checkpoint-secs "${CHECKPOINT_SECS}"
        --out "${bp_path}"
    )

    if [[ -n "${time_limit}" ]]; then
        cmd+=(--time-limit-secs "${time_limit}")
    fi

    if [[ "${FORCE}" != "1" && -f "${bp_path}" && ! -f "${done_marker}" ]]; then
        log "Resuming interrupted solve P=${p} (${model}) from ${bp_path}..."
        cmd+=(--resume "${bp_path}")
    else
        log "Starting fresh solve P=${p} (${model}, abstraction=${ABSTRACTION}, iters=${iters})..."
    fi

    local tmp_summary="${summary_json}.tmp.$$"
    "${cmd[@]}" | tee "${tmp_summary}"
    mv -f "${tmp_summary}" "${summary_json}"
    atomic_write_text "${done_marker}" "completed $(timestamp)"
    log "Completed solve P=${p} (${model}) -> ${bp_path}"
}

phase_2() {
    log "=== Phase 2: Primary OpenCw & Secondary NextOnly Blueprint Solves ==="
    for p in ${P_LIST}; do
        run_one_solve "${p}" "open" "" "${SOLVE_ITERS_OPEN}" "${SOLVE_TIME_LIMIT_OPEN}" "$((20261224 + p))"
    done
    for p in ${P_LIST}; do
        run_one_solve "${p}" "next" "_next" "${SOLVE_ITERS_NEXT}" "${SOLVE_TIME_LIMIT_NEXT}" "$((20262224 + p))"
    done
    log "Phase 2 complete."
}

run_one_lbr() {
    local p="$1"
    local model="$2"
    local suffix="$3"
    local secs="$4"
    local seed="$5"

    local bp_path="${OUT_DIR}/blueprints/blueprint_P${p}${suffix}.bin"
    local out_json="${OUT_DIR}/lbr/lbr_P${p}${suffix}.json"

    if [[ "${FORCE}" != "1" && -f "${out_json}" ]]; then
        log "LBR P=${p} (${model}) already complete (${out_json}); skipping."
        return 0
    fi

    log "Running LBR certification P=${p} (${model}, ${secs}s/seat)..."
    "${BIN}" lbr \
        --p "${p}" \
        --call-model "${model}" \
        --abstraction "${ABSTRACTION}" \
        --blueprint "${bp_path}" \
        --secs-per-seat "${secs}" \
        --iters-per-seat "${LBR_ITERS}" \
        --eval-rounds "${LBR_EVAL_ROUNDS}" \
        --threads "${THREADS}" \
        --seed "${seed}" \
        --out "${out_json}"
}

phase_3() {
    log "=== Phase 3: Learned Best Response (LBR) Certification ==="
    for p in ${P_LIST}; do
        run_one_lbr "${p}" "open" "" "${LBR_SECS_OPEN}" "$((9000 + p))"
    done
    for p in ${P_LIST}; do
        run_one_lbr "${p}" "next" "_next" "${LBR_SECS_NEXT}" "$((9100 + p))"
    done
    log "Phase 3 complete."
}

run_one_eval() {
    local p="$1"
    local model="$2"
    local suffix="$3"
    local seed="$4"

    local bp_path="${OUT_DIR}/blueprints/blueprint_P${p}${suffix}.bin"
    local lbr_path="${OUT_DIR}/lbr/lbr_P${p}${suffix}.json"
    local summary_path="${OUT_DIR}/eval/summary_P${p}${suffix}.json"

    if [[ "${FORCE}" != "1" && -f "${summary_path}" ]]; then
        log "Eval P=${p} (${model}) already complete (${summary_path}); skipping."
        return 0
    fi

    local cmd=(
        "${BIN}" eval
        --p "${p}"
        --call-model "${model}"
        --abstraction "${ABSTRACTION}"
        --blueprint "${bp_path}"
        --rounds "${EVAL_ROUNDS}"
        --crossplay-rounds "${CROSSPLAY_ROUNDS}"
        --threads "${THREADS}"
        --seed "${seed}"
        --out-dir "${OUT_DIR}/eval"
        --suffix "${suffix}"
    )
    if [[ -f "${lbr_path}" ]]; then
        cmd+=(--lbr-json "${lbr_path}")
    fi

    log "Running eval + telemetry + cross-play P=${p} (${model})..."
    "${cmd[@]}"
}

phase_4() {
    log "=== Phase 4: Self-Play Telemetry, Cross-Play, and OpenCw vs NextOnly Comparison ==="
    for p in ${P_LIST}; do
        run_one_eval "${p}" "open" "" "$((7000 + p))"
        run_one_eval "${p}" "next" "_next" "$((7100 + p))"

        local cmp_out="${OUT_DIR}/compare/open_vs_next_P${p}.json"
        if [[ "${FORCE}" != "1" && -f "${cmp_out}" ]]; then
            log "Compare-models P=${p} already complete (${cmp_out}); skipping."
        else
            log "Comparing OpenCw vs NextOnly for P=${p}..."
            "${BIN}" compare-models \
                --open-summary "${OUT_DIR}/eval/summary_P${p}.json" \
                --next-summary "${OUT_DIR}/eval/summary_P${p}_next.json" \
                --out "${cmp_out}"
        fi
    done
    log "Phase 4 complete."
}

phase_5() {
    log "=== Phase 5: Human Strategy Optimization & Seat-Continuation Fixed-Point ==="
    local p_csv
    p_csv="$(echo "${P_LIST}" | tr ' ' ',')"

    local uni_json="${OUT_DIR}/human/human_universal.json"
    if [[ "${FORCE}" != "1" && -f "${uni_json}" ]]; then
        log "Human optimization already complete (${uni_json}); skipping."
    else
        log "Running human H(theta) optimization across P=${p_csv}..."
        "${BIN}" human \
            --call-model open \
            --abstraction "${ABSTRACTION}" \
            --blueprint-dir "${OUT_DIR}/blueprints" \
            --blueprint-pattern "blueprint_P{P}.bin" \
            --p-list "${p_csv}" \
            --out-dir "${OUT_DIR}/human" \
            --seed-rounds "${HUMAN_SEED_ROUNDS}" \
            --screen-rounds "${HUMAN_SCREEN_ROUNDS}" \
            --confirm-rounds "${HUMAN_CONFIRM_ROUNDS}" \
            --all-human-rounds "${HUMAN_ALL_ROUNDS}" \
            --lbr-secs-per-seat "${HUMAN_LBR_SECS}" \
            --lbr-eval-rounds "${HUMAN_LBR_EVAL_ROUNDS}" \
            --top-k "${HUMAN_TOP_K}" \
            --threads "${THREADS}" \
            --seed 5001
    fi

    for p in ${P_LIST}; do
        local cont_out="${OUT_DIR}/continuation/continuation_P${p}.json"
        if [[ "${FORCE}" != "1" && -f "${cont_out}" ]]; then
            log "Continuation P=${p} already complete (${cont_out}); skipping."
            continue
        fi
        log "Running loser-opens seat-continuation fixed-point for P=${p}..."
        "${BIN}" continuation \
            --p "${p}" \
            --call-model open \
            --abstraction "${ABSTRACTION}" \
            --baseline-blueprint "${OUT_DIR}/blueprints/blueprint_P${p}.bin" \
            --baseline-summary "${OUT_DIR}/eval/summary_P${p}.json" \
            --discount "${CONT_DISCOUNT}" \
            --fp-iters "${CONT_FP_ITERS}" \
            --solve-secs "${CONT_SOLVE_SECS}" \
            --eval-rounds "${CONT_EVAL_ROUNDS}" \
            --threads "${THREADS}" \
            --seed "$((8000 + p))" \
            --out "${cont_out}"
    done
    log "Phase 5 complete."
}

main() {
    local phases=("$@")
    if [[ ${#phases[@]} -eq 0 ]]; then
        phases=(0 1 2 3 4 5)
    fi

    log "Starting Liar's Dice pipeline (phases: ${phases[*]}, THREADS=${THREADS}, OUT_DIR=${OUT_DIR})"
    ensure_build

    for phase in "${phases[@]}"; do
        case "${phase}" in
            0) phase_0 ;;
            1) phase_1 ;;
            2) phase_2 ;;
            3) phase_3 ;;
            4) phase_4 ;;
            5) phase_5 ;;
            *)
                log "ERROR: unknown phase '${phase}' (expected 0..5)"
                exit 1
                ;;
        esac
    done

    log "All requested phases (${phases[*]}) completed successfully."
}

main "$@"
