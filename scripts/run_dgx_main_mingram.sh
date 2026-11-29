#!/usr/bin/env bash
set -euo pipefail
umask 077

cd "$(dirname "$0")/.."
CFG="${1:-configs/dgx_final_mingram.yaml}"
PY_BIN="${PY_BIN:-/jupyter/socse.user63/venvs/mom-bpe-dgx-py312/bin/python}"
HF_REPO="${HF_REPO:-Akzhai/mom-bpe-dgx-results-private}"
HELDOUT_JSONL="${HELDOUT_JSONL:-/jupyter/socse.user63/nextgen-work/local_uploads/flores200_mal_Mlym_heldout.jsonl}"

# Strictly CPU-only: never touch any GPU (including blocked GPU 7)
export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=true
export HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1

if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"
fi

SET_ITEMS=()
if [ -n "$HF_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    SET_ITEMS+=("store={\"type\":\"hf_hub\",\"repo\":\"${HF_REPO}\",\"private\":true,\"prefix\":\"main_tokenizer\"}")
fi
EXTRA_ARR=()
if [ -n "${EXTRA_SETS:-}" ]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_SETS"
    if [ ${#EXTRA_ARR[@]} -gt 0 ]; then
        SET_ITEMS+=("${EXTRA_ARR[@]}")
    fi
fi
SET_ARGS=()
if [ ${#SET_ITEMS[@]} -gt 0 ]; then
    SET_ARGS=(--set "${SET_ITEMS[@]}")
fi

LOG_DIR="/jupyter/socse.user63/nextgen-work/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/main_mingram_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== 1. Environment & Plugin Sanity Check ==="
if [ ! -f "$HELDOUT_JSONL" ]; then
    echo "ERROR: Required held-out file not found: $HELDOUT_JSONL" >&2
    exit 1
fi
"$PY_BIN" -m mltok sysinfo
"$PY_BIN" -m mltok check --kind filter --name decontaminate
"$PY_BIN" -m mltok check --kind algorithm --name ml_mingram

if [ -n "$HF_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    echo ""
    echo "=== 2. Verify Private HF Store ($HF_REPO) ==="
    "$PY_BIN" -m mltok store-check -c "$CFG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
fi

echo ""
echo "=== 3. Ingest & Clean Balanced Malayalam Corpus ==="
"$PY_BIN" -m mltok ingest -c "$CFG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
"$PY_BIN" -m mltok clean  -c "$CFG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}

echo ""
echo "=== 4. Fit Main ML-MinGram-WP-G1000 Tokenizer (CPU) ==="
"$PY_BIN" -m mltok run -c "$CFG" --stage intrinsic ${SET_ARGS[@]+"${SET_ARGS[@]}"}

echo ""
echo "=== 5. Locate Frozen Artifact, Verify Round-Trip, Card & FLORES-200 OOD ==="
VERIFY_ARGS=(-c "$CFG" --heldout "$HELDOUT_JSONL")
if [ ${#EXTRA_ARR[@]} -gt 0 ]; then
    for kv in "${EXTRA_ARR[@]}"; do
        VERIFY_ARGS+=(--set "$kv")
    done
fi
if [ -n "$HF_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    VERIFY_ARGS+=(--push-hub "$HF_REPO" --hub-prefix "main_tokenizer/frozen")
fi
"$PY_BIN" -m experiments.mom_bpe.main_tok_verify "${VERIFY_ARGS[@]}"

echo ""
echo "DONE: Main ML-MinGram-WP-G1000 training & verification finished cleanly. Log: $LOG_FILE"
