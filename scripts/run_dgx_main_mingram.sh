#!/usr/bin/env bash
set -euo pipefail
umask 077

cd "$(dirname "$0")/.."
CFG="${1:-configs/dgx_final_mingram.yaml}"
PY_BIN="${PY_BIN:-/jupyter/socse.user63/venvs/mom-bpe-dgx-py312/bin/python}"
HF_REPO="${HF_REPO:-}"
HELDOUT_JSONL="${HELDOUT_JSONL:-/jupyter/socse.user63/nextgen-work/local_uploads/flores200_mal_Mlym_heldout.jsonl}"
STAGE_MB="${STAGE_MB:-}"
ENABLE_HF_RESTORE="${ENABLE_HF_RESTORE:-0}"
ENABLE_HF_SYNC="${ENABLE_HF_SYNC:-0}"
ENABLE_HF_PUBLISH="${ENABLE_HF_PUBLISH:-0}"
DRY_RUN="${DRY_RUN:-0}"
LOG_DIR="${LOG_DIR:-/jupyter/socse.user63/nextgen-work/logs}"
HUB_PREFIX="${HUB_PREFIX:-main_tokenizer}"

# Strictly CPU-only: never touch any GPU (including blocked GPU 7)
export CUDA_VISIBLE_DEVICES=""
export TOKENIZERS_PARALLELISM=true
export HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1

for flag_name in ENABLE_HF_RESTORE ENABLE_HF_SYNC ENABLE_HF_PUBLISH DRY_RUN; do
    val="${!flag_name}"
    if [[ "$val" != "0" && "$val" != "1" ]]; then
        echo "ERROR: ${flag_name} must be 0 or 1 (got: ${val})" >&2
        exit 1
    fi
done

if [[ "$ENABLE_HF_RESTORE" == "1" || "$ENABLE_HF_SYNC" == "1" || "$ENABLE_HF_PUBLISH" == "1" ]]; then
    if [[ -z "$HF_REPO" ]]; then
        echo "ERROR: HF_REPO must be set explicitly when ENABLE_HF_RESTORE, ENABLE_HF_SYNC, or ENABLE_HF_PUBLISH is 1." >&2
        exit 1
    fi
    if [[ "$DRY_RUN" != "1" ]]; then
        if ! "$PY_BIN" -c 'import os, sys; from huggingface_hub import get_token; sys.exit(0 if (os.environ.get("HF_TOKEN") or get_token()) else 1)'; then
            echo "ERROR: Runtime Hugging Face auth missing (set HF_TOKEN or login via huggingface-cli) for HF operations." >&2
            exit 1
        fi
    fi
fi

SET_ITEMS=()
if [[ "$ENABLE_HF_SYNC" == "1" ]]; then
    SET_ITEMS+=("store={\"type\":\"hf_hub\",\"repo\":\"${HF_REPO}\",\"private\":true,\"read_only\":false,\"prefix\":\"${HUB_PREFIX}\"}" "sync.enabled=true" "sync.restore=false" "hub_access=sync")
else
    SET_ITEMS+=("store={\"type\":\"none\"}" "sync.enabled=false" "hub_access=disabled")
fi

if [[ -n "$STAGE_MB" ]]; then
    SET_ITEMS+=("split.max_train_mb=${STAGE_MB}")
fi

if [[ -n "${HELDOUT_JSONL:-}" ]] && [[ "$DRY_RUN" != "1" || -x "$PY_BIN" || "$(command -v "$PY_BIN" || true)" != "" ]]; then
    if command -v "$PY_BIN" >/dev/null 2>&1 || [[ -x "$PY_BIN" ]]; then
        FILTERS_OVERRIDE="$("$PY_BIN" -c '
import json, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
held = sys.argv[2]
filters = cfg.get("filters") or []
updated = False
for item in filters:
    if isinstance(item, dict) and item.get("type") == "decontaminate":
        item["paths"] = [held]
        updated = True
if not updated:
    raise SystemExit("decontaminate filter missing from config")
print("filters=" + json.dumps(filters, separators=(",", ":")))
' "$CFG" "$HELDOUT_JSONL")"
        SET_ITEMS+=("$FILTERS_OVERRIDE")
    fi
fi

EXTRA_ARR=()
if [[ -n "${EXTRA_SETS:-}" ]]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_SETS"
    for item in "${EXTRA_ARR[@]}"; do
        case "${item%%=*}" in
            store|store.*|sync|sync.*|hub_access|production)
                echo "ERROR: EXTRA_SETS cannot override Hub authorization or production policy." >&2
                exit 1 ;;
        esac
    done
    SET_ITEMS+=("${EXTRA_ARR[@]}")
fi

SET_ARGS=()
if [[ ${#SET_ITEMS[@]} -gt 0 ]]; then
    SET_ARGS=(--set "${SET_ITEMS[@]}")
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN=1 CFG=${CFG} STAGE_MB=${STAGE_MB:-config_default}"
    echo "ENABLE_HF_RESTORE=${ENABLE_HF_RESTORE} ENABLE_HF_SYNC=${ENABLE_HF_SYNC} ENABLE_HF_PUBLISH=${ENABLE_HF_PUBLISH} HF_REPO=${HF_REPO:-<none>}"
    echo "HELDOUT_JSONL=${HELDOUT_JSONL}"
    for item in "${SET_ITEMS[@]}"; do
        echo "SET: ${item}"
    done
    exit 0
fi

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/main_mingram_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

run_timed() {
    if [[ -x /usr/bin/time ]] && [[ "${ENABLE_TIME_V:-1}" == "1" ]]; then
        /usr/bin/time -v "$@"
    else
        "$@"
    fi
}

echo "=== 1. Environment & Plugin Sanity Check ==="
if [[ ! -f "$HELDOUT_JSONL" ]]; then
    echo "ERROR: Required held-out file not found: $HELDOUT_JSONL" >&2
    exit 1
fi
"$PY_BIN" -m mltok sysinfo
"$PY_BIN" -m mltok check --kind filter --name decontaminate
"$PY_BIN" -m mltok check --kind algorithm --name ml_mingram

if [[ "$ENABLE_HF_RESTORE" == "1" ]]; then
    echo ""
    echo "=== 2a. Restore Read-Only Checkpoints From Private HF Store ($HF_REPO) ==="
    RESTORE_SETS=("store={\"type\":\"hf_hub\",\"repo\":\"${HF_REPO}\",\"private\":true,\"read_only\":true,\"prefix\":\"${HUB_PREFIX}\"}" "sync.enabled=true" "hub_access=restore")
    if [[ -n "${FILTERS_OVERRIDE:-}" ]]; then
        RESTORE_SETS+=("$FILTERS_OVERRIDE")
    fi
    if [[ ${#EXTRA_ARR[@]} -gt 0 ]]; then
        RESTORE_SETS+=("${EXTRA_ARR[@]}")
    fi
    "$PY_BIN" -m mltok restore -c "$CFG" --set "${RESTORE_SETS[@]}"
fi

if [[ "$ENABLE_HF_SYNC" == "1" ]]; then
    echo ""
    echo "=== 2b. Verify Private HF Store ($HF_REPO) ==="
    "$PY_BIN" -m mltok store-check -c "$CFG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
fi

echo ""
echo "=== 3. Ingest & Clean Balanced Malayalam Corpus ==="
run_timed "$PY_BIN" -m mltok ingest -c "$CFG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
run_timed "$PY_BIN" -m mltok clean  -c "$CFG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}

echo ""
echo "=== 4. Fit Main ML-MinGram-WP-G1000 Tokenizer (CPU) ==="
run_timed "$PY_BIN" -m mltok run -c "$CFG" --stage intrinsic ${SET_ARGS[@]+"${SET_ARGS[@]}"}

echo ""
echo "=== 5. Locate Frozen Artifact, Verify Round-Trip, Card & FLORES-200 OOD ==="
VERIFY_ARGS=(-c "$CFG" --heldout "$HELDOUT_JSONL")
for item in "${SET_ITEMS[@]}"; do
    VERIFY_ARGS+=(--set "$item")
done
if [[ "$ENABLE_HF_PUBLISH" == "1" ]]; then
    VERIFY_ARGS+=(--push-hub "$HF_REPO" --hub-prefix "${HUB_PREFIX}/frozen")
fi
run_timed "$PY_BIN" -m experiments.mom_bpe.main_tok_verify "${VERIFY_ARGS[@]}"

echo ""
echo "DONE: Main ML-MinGram-WP-G1000 training & verification finished cleanly. Log: $LOG_FILE"
