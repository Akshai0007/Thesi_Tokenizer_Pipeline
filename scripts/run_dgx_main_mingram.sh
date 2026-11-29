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

SET_ARGS=()
if [ -n "$HF_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    SET_ARGS+=(--set "store={"type":"hf_hub","repo":"${HF_REPO}","private":true,"prefix":"main_tokenizer"}")
fi
if [ -n "${EXTRA_SETS:-}" ]; then
    read -r -a EXTRA_ARR <<< "$EXTRA_SETS"
    SET_ARGS+=(--set "${EXTRA_ARR[@]}")
fi

LOG_DIR="/jupyter/socse.user63/nextgen-work/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/main_mingram_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== 1. Environment & Plugin Sanity Check ==="
"$PY_BIN" -m mltok sysinfo
"$PY_BIN" -m mltok check --kind algorithm --name ml_mingram

if [ -n "$HF_REPO" ] && [ -n "${HF_TOKEN:-}" ]; then
    echo ""
    echo "=== 2. Verify Private HF Store ($HF_REPO) ==="
    "$PY_BIN" -m mltok store-check -c "$CFG" "${SET_ARGS[@]}"
fi

echo ""
echo "=== 3. Ingest & Clean Balanced Malayalam Corpus ==="
"$PY_BIN" -m mltok ingest -c "$CFG" "${SET_ARGS[@]}"
"$PY_BIN" -m mltok clean  -c "$CFG" "${SET_ARGS[@]}"

echo ""
echo "=== 4. Fit Main ML-MinGram-WP-G1000 Tokenizer (CPU) ==="
"$PY_BIN" -m mltok run -c "$CFG" --stage intrinsic "${SET_ARGS[@]}"

echo ""
echo "=== 5. Locate Frozen Artifact, Verify Round-Trip & Audit FLORES-200 OOD ==="
"$PY_BIN" - "$CFG" "$HELDOUT_JSONL" <<'PY'
import hashlib, json, sys, yaml
from pathlib import Path
from tokenizers import Tokenizer
from mltok.lib.mingram_core import load_mingram_backend

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
heldout = Path(sys.argv[2])
run_dir = Path(cfg["paths"]["runs"]) / cfg["name"]

mg_files = sorted(run_dir.rglob("ml-mingram.json"))
if not mg_files:
    raise RuntimeError(f"No ml-mingram.json found under {run_dir}")
art_dir = mg_files[-1].parent
print("Champion artifact dir:", art_dir)

backend = load_mingram_backend(art_dir)
hf_tok_path = art_dir / "tokenizer.json"
hf_tok = Tokenizer.from_file(str(hf_tok_path)) if hf_tok_path.is_file() else None

manifest = {"artifact_dir": str(art_dir), "files": {}}
for p in sorted(art_dir.iterdir()):
    if p.is_file():
        manifest["files"][p.name] = {
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        print(f"  {p.name:30s} | {p.stat().st_size:10,d} B | {manifest['files'][p.name]['sha256'][:16]}...")

if heldout.is_file():
    docs = [json.loads(line) for line in heldout.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_bytes, total_ids, mismatches, hf_mismatches = 0, 0, 0, 0
    for row in docs:
        text = row["text"]
        enc = backend.encode(text)
        dec = backend.decode(enc.ids)
        if dec != enc.text:
            mismatches += 1
        if hf_tok is not None:
            hf_dec = hf_tok.decode(hf_tok.encode(text, add_special_tokens=False).ids, skip_special_tokens=False)
            if hf_dec != enc.text:
                hf_mismatches += 1
        total_bytes += len(enc.text.encode("utf-8"))
        total_ids += len(enc.ids)
    manifest["flores200_ood_check"] = {
        "docs": len(docs),
        "canonical_bytes": total_bytes,
        "mingram_ids": total_ids,
        "bytes_per_token": round(total_bytes / max(total_ids, 1), 4),
        "mingram_roundtrip_mismatches": mismatches,
        "hf_rust_roundtrip_mismatches": hf_mismatches,
    }
    print("FLORES-200 OOD Check:", json.dumps(manifest["flores200_ood_check"], indent=2))
    assert mismatches == 0, f"MinGram lossless round-trip failed on {mismatches} FLORES docs!"

out_manifest = art_dir / "production_manifest.json"
out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Saved verified manifest ->", out_manifest)
PY

echo ""
echo "DONE: Main ML-MinGram-WP-G1000 training & verification finished cleanly. Log: $LOG_FILE"
