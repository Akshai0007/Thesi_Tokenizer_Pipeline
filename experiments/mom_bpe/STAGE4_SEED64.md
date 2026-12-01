# Stage 4 Seed-64 DGX run

Use the isolated checkout `/jupyter/socse.user63/mingram-stage4-ablation`. Retrieve the local review branch through an approved source transfer, for example a Git bundle of `research/stage4-bare-akshara-seed64`. Verify the reviewed commit with `git rev-parse HEAD` before running. The fit writes below the new checkout's `runs/seed64` directory. It reads the historical clean corpus and baseline fit in place and uses local CPU execution.

Set these paths to the verified T300-U generations on DGX. The candidate YAML is an exact template based on the checked-in 300 MB profile with the type cap disabled. If T300-U used different resolved settings such as workers or threads, copy those exact settings into a new local candidate YAML. Keep the candidate name and runs directory isolated and add only the Stage 4 parameter to the historical algorithm settings. The driver checks the historical completion record against the resolved configuration digest before starting.

The duplicate-group JSON maps canonical document SHA-256 to a stable duplicate-group ID. Supply it for all eligible held-out documents and include excluded documents belonging to their groups. Source groups must belong to one bootstrap stratum. Supply each inspected development slice as text JSONL or a newline-delimited hash list, including any historical plots' underlying panel. Supply the sealed benchmark hash list through its custodian when one exists. An exact-hash check and an incomplete group inventory cannot establish near-duplicate independence. Keep the panel and result directories local.

```bash
set -euo pipefail
cd /jupyter/socse.user63/mingram-stage4-ablation
git rev-parse HEAD
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
CLEAN=/absolute/path/to/T300-U/clean
BASE=/absolute/path/to/T300-U/variant
FLORES=/jupyter/socse.user63/nextgen-work/local_uploads/flores200_mal_Mlym_heldout.jsonl
SCALE_A=/absolute/path/to/scale-a-validation.jsonl
PREVIOUS=/absolute/path/to/other-inspected-hashes.txt
GROUPS=/absolute/path/to/frozen-duplicate-groups.json
PANEL="$PWD/decision-panel"
CANDIDATE="$PWD/runs/seed64"
CFG=configs/dgx_ablation_mingram_300mb_stage4_seed64.yaml

# Add --sealed-hashes /absolute/path/to/sealed-hashes.txt if such a benchmark exists.
python -B -m scripts.freeze_and_score_stage4_ablation freeze-panel \
  --clean "$CLEAN" --flores "$FLORES" --exclude-jsonl "$SCALE_A" \
  --exclude-hashes "$PREVIOUS" --duplicate-groups "$GROUPS" --out "$PANEL"

python -B -m scripts.run_stage4_ablation --skip-ingest --config "$CFG" \
  --clean "$CLEAN" --baseline-artifact "$BASE" --panel-manifest "$PANEL/panel_manifest.json"

python -B -m scripts.freeze_and_score_stage4_ablation evaluate \
  --panel-manifest "$PANEL/panel_manifest.json" --baseline-artifact "$BASE" \
  --candidate-artifact "$CANDIDATE" --fidelity-fixtures audit/48k-baseline/fidelity-cases.json \
  --out "$PANEL/acceptance.json"
```

The fit requires the original variant directory with `tokenizer.ok`, `variant.json` and the hash-verified native artifact. A matching checkpoint can resume by repeating the fit command. The evaluator publishes one exclusive JSON result and exits with status 1 when a scientific gate fails. An invalid or unverified input stops the run. Select the historical T300-U recipe when the gate fails or the fresh panel yields inconclusive evidence. Plan CPU time from the historical uncapped fit of roughly 27 minutes plus counting and scoring.
