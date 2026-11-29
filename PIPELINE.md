# PIPELINE.md — what every file does, and which ones you can swap

**Rule of the whole design:** every swappable piece is **one file** that depends only on a small fixed
contract (`mltok/contracts.py`) and the shared helpers (`mltok/lib/`). It never imports another plugin.
Replace that file (or edit one config entry) and nothing else changes. `python -m mltok check` proves a new
file fits *before* you run anything, and the cache is keyed on the file's source code, so a swap recomputes
exactly the results that depended on it.

```
config (YAML) ──► ENGINE (never edited) ──► asks the registry for plugins by name
                      │
  sources ─► filters ─► [dedup+split] ─► normalizer ─► pretokenizer ─► algorithm ─► metrics ─► proxy model ─► selector ─► best/
  (plugin)  (plugin)      (engine)        (plugin)      (plugin)       (plugin)    (plugin)    (plugin)      (plugin)
```

## 1. The nine swap points (plugins)

| # | Kind | You replace this when you want to… | Built-in files (`mltok/plugins/<kind>/`) | Config key |
|---|---|---|---|---|
| 1 | **source** | change/add a **dataset** | `hf_stream.py` (Hugging Face), `local_files.py` (your jsonl/txt/parquet), `synthetic.py` (tests) | `sources:` |
| 2 | **filter** | change **what counts as a good document** | `length.py`, `ml_ratio.py`, `line_repetition.py`, `decontaminate.py` (`decontaminate`) | `filters:` |
| 3 | **normalizer** | change **text normalization** | `identity.py` (`none`), `nfc.py`, `malayalam.py` (`ml`), `malayalam_conservative.py` (`ml_conservative`) | `components.normalizer`, `search.factors.normalizer` |
| 4 | **pretokenizer** | change **how text is cut before merging** | `whitespace.py` (`ws`), `word.py` (`word`), `script_runs.py`, `leading_space.py`, `leading_space_script_runs.py`, `lossless_word_prefix.py` | `components.pretokenizer` |
| 5 | **algorithm** | change **how the tokenizer is trained** | `mlbpe.py`, `hf_bpe.py`, `sentencepiece.py`, `mom_bpe.py`, `picky_bpe.py`, `boundary_guarded_hybrid.py`, `boundary_guarded_hybrid_v2.py`, `ml_mingram.py` (`ml_mingram`) | `components.algorithm` |
| 6 | **metric** | add/replace an **intrinsic measurement** | `basic.py`, `structure.py`, `roundtrip.py`, `stress.py`, `boundary_audit.py`, `boundary_offsets_v2.py`, `mom_surface.py` | `metrics:` |
| 7 | **proxy_model** | change the **test language model** | `gpt.py` | `proxy.model` |
| 8 | **selector** | change **how the winner is decided** | `default.py` | `selector:` |
| 9 | **store** | change **where checkpoints are pushed / restored from** (Hugging Face, a directory, S3 ...) | `hf_hub.py`, `local_dir.py`, `none.py` | `store:` |

Anything not in this table (engine, lib) is meant to stay as is.

## 2. Every file in the repo

### Engine — do not need to change when you swap things
| File | Role |
|---|---|
| `mltok/runner.py` | Orchestrates stages, one-factor-at-a-time search, caching/invalidation keys, per-GPU proxy workers, report. Knows no dataset, language or algorithm. |
| `mltok/ingest.py` | Runs `source` plugins into raw shards; applies `filter` plugins, exact dedup, deterministic train/eval split, sharding. |
| `mltok/proxy_train.py` | Trains/scores the proxy LM (data encoding, optimiser, mixed precision, micro-batching, bits-per-byte). Architecture comes from a `proxy_model` plugin. |
| `mltok/sync.py` | Checkpoint manager: batches/throttles pushes to whatever `store` plugin is configured, never lets a store error stop a run, restores finished work in a fresh session. |
| `mltok/registry.py` | `@register`, plugin discovery (built-in + your directories), source-code fingerprints. |
| `mltok/contracts.py` | The interface each plugin kind must satisfy (this file *is* the contract). |
| `mltok/contract_checks.py`, `mltok/templates.py` | `check` and `new-plugin` commands. |
| `mltok/cli.py`, `mltok/__main__.py` | Commands. |
| `mltok/gpu.py`, `mltok/selftest.py`, `mltok/verify.py` | Shared-GPU guard (60 GB cap), GPU self-test, exported-tokenizer compatibility check. |

### Library — shared helpers that plugins may import (keep the API stable)
| File | Role |
|---|---|
| `mltok/lib/bpe_core.py` | Language-agnostic constrained-BPE trainer + export to a plain HF `tokenizer.json`. The Malayalam rules are *arguments* (`token_ok`, `seed_pairs`), supplied by the algorithm plugin. |
| `mltok/lib/backends.py` | `HFBackend`, `SPMBackend`, `HubBackend`, tokenizer saving. |
| `mltok/lib/io.py` | Shard reading, word counting (multiprocess), alphabet selection, data fingerprints. |
| `mltok/lib/marker.py` | The word-start marker `▁` (owned by the engine so normalizers/pre-tokenizers stay unaware of it). |
| `mltok/lib/unicode_ml.py` | Malayalam character classes and the akshara (syllable) regex. |
| `mltok/lib/mingram_core.py`, `mltok/lib/uniform_prefix.py`, `mltok/lib/orthographic_units.py`, `mltok/lib/hybrid_units_v2.py` | Guarded Hard-EM Unigram (`ml_mingram`), uniform word prefix transport, akshara/orthographic units, and v2 guarded hybrid seed construction. |
| `mltok/lib/synth.py` | Synthetic text for smoke tests. |

### Plugins — the replaceable files: see the table in section 1.

### Config, scripts, and verification
`configs/*.yaml` (`smoke`, `scale_test`, `kaggle_dryrun`, `kaggle_small`, `dgx_confirm`, `dgx_final`, `dgx_full`, `dgx_final_mingram`), `scripts/run_dgx.sh`, `scripts/run_dgx_main_mingram.sh`, `scripts/build_zip.sh`, `experiments/mom_bpe/main_tok_verify.py`, `notebooks/kaggle_runner.ipynb`.

## 3. Dependency rules (enforced by tests)

* plugin → `mltok.contracts`, `mltok.registry`, `mltok.lib.*`, third-party libraries. **Nothing else.** (`mltok check` and `tests/test_contracts.py` fail a plugin that imports another plugin, an engine module, or uses a relative import.)
* `lib` → never imports plugins (test).
* engine → never imports plugins; it only asks the registry by name (test).

That is why you can replace any plugin file without touching its neighbours.

## 4. Swap recipes

**Change the dataset** (no code): edit `sources:` — e.g.
```yaml
sources:
  - {type: local_files, id: my_news, path: /data/news/*.jsonl.gz, text: text}
  - {type: hf_stream,  id: wiki,     hf: wikimedia/wikipedia, name: 20231101.ml, split: train, text: text}
```
**Change the dataset** (new loader, one file): `python -m mltok new-plugin source my_crawl --dir my_plugins`, fill in `iter_docs()` (yield `{"text":..., "src":...}`), then `python -m mltok check --file my_plugins/my_crawl.py`, add `plugins_dir: [my_plugins]` and `{type: my_crawl, id: crawl}` to the config.

**Change a normalizer / pre-tokenizer / algorithm / metric / proxy model / selector / filter:** same three steps with `new-plugin <kind> <name>`. To *replace a built-in* keep its name (e.g. a file registering `normalizer` `ml` in your `plugins_dir`): a later registration with the same (kind, name) wins, and `mltok plugins` prints the override.

**Try variants side by side:** list them under `search.factors`; values are names or `{type: name, param: value}`.
```yaml
search:
  factors:
    normalizer: [none, ml, {type: ml, zw: drop}]
    algorithm:  [mlbpe, mlbpe_plain, spm_unigram, my_algo]
```
Useful commands: `python -m mltok plugins` (what is registered, from which file), `python -m mltok check [--file F | --kind K --name N]`.

## 5. What a change recomputes (content-addressed cache)

Every result lives under a key built from the **source code + parameters** of each plugin it depends on, plus data fingerprints. Nothing is reused unless every ingredient is identical; nothing is recomputed unless an ingredient changed.

| You change… | Word table | Tokenizers | Metrics | Proxy LMs |
|---|---|---|---|---|
| a **dataset / filter / split** | all | all | all | all |
| the **normalizer** or **pretokenizer** file/params | affected variants | affected variants | affected | affected |
| the **algorithm** file/params | reused | that algorithm's variants | those | those |
| a **metric** plugin or the `metrics:` list | reused | **reused** | all | reused |
| the **proxy_model** file or proxy settings (incl. each new seed) | reused | reused | reused | affected seeds (historical `proxy_seed<N>-<key>.json` files are kept) |
| the **selector** | reused | reused | reused | reused (only the choice changes) |
| `vocab`, a factor value | only new variants | only new variants | new | new |

(Tested in `tests/test_plugins.py`: editing one normalizer file retrains only the variant that uses it; adding a metric retrains no tokenizer.)

Further efficiency built in: multi-process word counting (`resources.workers`), the Rust trainer for baselines, tokenizers shared across metric/proxy stages, one worker process per GPU for proxy runs (`proxy.gpus`), micro-batching for 16 GB GPUs, resumable runs (finished work is skipped), and a provenance block (plugin file hashes + data fingerprints) in `best/SELECTION.json` and `report.md`.

## 6. Contracts at a glance (full text in `mltok/contracts.py`)

| Kind | You implement | Must hold |
|---|---|---|
| source | `iter_docs()` → dicts with `text` (and optional `src`) | non-empty strings |
| filter | `keep(text) -> bool` | pure function of the text |
| normalizer | `normalize(text)` and `hf()` | the two give identical output (checked on 8 samples incl. empty string, old-style chillu, ZWNJ, emoji) |
| pretokenizer | `split(marked_text)` and `hf()` | pieces concatenate to the input; equals the HF pre-tokenizer |
| algorithm | `train(ctx) -> (Backend, info)`, `load(dir, normalizer)`; flags `needs_word_counts`, `uses_pretokenizer` | lossless round-trip; ids within vocab; `load` reproduces `train` |
| metric | `compute(backend, docs) -> dict` | flat, JSON-serialisable |
| proxy_model | `build(vocab, seq_len)` → `nn.Module` | `forward(idx[B,T]) -> logits[B,T,V]`, finite |
| selector | `eligible`, `score`, `proxy_score` | lower is better |
| store | `push(files, message)`, `pull(prefix, dir)`, optional `delete(paths)` | push→pull restores bytes exactly; pull never overwrites local files; unknown prefix → 0, no error; writes only under its own prefix |

Standard result keys other plugins may rely on: `fertility`, `bytes_per_token`, `roundtrip_ok`, `stress_roundtrip_ok`, `unk_rate`, `mark_start_rate`, `akshara_break_rate`, `bpb`. If you replace a metric and drop a key the selector needs, `selector` will raise a clear `KeyError` naming it; add the key or change the selector's `rank_by`.

## 7. Known limits of the plug-in design (honest)

* Plugins are independent of *each other*, not of the contract: if the contract itself changes (`mltok/contracts.py`), plugins may need an update. The contract is small and covered by tests.
* `lib` is a shared API. Changing it (rare) can affect several plugins — the test-suite exists to catch that.
* Plugins that need extra Python packages (e.g. `pyarrow` for parquet) must have them installed; the registry reports import failures in `mltok plugins` instead of crashing the run.
* The akshara-level constraint and seeds live in `plugins/algorithm/mlbpe.py` (Malayalam-specific by design). A different language needs its own algorithm/normalizer/filter files, not engine changes.

## 8. Checkpoints and resume (`store` + `sync`)

Config: `store: {type: hf_hub, repo: user/name, private: true, prefix: kaggle}` (default `none`) and
`sync: {min_interval_s: 120, ckpt_push_interval_s: 900, restore: true, include_cache: true, include_checkpoints: true, include_data: false}`.
The Hub client accepts credentials from the environment or the Hugging Face CLI credential store. Keep token values out of configuration files.

| Level | What is saved | When | How a restart uses it |
|---|---|---|---|
| finished unit | word table, trained tokenizer, `metrics.json`, each `proxy_seed<N>-<key>.json`, report, `best/`, `freeze.json` | right after the unit finishes (batched, at most every `min_interval_s`; forced at stage end, on error and on exit) | `restore` pulls them; the content-addressed cache reuses every one whose key still matches |
| inside a proxy-LM run | model, optimizer, scaler, sampler and global RNG state at configured intervals and at the final optimizer step | atomically written locally; sync throttles intermediate pushes and flushes at stage boundaries | resume from the latest usable generation, or evaluate without repeating optimizer steps when the final checkpoint exists |
| cleaned data | shards | only with `sync.include_data: true` (can be GBs) | otherwise re-ingest + re-clean; cleaning is deterministic, so cache keys still match |

* A store failure (network, token, rate limit) is logged and the files stay queued; the run continues. It is retried at the next flush.
* The `hf_hub` store defaults to private repositories and checks the actual visibility before writing. Authenticate on an approved terminal using the interactive `hf auth login` prompt, or inject `HF_TOKEN` (or the configured `token_env`) through a secret provider. Keep token values out of command arguments, configuration, notebooks and logs. Hub authentication and permission failures are reported separately from missing snapshot artifacts.
* Hub snapshots name blobs by SHA-256 under the configured prefix. Unchanged blobs, including retained checkpoint generations, are shared across manifests. Each manifest records the experiment name, configuration and corpus fingerprints, artifact paths, byte sizes, hashes, and the commit from which the artifacts were read back and verified. The completion manifest is written in a later commit, guarded by the expected parent revision. A failed upload leaves previous snapshots intact. Re-run `mltok push -c CONFIG` to verify and publish from the local tree after a restart.
* `mltok restore -c CONFIG --what run` chooses the latest compatible verified snapshot. Use `--snapshot ID` to select one explicitly or `--what all` when one manifest contains both run and cleaned data. An artifact is read from the manifest's pinned revision and verified before any destination is installed. Use fresh destination directories when local contents differ. A two-directory installation has a local journal, so a retry completes the same snapshot. A restored run records its corpus fingerprint and checks it before training. Use `--what data` to restore a standalone corpus snapshot for a fresh run.
* Legacy Hub files at mutable paths remain in place. Import those files into a separate local directory using an explicit trusted export, validate the checkpoint and experiment provenance, then publish from that tree if appropriate. Automatic Hub restore considers only verified manifests. Stores that implement only the original `push` and `pull` interface retain legacy behavior.
* Automatic verified restore stops the run on an access or integrity error. An absent snapshot or an absent requested scope is reported explicitly. A data-only snapshot never substitutes for a combined run-and-data restore.
* Tokenizer, metric, baseline, and proxy cache keys include the ordered contents of the corpus shards they use. Artifacts created under the earlier filename-and-size keys remain available for historical inspection. New experiments compute results under content-based keys. Use a fresh run name if the existing selection and reports also need to remain in place.
* `mltok snapshot-cleanup-plan -c CONFIG --retain 2` is read-only. It shows exact older manifest paths for **review**, with an empty deletion list. Every snapshot and blob remains protected. Remote deletion and automatic history squashing are disabled. Failed uploads can leave unreferenced blobs and distinct checkpoint bytes still consume storage. Any future deletion requires explicit approval and a repository-wide reference and recovery check.
* Not checkpointed (honest limits): **mid-way through one BPE training** and **mid-way through word counting of one shard** — those are minutes-scale units that are simply redone. Everything before and after them is saved.
* The current and previous proxy checkpoint files remain available after result publication. A verified local result is reused on retry and queued again for sync. There is no automatic checkpoint retirement. Future cleanup requires approval and verified replacements and backups.
* Proxy artifact names include a key for corpus contents, evaluation sample size, model, execution settings, and runtime versions. Historical unkeyed files are preserved for review. The runner starts a separate keyed experiment because the old result identity did not establish compatibility. Legacy checkpoint loading remains available when the training engine is given the checkpoint explicitly.
* Proxy checkpoints record the completed step and schedule settings. The warmup/cosine rate is computed from the step, so it has no separate mutable scheduler state. Recovery checks the archive CRCs and new checkpoints also verify the run key, effective settings, and encoded train/eval fingerprints. If neither generation can be restored, the run stops with the files preserved. Load checkpoints only from trusted writers.
* The CPU test with dropout demonstrates exact continuation under the tested software and deterministic settings. Bitwise continuation depends on matching software, hardware, numerical settings, and deterministic operations. Legacy checkpoints lack the full RNG and input metadata. A crash before the first durable save can repeat work, and a crash after the final save can repeat evaluation. Backup availability after loss of the local disk depends on the store having received the checkpoint.

## 9. Data mixing, SentencePiece export, known limits (added after the first real run — see RESULTS_LOG.md)

* **Source mixing.** `split.balance: true` (default) interleaves raw sources by `split.weights` (default equal) so a `max_train_mb` cap is *shared*; `false` reads files one after another and the first source fills the cap alone. Per-source training bytes and `train_share` are written to `clean_stats.json`; the freeze checklist fails if one source exceeds 90 %. The eval split mirrors the raw pool (per-source fertility is reported, so out-of-domain effects are visible).
* **`resources.max_word_types`** caps the word table used by `mlbpe` only; a warning prints if the kept types cover < 97 % of the text (algorithms that stream all text are then not comparable).
* **SentencePiece Unigram -> Hugging Face.** `spm_unigram` writes `tokenizer.json` next to `spm.model` (rebuilt piece table, byte fallback, digit splitting, our normalizer). Each export is parity-checked against SentencePiece on sample text + built-in edge cases: *identical ids* or an *exact Viterbi score tie* are accepted, anything else rejects the export (`info.hf_export`). For an older run: `python -m mltok export-hf --spm <best>/spm.model --normalizer ml`. `spm_bpe` is not converted (HF BPE is a different model class).
* **Known limitations.** Text containing special tokens does not round-trip exactly (marker added per segment); plain-text pretraining is unaffected. SentencePiece and the converted tokenizer can break an exact Viterbi tie differently (rare, equally probable, lossless).

## 10. Sync details learned from a real run
* Pushes run in a **background thread**; training never waits on the network. Stage ends, errors and exits use `flush(force=True)` and wait.
* For Hub backups, only a `verified remote snapshot` message indicates successful backup. A failed snapshot leaves local artifacts intact and is retried on forced shutdown or manual push. Parallel proxy workers write locally and the parent publishes the combined state after the workers join. Single-process runs can publish intermediate checkpoints in the background. Large backups require local staging space and read-back bandwidth.
* Background checkpoint pushes wait for a full `ckpt_push_interval_s` (default 900 s). Forced stage-end and worker-exit flushes bypass this interval.
* A file modified while it is uploading stays queued and is re-pushed.
* `proxy_summary.json` stores per-variant seed statistics; the freeze checklist uses the **standard error of the difference** between two seed-averaged BPBs (>= 2 required, 2-3 labelled borderline).

## 11. Pinning a decision, and the two DGX steps
* `python -m mltok pin -c <cfg> --variant <name> --reason "<why>"` copies a finished, **eligible** variant to `best/` and writes `SELECTION.json` with `pinned: {reason, proxy_winner, bpb_gap_pct, z_vs_proxy_winner}` + provenance. The reference ("proxy winner") is the best *eligible* variant, so a lossy tokenizer can never be the benchmark. The notebook's freeze gate then requires the pinned choice to give up < 1 % BPB.
* `configs/dgx_confirm.yaml` — step 1: Unigram 32K/48K/64K and the best BPE on a `small` proxy (3 seeds, 8 GB balanced text). `configs/dgx_final.yaml` — step 2: train the decided tokenizer on all data, no proxies. `scripts/run_dgx.sh <gpu> <config>`.
* `tests/test_configs.py` validates every shipped config (plugins exist, params construct, vocab is a multiple of 64, DGX configs never use `gpus: auto` and stay within the 60 GB cap).
