# MinGram production procedure

## Corpus and artifacts

- Strict ingestion accepts full Hugging Face commit IDs. Each source receipt covers resolved settings, plugin source, gzip size and SHA-256. Use a new raw directory if the source identity changes. Rerun to install a verified pending source after interruption. Retain files with missing or mismatched receipts for audit.
- Production requires the exact committed FLORES file in its LF or CRLF representation. Filtering and scoring use its pinned receipt and conservative normalizer. Cleaning and deduplication use canonical UTF-8 bytes for splitting and quotas. Shards retain complete cleaned documents.
- Strict caps use decimal MB. A whole document is skipped if it would exceed the global or applicable source cap. The `fail` policy accepts byte shortfall and share deviation within the configured tolerance. The `scale_down` policy can reduce the accepted target after source exhaustion, subject to the final share check. The `reallocate` policy allows sources to fill unused capacity within the global cap and still applies the final share check in strict mode. Receipts record accepted bytes and quota rejections. Historical non-strict cleaning keeps its original behavior.
- Completed production clean generations and tokenizer packages are immutable. Reruns verify and reuse compatible outputs. Use a new production name and output directories for intentional scientific changes. Verified variants live under `variants/` and `production_selection.json` points to the selected variant.
- Non-executable checkpoint generations accumulate until an explicitly approved retirement procedure verifies replacements and backups. Use read-only HF restoration and writable synchronization in separate sessions. Legacy checkpoints require trusted offline migration.

## Boundary metric recalculation

The legacy regex and native orthographic unitizer disagreed on 23 internal sites across 20 canonical FLORES articles. Thirteen legacy-only boundaries split U+0D7B U+0D4D U+0D31 (chillu N, virama, RRA). Ten native-only boundaries separate an independent vowel from a preceding virama or virama+ZWJ sequence. U+0D00 has a separate regression fixture.

Run the registered `akshara_offsets_v2` metric on each frozen arm's native backend and the same ordered held-out input. Verify each saved tokenizer hash and corpus receipt, record the evaluator source identity, and save all seven arm reports and paired deltas under a new output identity. The rate uses distinct token starts per 1,000 internal reference sites in units containing Malayalam. Confirm which backends supply original-character offsets and record unavailable arms explicitly. This calculation requires encoding and offsets. Historical boundary metrics and BPB retain their recorded identities.

## CPU profile and DGX sequence

Both profiles share the raw directory, source revisions, source limits, filters, evaluation split rule, normalization, and algorithm settings. Separate clean/run directories and requested 100 MB versus 300 MB training caps are intentional. Compare actual canonical accepted bytes. Compare cold with cold or resumed with resumed. RSS is the Python process lifetime high-water mark, and disk fields include sampled peaks and final logical sizes. Sampled peaks are lower bounds and can miss short-lived files. Workspace directories can overlap, so do not add their sizes together.

Run notebook stage 1 with a separately approved, published full source commit, then stages 2–8 for resources, source and input checks. Use read-only credentials for stage 9 only when restoration is approved. Supply the verified raw inventory or separately approve stage 12. Review the approved profiling runs from stages 10–11 before proceeding to stages 13–17. Stage 18 is a separate opt-in with a private destination and pinned byte verification. Stage 19 reports local receipts.
