"""Fit one Stage 4 candidate from the existing verified T300-U clean corpus."""
import argparse
import copy
import os
from pathlib import Path

from mltok import registry
from mltok.contracts import TrainContext
from mltok.lib.bpe_core import DEFAULT_SPECIALS
from mltok.lib.io import data_fingerprint, list_shards
from mltok.lib.stage4_seed import RECEIPT
from mltok.runner import load_config
from mltok.snapshots import _lock, file_identity, identity
from scripts.freeze_and_score_stage4_ablation import json_bytes, load_panel, read_json, sha, write_new

CONFIG_KEYS = ("components", "filters", "split", "sources", "resources", "search", "metrics")
OPTION = "stage4_bare_akshara_seed_limit"
CANDIDATE_RECEIPT = "stage4_fit.json"
CLEAN_BYTES = 299_998_814


def clean_identity(path):
    receipt = path / "clean_stats.json"
    stats = read_json(receipt)
    actual = {name: data_fingerprint(list_shards(path / name)) for name in ("train", "eval")}
    if (stats.get("train_bytes") != CLEAN_BYTES or stats.get("target_train_bytes") != 300_000_000
            or stats.get("canonical_normalizer") != "ml_conservative" or stats.get("quota_basis") != "canonical_utf8"
            or actual != stats.get("clean_fingerprints") or (path / ".mltok-cleaning").exists()):
        raise ValueError("Clean corpus differs from the verified T300-U training and evaluation shards")
    return {"receipt_sha256": file_identity(receipt)[1], **actual, "train_bytes": CLEAN_BYTES,
            "sources": sorted(stats["train_share"])}


def inventory(path, names):
    result = {}
    for name in names:
        size, digest = file_identity(path / name)
        result[name] = {"size": size, "sha256": digest}
    return result


def baseline_identity(path, clean):
    record = read_json(path / "tokenizer.ok")
    variant = read_json(path / "variant.json")
    production = record["_production_identity"]
    native_path = path / "ml-mingram.json"
    native = read_json(native_path)
    binding = {key: clean[key] for key in ("train", "eval", "receipt_sha256")}
    if (production.get("clean") != binding or native.get("data_fingerprint") != clean["train"]
            or record.get("canonical_bytes") != CLEAN_BYTES or record.get("occupied_vocab") != 48000
            or record.get("word_mass_covered") != 1
            or variant.get("vocab") != 48000 or variant["algorithm"].get("type") != "ml_mingram"
            or variant["algorithm"].get(OPTION, 0) != 0 or native.get("specials") != production["specials"]
            or record["_artifact_identity"].get("ml-mingram.json") != inventory(path, ["ml-mingram.json"])["ml-mingram.json"]):
        raise ValueError("Baseline does not have compatible uncapped T300-U fit and artifact receipts")
    return production["configuration"], variant, native, inventory(path, ["ml-mingram.json", "tokenizer.ok", "variant.json"])


def fit_identity(cfg, base, clean, panel_manifest):
    if (cfg.get("production") is not True or cfg.get("store") != "none" or cfg.get("sync", {}).get("enabled") is not False
            or cfg.get("proxy", {}).get("enabled") is not False or cfg.get("hub_access", "disabled") != "disabled"
            or cfg["resources"].get("checkpoint", True) is not True or cfg["resources"].get("checkpoint_dir")
            or cfg["resources"].get("max_word_types") != 0 or cfg["resources"].get("max_docs_per_shard", 0)
            or cfg["components"].get("vocab") != 48000 or cfg["components"]["algorithm"].get(OPTION) != 64):
        raise ValueError("Stage 4 requires the offline uncapped 48K Seed-64 recipe")
    configuration = {key: cfg[key] for key in CONFIG_KEYS if key in cfg}
    without_selection = copy.deepcopy(configuration)
    del without_selection["components"]["algorithm"][OPTION]
    base_config, base_variant, native, base_files = baseline_identity(base, clean)
    if identity(without_selection) != base_config:
        raise ValueError("Resolved settings differ from the T300-U fit beyond the Stage 4 seed option")
    components = cfg["components"]
    for key in ("normalizer", "pretokenizer", "algorithm"):
        if registry.spec_of(without_selection["components"][key]) != base_variant[key]:
            raise ValueError("Baseline variant does not match the pinned configuration")
    specials = cfg.get("specials", DEFAULT_SPECIALS)
    if specials != native["specials"]:
        raise ValueError("Baseline reserved IDs differ")
    return {"schema": "mltok.stage4_fit.v1", "configuration": configuration, "baseline_configuration": base_config,
            "clean": clean, "baseline_files": base_files, "panel_manifest_sha256": sha(panel_manifest.read_bytes()),
            "seed_limit": components["algorithm"][OPTION],
            "special_ids": {token: index for index, token in enumerate(specials)},
            "provenance": "full_training_count_table_only"}


def verify_fit(path, base, panel_manifest, panel, fit=None):
    if fit is None:
        fit = read_json(path / CANDIDATE_RECEIPT)
    base_config, _, old_native, base_files = baseline_identity(base, panel["clean"])
    configuration = copy.deepcopy(fit["configuration"])
    native = read_json(path / "ml-mingram.json")
    file_names = (RECEIPT, "ml-mingram.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    if (configuration["components"]["algorithm"].pop(OPTION, None) != 64
            or fit.get("schema") != "mltok.stage4_fit.v1" or fit.get("provenance") != "full_training_count_table_only"
            or configuration["resources"].get("max_word_types") != 0
            or identity(configuration) != base_config or fit.get("baseline_configuration") != base_config
            or fit.get("panel_manifest_sha256") != sha(panel_manifest.read_bytes())
            or fit.get("clean") != panel["clean"] or fit.get("baseline_files") != base_files
            or fit.get("files") != inventory(path, file_names)
            or native.get("data_fingerprint") != panel["clean"]["train"]
            or native.get("preprocessing") != old_native.get("preprocessing")
            or any(native.get(key) != old_native.get(key) for key in
                   ("specials", "encoder", "runtime", "schema", "vocab_size", "uniform_prefix",
                    "akshara_guard_milli", "orthographic_guard_milli", "picky_threshold_milli", "seed_multiplier",
                    "alphabet_coverage", "initial", "atoms"))):
        raise ValueError("Stage 4 experimental identity failed verification")
    return fit


def fit(config_path, clean, base, panel_manifest):
    cfg = load_config(str(config_path), {"paths.clean": str(clean)})
    if cfg.get("plugins_dir") or os.environ.get("MLTOK_PLUGINS"):
        raise ValueError("Stage 4 requires the pinned built-in plugins")
    output = (Path(cfg["paths"]["runs"]) / cfg["name"]).resolve()
    for protected in (clean, base, panel_manifest.parent):
        protected = protected.resolve()
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Candidate output must be isolated from historical artifacts and the panel")
    panel, _ = load_panel(panel_manifest)
    clean_binding = clean_identity(clean)
    if panel["clean"] != clean_binding:
        raise ValueError("The panel was frozen against a different clean corpus")
    provenance = fit_identity(cfg, base, clean_binding, panel_manifest)
    registry.load_plugins()
    output.mkdir(parents=True, exist_ok=True)
    with _lock(output / ".stage4-fit.lock"):
        completed = output / CANDIDATE_RECEIPT
        if completed.exists():
            verify_fit(output, base, panel_manifest, panel)
            return output
        intent = output / ".stage4-fit-intent.json"
        intent_bytes = json_bytes(provenance)
        if intent.exists():
            if intent.read_bytes() != intent_bytes:
                raise ValueError("Existing Stage 4 intent belongs to another experiment")
        else:
            if any(p.name != ".stage4-fit.lock" for p in output.iterdir()):
                raise ValueError("Candidate directory contains unrelated artifacts")
            write_new(intent, intent_bytes)
        comp = cfg["components"]
        algo = registry.make("algorithm", comp["algorithm"])
        _, meta = algo.train(TrainContext(
            vocab=48000, specials=cfg.get("specials", DEFAULT_SPECIALS),
            normalizer=registry.make("normalizer", comp["normalizer"]),
            pretokenizer=registry.make("pretokenizer", comp["pretokenizer"]),
            out_dir=output, word_counts=None, shard_paths=list_shards(clean / "train"),
            resources=cfg["resources"], log=print,
        ))
        shard_identity = clean_identity(clean)
        if shard_identity != clean_binding or meta["canonical_bytes"] != CLEAN_BYTES:
            raise ValueError("Actual fit exposure differs from the frozen 300 MB corpus")
        files = inventory(output, (RECEIPT, "ml-mingram.json", "tokenizer.json", "tokenizer_config.json",
                                   "special_tokens_map.json"))
        if meta["stage4_seed_augmentation"]["sha256"] != files[RECEIPT]["sha256"]:
            raise ValueError("Stage 4 augmentation receipt differs")
        result = {**provenance, "files": files, "trainer_metadata": meta}
        verify_fit(output, base, panel_manifest, panel, result)
        write_new(completed, json_bytes(result))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "clean", "baseline-artifact", "panel-manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--skip-ingest", action="store_true", required=True,
                        help="Explicitly authorize reuse of the verified clean corpus")
    args = parser.parse_args()
    print(fit(args.config, args.clean, args.baseline_artifact, args.panel_manifest))


if __name__ == "__main__":
    main()
