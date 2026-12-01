import hashlib
import json
from argparse import Namespace

import pytest
import yaml

from mltok import cli, ingest, registry, runner
from mltok.lib import heldout
from mltok.lib.corpus_audit import validate_realized_quotas
from mltok.lib.io import data_fingerprint
from scripts.audit_nested_clean_corpora import audit


def test_absolute_quotas_reject_balanced_but_undersized_and_individual_shortfall():
    weights = {"a": 3, "b": 1}
    validate_realized_quotas({"a": 748, "b": 248}, 1000, weights, .99)
    with pytest.raises(ValueError, match="training bytes"):
        validate_realized_quotas({"a": 375, "b": 125}, 1000, weights, .99)
    with pytest.raises(ValueError, match="quota for b"):
        validate_realized_quotas({"a": 750, "b": 245}, 1000, weights, .99)


def test_postclean_rejects_before_publishing_undersized_generation(tmp_path):
    registry.load_plugins()
    raw = tmp_path / "syn.jsonl"
    raw.write_text('{"text":"One short input document","src":"syn"}\n')
    out = tmp_path / "clean"
    with pytest.raises(ValueError, match="Realized canonical training bytes"):
        ingest.clean_corpus([raw], out, [], eval_permille=0, max_train_mb=1, strict_balance=True,
                            min_train_fill=.99, canonical_normalizer="ml_conservative", preserve_existing=True)
    assert not out.exists()


def test_same_path_replacement_rejects_clean_reuse(tmp_path, monkeypatch):
    text = "Independent synthetic primary document."
    hold, optional = tmp_path / "heldout.jsonl", tmp_path / "optional.jsonl"
    hold.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    optional.write_text('{"text":"Independent optional development set."}\n', encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "schema": "mltok.heldout_receipt.v1", "normalizer": "ml_conservative",
        "expected_docs": 1, "expected_canonical_bytes": len(text),
        "expected_canonical_sha256": hashlib.sha256((text + "\n").encode()).hexdigest(),
        "file_lf_sha256": hashlib.sha256(hold.read_bytes()).hexdigest(),
    }))
    monkeypatch.setattr(heldout, "FLORES_RECEIPT", receipt)
    cfg = {"production": True, "name": "test", "store": "none", "sync": {"enabled": False},
           "paths": {key: str(tmp_path / key) for key in ("clean", "raw", "runs")},
           "ingest": {"strict_sources": True}, "components": {"normalizer": "ml_conservative"},
           "sources": [{"type": "synthetic", "id": "syn", "docs": 30, "seed": 13}],
           "filters": [{"type": "decontaminate", "strict": True, "receipt_path": str(receipt),
                        "paths": [str(hold)], "optional_paths": [str(optional)]}],
           "split": {"strict_balance": True, "max_train_mb": 1, "eval_permille": 300, "weights": {"syn": 1}}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    args = Namespace(config=str(path), set=[])
    cli.cmd_ingest(args)
    cli.cmd_clean(args)
    clean_receipt = tmp_path / "clean" / "clean_stats.json"
    original = clean_receipt.read_bytes()
    cli.cmd_clean(args)
    stats = json.loads(original)
    assert stats["decontamination_content"][1]["sha256"] == hashlib.sha256(optional.read_bytes()).hexdigest()
    optional.write_text('{"text":"A different development document at the same path."}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="current decontamination file contents"):
        cli.cmd_clean(args)
    with pytest.raises(ValueError, match="current decontamination file contents"):
        runner.verified_clean_generation(cfg)
    assert clean_receipt.read_bytes() == original


def test_production_occupancy_requires_exact_48000():
    run = object.__new__(runner.Run)
    run.cfg = {"production": True, "split": {"min_train_fill": .99}}
    run.require_production_occupancy({"occupied_vocab": 48000}, 48000)
    with pytest.raises(ValueError, match="48,000"):
        run.require_production_occupancy({"occupied_vocab": 48000}, 47999)
    with pytest.raises(ValueError, match="48,000"):
        run.require_production_occupancy({"occupied_vocab": 47999}, 48000)


def clean_fixture(root, texts):
    train = root / "train"
    train.mkdir(parents=True)
    shard = train / "chunk.jsonl"
    shard.write_text("".join(json.dumps({"text": text, "src": "a"}) + "\n" for text in texts))
    (root / "clean_stats.json").write_text(json.dumps({
        "canonical_normalizer": "ml_conservative", "target_share": {"a": 1},
        "quota_basis": "canonical_utf8", "clean_fingerprints": {"train": data_fingerprint([str(shard)])},
        "train_bytes": sum(len(text.encode()) for text in texts), "train_docs": len(texts),
    }))
    return root


def test_nested_verification_proves_exact_subset_and_detects_missing_hash(tmp_path):
    small = clean_fixture(tmp_path / "s", ["canonical A"])
    middle = clean_fixture(tmp_path / "m", ["canonical B", "canonical A"])
    large = clean_fixture(tmp_path / "l", ["canonical C", "canonical A", "canonical B"])
    assert audit([small, middle, large])["matched_mix_nested"]
    unrelated = clean_fixture(tmp_path / "x", ["canonical X", "canonical B", "canonical C"])
    result = audit([small, middle, unrelated])
    assert not result["matched_mix_nested"]
    assert result["pairs"][1]["missing"] == 1
