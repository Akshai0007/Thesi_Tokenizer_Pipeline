"""Stage 4 regression tests for strict balanced corpus cleaning and shortfall policies."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from mltok import registry
from mltok.ingest import clean_corpus
from mltok.lib.io import iter_docs, list_shards


def _write_source(path: Path, src_id: str, count: int, rep: int = 8) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i in range(count):
            text = f"{src_id} പ്രമാണം {i} " + ("മലയാളം ഭാഷാ പഠനം വാക്യം " * rep) + f" അവസാനം {i}."
            f.write(json.dumps({"text": text, "src": src_id}, ensure_ascii=False) + "\n")


def test_strict_balance_decimal_mb_target_and_disjoint_train_eval(tmp_path):
    registry.load_plugins()
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_source(raw / "fineweb2.jsonl.gz", "fineweb2", 400)
    _write_source(raw / "sangraha.jsonl.gz", "sangraha", 400)
    _write_source(raw / "wikipedia.jsonl.gz", "wikipedia", 400)

    clean = tmp_path / "clean"
    stats = clean_corpus(
        list_shards(raw),
        clean,
        filters=[{"type": "length", "min_chars": 20}],
        max_train_mb=0.1,
        eval_permille=80,
        balance=True,
        weights={"fineweb2": 0.4, "sangraha": 0.3, "wikipedia": 0.3},
        strict_balance=True,
        shortfall_policy="fail",
        share_tolerance=0.03,
        log=lambda *_: None,
    )
    assert stats["cap_bytes_unit"] == "decimal_mb_1e6"
    assert stats["target_train_bytes"] == 100_000
    assert 97_000 <= stats["train_bytes"] <= 100_000
    assert stats["train_eval_hash_overlap"] == 0
    assert abs(stats["train_share"]["fineweb2"] - 0.4) <= 0.03
    assert abs(stats["train_share"]["sangraha"] - 0.3) <= 0.03
    assert abs(stats["train_share"]["wikipedia"] - 0.3) <= 0.03

    train_texts = {t for p in (clean / "train").glob("*.jsonl.gz") for t, _ in iter_docs(p)}
    eval_texts = {t for p in (clean / "eval").glob("*.jsonl.gz") for t, _ in iter_docs(p)}
    assert train_texts.isdisjoint(eval_texts)
    assert len(eval_texts) > 0


def test_shortfall_policy_fail_vs_scale_down_vs_reallocate(tmp_path):
    registry.load_plugins()
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_source(raw / "fineweb2.jsonl.gz", "fineweb2", 500)
    _write_source(raw / "sangraha.jsonl.gz", "sangraha", 500)
    _write_source(raw / "wikipedia.jsonl.gz", "wikipedia", 25)  # exhausts early

    flt = [{"type": "length", "min_chars": 20}]
    weights = {"fineweb2": 0.4, "sangraha": 0.3, "wikipedia": 0.3}

    with pytest.raises(RuntimeError, match="exhausted"):
        clean_corpus(
            list_shards(raw),
            tmp_path / "clean_fail",
            flt,
            max_train_mb=0.2,
            eval_permille=0,
            balance=True,
            weights=weights,
            strict_balance=True,
            shortfall_policy="fail",
            log=lambda *_: None,
        )

    scaled = clean_corpus(
        list_shards(raw),
        tmp_path / "clean_scaled",
        flt,
        max_train_mb=0.2,
        eval_permille=0,
        balance=True,
        weights=weights,
        strict_balance=True,
        shortfall_policy="scale_down",
        share_tolerance=0.05,
        log=lambda *_: None,
    )
    assert "wikipedia" in scaled["exhausted_sources"]
    assert scaled["effective_train_cap_bytes"] < scaled["target_train_bytes"]
    assert abs(scaled["train_share"]["fineweb2"] - 0.4) <= 0.05
    assert abs(scaled["train_share"]["wikipedia"] - 0.3) <= 0.05

    reallocated = clean_corpus(
        list_shards(raw),
        tmp_path / "clean_realloc",
        flt,
        max_train_mb=0.2,
        eval_permille=0,
        balance=True,
        weights=weights,
        strict_balance=False,
        shortfall_policy="reallocate",
        log=lambda *_: None,
    )
    assert reallocated["train_bytes"] >= 200_000
    assert reallocated["train_share"]["wikipedia"] < 0.15


def test_clean_corpus_validation_and_decontaminate_breakdown(tmp_path):
    registry.load_plugins()
    raw = tmp_path / "raw"
    raw.mkdir()
    leaked = "തിരുവനന്തപുരം കേരളത്തിലെ ഒരു പ്രധാന നഗരമാണ് ഇവിടെ വിദ്യാർത്ഥികൾ പഠിക്കുന്നു."
    with gzip.open(raw / "src.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"text": leaked, "src": "src"}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"text": "മുന്നൊട്ട് " + leaked[:40] + " പിന്നൊട്ട്", "src": "src"}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"text": "വയനാട്ടിലെ തേയിലത്തോട്ടങ്ങളും മഞ്ഞുമൂടിയ മലനിരകളും മനോഹരമാണ്.", "src": "src"}, ensure_ascii=False) + "\n")

    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(json.dumps({"text": leaked}, ensure_ascii=False) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="shortfall_policy"):
        clean_corpus(list_shards(raw), tmp_path / "bad_pol", [], shortfall_policy="invalid", log=lambda *_: None)
    with pytest.raises(ValueError, match="strict_balance=True requires balance=True"):
        clean_corpus(list_shards(raw), tmp_path / "bad_bal", [], balance=False, strict_balance=True, log=lambda *_: None)

    stats = clean_corpus(
        list_shards(raw),
        tmp_path / "clean_decon",
        filters=[{"type": "decontaminate", "paths": [str(heldout)], "strict": True}],
        eval_permille=0,
        log=lambda *_: None,
    )
    assert stats["filtered_by_decontaminate"] == 2
    assert stats["decontaminate_drop_counts"]["exact"] == 1
    assert stats["decontaminate_drop_counts"]["substring"] == 1
    assert stats["train_docs"] == 1
