"""Stage 3 regression tests for pinned corpus provenance and strict ingestion."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from mltok import contract_checks, registry
from mltok.ingest import ingest_sources

REPO = Path(__file__).resolve().parents[1]


def test_dgx_final_config_pins_source_revisions_and_licenses():
    cfg = yaml.safe_load((REPO / "configs/dgx_final_mingram.yaml").read_text(encoding="utf-8"))
    assert cfg["ingest"]["strict_sources"] is True
    expected = {
        "fineweb2": ("af9c13333eb981300149d5ca60a8e9d659b276b9", "odc-by"),
        "wikipedia": ("b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "cc-by-sa-3.0"),
        "sangraha": ("8b813c3f62d37b2fa174d68c31e8b35ae2fe85e8", "cc-by-4.0"),
    }
    by_id = {s["id"]: s for s in cfg["sources"]}
    assert set(by_id) == set(expected)
    for sid, (rev, lic) in expected.items():
        assert by_id[sid]["revision"] == rev
        assert by_id[sid]["license"] == lic
    assert contract_checks.check_independence(str(REPO / "mltok/plugins/source/hf_stream.py"))[0][0] == "PASS"


def test_hf_stream_passes_revision_and_exposes_fingerprint(monkeypatch):
    registry.load_plugins()
    captured = {}

    def fake_load_dataset(hf, split="train", streaming=True, **kw):
        captured["hf"] = hf
        captured["split"] = split
        captured["streaming"] = streaming
        captured["kw"] = kw
        return iter([{"text": "മലയാളം പരീക്ഷണ വാക്യം ഒന്ന്."}])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake_load_dataset))
    src_a = registry.make(
        "source",
        {
            "type": "hf_stream",
            "id": "fw",
            "hf": "HuggingFaceFW/fineweb-2",
            "name": "mal_Mlym",
            "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
            "license": "odc-by",
        },
    )
    docs = list(src_a.iter_docs())
    assert len(docs) == 1
    assert captured["kw"]["revision"] == "af9c13333eb981300149d5ca60a8e9d659b276b9"

    src_b = registry.make(
        "source",
        {
            "type": "hf_stream",
            "id": "fw",
            "hf": "HuggingFaceFW/fineweb-2",
            "name": "mal_Mlym",
            "revision": "0" * 40,
            "license": "odc-by",
        },
    )
    assert src_a.fingerprint_dependencies() != src_b.fingerprint_dependencies()


def test_ingest_sources_strict_vs_legacy_and_manifest_receipt(tmp_path, monkeypatch):
    registry.load_plugins()

    # Missing revision rejected under strict_sources=True
    with pytest.raises(ValueError, match="pin a 'revision'"):
        ingest_sources(
            [{"type": "hf_stream", "id": "fw", "hf": "org/ds"}],
            tmp_path / "raw_missing_rev",
            log=lambda *_: None,
            strict_sources=True,
        )

    # Failing source aborts under strict_sources=True and leaves no .partial artifact
    def failing_load(*args, **kwargs):
        raise ConnectionError("network offline")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=failing_load))
    raw_strict = tmp_path / "raw_strict"
    with pytest.raises(RuntimeError, match="FAILED"):
        ingest_sources(
            [{"type": "hf_stream", "id": "fw", "hf": "org/ds", "revision": "a" * 40}],
            raw_strict,
            log=lambda *_: None,
            strict_sources=True,
        )
    assert not list(raw_strict.glob("*.partial"))
    assert not list(raw_strict.glob("*.jsonl.gz"))

    # Legacy non-strict logs & continues when one source fails
    raw_legacy = tmp_path / "raw_legacy"
    out_legacy = ingest_sources(
        [
            {"type": "hf_stream", "id": "fw", "hf": "org/ds", "revision": "a" * 40},
            {"type": "synthetic", "id": "syn", "docs": 4, "seed": 17},
        ],
        raw_legacy,
        log=lambda *_: None,
        strict_sources=False,
    )
    assert len(out_legacy) == 1
    assert out_legacy[0].endswith("syn.jsonl.gz")

    # Successful strict ingest writes manifest with sha256 & reuses finished raw file
    raw_ok = tmp_path / "raw_ok"
    src_txt = tmp_path / "seed_docs.jsonl"
    src_txt.write_text(
        json.dumps({"text": "കേരളം മലയാളം വാക്യം ഒന്ന് രണ്ട് മൂന്ന്."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    def ok_load(*args, **kwargs):
        return iter([{"text": "കേരളം മലയാളം പരീക്ഷണം നാല് അഞ്ച്."}])

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=ok_load))
    out_ok = ingest_sources(
        [{"type": "hf_stream", "id": "fw_ok", "hf": "org/ds", "revision": "b" * 40, "license": "odc-by"}],
        raw_ok,
        log=lambda *_: None,
        strict_sources=True,
    )
    assert len(out_ok) == 1
    manifest = json.loads((raw_ok / "ingest_manifest.json").read_text(encoding="utf-8"))
    rec = manifest["sources"]["fw_ok"]
    assert rec["revision"] == "b" * 40
    assert rec["license"] == "odc-by"
    assert rec["docs"] == 1
    assert rec["status"] == "ingested"
    assert rec["sha256"] == hashlib.sha256(Path(out_ok[0]).read_bytes()).hexdigest()

    # Subsequent call reuses completed file without failing even if network is broken
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=failing_load))
    out_reused = ingest_sources(
        [{"type": "hf_stream", "id": "fw_ok", "hf": "org/ds", "revision": "b" * 40, "license": "odc-by"}],
        raw_ok,
        log=lambda *_: None,
        strict_sources=True,
    )
    assert out_reused == out_ok
    with gzip.open(out_ok[0], "rt", encoding="utf-8") as f:
        assert len(f.readlines()) == 1


def test_strict_source_resume_refuses_stale_and_modified_raw(tmp_path, monkeypatch):
    from mltok import ingest
    registry.load_plugins()
    source = {"type": "hf_stream", "id": "test", "hf": "example/mock", "revision": "a" * 40}
    raw = tmp_path / "raw"
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *a, **kw: iter([{"text": "synthetic raw record"}])))
    original = ingest.os.link

    def interrupted_link(a, b):
        if Path(b).name == "test.jsonl.gz":
            raise OSError("simulated interruption during publish")
        return original(a, b)

    with monkeypatch.context() as m:
        m.setattr(ingest.os, "link", interrupted_link)
        with pytest.raises(RuntimeError, match="FAILED"):
            ingest_sources([source], raw, strict_sources=True)
    assert (raw / "test.receipt.json").is_file()
    assert not (raw / "test.jsonl.gz").exists()
    result = ingest.verified_raw_sources([source], raw)
    assert len(result) == 1 and Path(result[0]).is_file()
    with pytest.raises(ValueError, match="incompatible"):
        ingest.verified_raw_sources([{**source, "revision": "b" * 40}], raw)
    with pytest.raises(ValueError, match="immutable commit"):
        ingest.verified_raw_sources([{**source, "revision": "main"}], raw)
    Path(result[0]).write_bytes(b"tampered test fixture")
    with pytest.raises(ValueError, match="verification"):
        ingest.verified_raw_sources([source], raw)
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    (orphan / "test.jsonl.gz").write_bytes(b"synthetic unreconciled file")
    with pytest.raises(ValueError, match="no verified completion receipt"):
        ingest_sources([source], orphan, strict_sources=True)
