"""Stage 5 regression tests for deterministic artifact discovery and immutable manifests."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from experiments.mom_bpe import main_tok_verify as mtv
from mltok import ingest, registry, runner
from mltok.cli import _kv

REPO = Path(__file__).resolve().parents[1]


def test_deterministic_tok_key_discovery_identity_and_immutability(tmp_path):
    registry.load_plugins()
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    runs_dir = tmp_path / "runs"
    raw_dir.mkdir()

    raw_shard = raw_dir / "syn.jsonl.gz"
    docs = [
        {
            "text": (
                f"മലയാളം ഭാഷയുടെ കമ്പ്യൂട്ടേഷണൽ പഠനവും ടോക്കണൈസർ നിർമ്മാണവും പ്രമാണം {i}. "
                "കേരളത്തിലെ വിവിധ പ്രദേശങ്ങളിലെ ഭാഷാഭേദങ്ങൾ സംരക്ഷിക്കപ്പെടേണ്ടതാണ്."
            ),
            "src": "syn",
        }
        for i in range(60)
    ]
    with gzip.open(raw_shard, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        json.dumps({"text": "തികച്ചും വ്യത്യസ്തമായ ഹെൽഡ്‌ഔട്ട് വാക്യം മലയാളത്തിൽ."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "synthetic_config.yaml"
    template = (REPO / "configs/dgx_final_mingram.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(template.replace("production: true\n", ""), encoding="utf-8")
    overrides = [
        f"paths.raw={json.dumps(str(raw_dir))}",
        f"paths.clean={json.dumps(str(clean_dir))}",
        f"paths.runs={json.dumps(str(runs_dir))}",
        "name=stage5_test",
        f"filters={json.dumps([{'type': 'length', 'min_chars': 20, 'max_chars': 50000}, {'type': 'ml_ratio', 'min_ratio': 0.5}, {'type': 'decontaminate', 'strict': True, 'paths': [str(heldout)]}])}",
        "split.eval_permille=100",
        "split.max_train_mb=1",
        "components.vocab=800",
        "components.algorithm.hybrid_min_count=2",
        "components.algorithm.alphabet_coverage=0.99",
        "resources.workers=1",
        "resources.threads=1",
        "sync.enabled=false",
    ]
    cfg = runner.load_config(str(cfg_path), _kv(overrides))
    ingest.clean_corpus(
        [str(raw_shard)],
        clean_dir,
        cfg["filters"],
        eval_permille=cfg["split"]["eval_permille"],
        max_train_mb=cfg["split"]["max_train_mb"],
    )
    runner.run(cfg, "intrinsic")

    run_root = runs_dir / "stage5_test"
    best_dir = run_root / "best"
    # Even if best/ is removed, exact tok_key directory discovers unambiguously
    if best_dir.exists():
        import shutil
        shutil.rmtree(best_dir)

    discovered = mtv._discover_artifact_dir(cfg_path, None, overrides)
    expected_vdir = runner.Run(cfg).vdir(runner.Run(cfg).base).resolve()
    assert discovered == expected_vdir

    # Vocab mismatch against config fails identity check
    with pytest.raises(ValueError, match="Artifact vocab_size"):
        mtv.verify_and_package(
            config_path=cfg_path,
            overrides=overrides[:-5] + ["components.vocab=900"] + overrides[-4:],
            artifact_dir=discovered,
            heldout_path=heldout,
        )

    # First verification creates production_eval_receipt.json + production_manifest.json + dual-mode README
    manifest = mtv.verify_and_package(
        config_path=cfg_path,
        overrides=overrides,
        heldout_path=heldout,
    )
    assert (discovered / "production_eval_receipt.json").is_file()
    assert (discovered / "production_manifest.json").is_file()
    assert manifest["identity"]["vocab_size"] == 800
    readme = (discovered / "README.md").read_text(encoding="utf-8")
    assert "Boundary-Guarded Python Runtime" in readme
    assert "Fast Rust HF Export" in readme

    # Re-verifying without overwrite_manifest fails closed
    with pytest.raises(FileExistsError, match="--overwrite-manifest"):
        mtv.verify_and_package(
            config_path=cfg_path,
            overrides=overrides,
            heldout_path=heldout,
        )

    # With overwrite_manifest=True succeeds cleanly
    manifest2 = mtv.verify_and_package(
        config_path=cfg_path,
        overrides=overrides,
        heldout_path=heldout,
        overwrite_manifest=True,
    )
    assert manifest2["files"]

    # Incomplete variant without tokenizer.ok fails deterministic lookup
    tok_ok = discovered / "tokenizer.ok"
    tok_ok.unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer.ok"):
        mtv._discover_artifact_dir(cfg_path, None, overrides)


def test_verified_production_fit_rejects_tampered_completion(tmp_path, monkeypatch):
    import hashlib
    from argparse import Namespace
    import yaml
    from mltok import cli
    from mltok.lib import heldout as heldout_module

    registry.load_plugins()
    hold = tmp_path / "frozen.jsonl"
    text = "Short synthetic held-out text"
    hold.write_bytes((json.dumps({"split": "dev", "text": text}) + "\n").encode())
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "schema": "mltok.heldout_receipt.v1", "normalizer": "ml_conservative",
        "expected_docs": 1, "expected_canonical_bytes": len(text),
        "expected_canonical_sha256": hashlib.sha256((text + "\n").encode()).hexdigest(),
        "file_lf_sha256": hashlib.sha256(hold.read_bytes()).hexdigest(),
    }))
    monkeypatch.setattr(heldout_module, "FLORES_RECEIPT", receipt)
    monkeypatch.setattr(mtv, "FLORES_RECEIPT", receipt)
    raw = tmp_path / "raw"
    cfg = yaml.safe_load((REPO / "configs/dgx_final_mingram.yaml").read_bytes())
    cfg["paths"] = {k: str(tmp_path / k) for k in ("raw", "clean", "runs")}
    cfg["sources"] = [{"type": "synthetic", "id": "syn", "docs": 50, "seed": 17}]
    cfg["filters"] = [{"type": "decontaminate", "strict": True, "receipt_path": str(receipt), "paths": [str(hold)]}]
    cfg["split"].update(max_train_mb=1, eval_permille=150, weights={"syn": 1})
    cfg["split"].pop("min_train_fill")  # This legacy-sized fixture exercises production artifact integrity.
    cfg["components"]["vocab"] = 700
    cfg["resources"].update(workers=1, threads=1, max_word_types=200)
    cfg["search"]["eval_docs"] = 10
    config = tmp_path / "production.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    args = Namespace(config=str(config), set=[])
    cli.cmd_ingest(args)
    cli.cmd_clean(args)
    runner.run(cfg, "intrinsic")
    with pytest.raises(ValueError, match="pinned FLORES"):
        mtv.verify_and_package(config_path=config)
    run = runner.Run(cfg)
    art = run.vdir(run.base)
    manifest = mtv.verify_and_package(config_path=config, heldout_path=hold)
    assert manifest["identity"]["heldout_identity"]["documents"] == 1
    assert not (run.root / "best").exists()
    clean_receipt = Path(cfg["paths"]["clean"]) / "clean_stats.json"
    previous = clean_receipt.read_bytes()
    cli.cmd_clean(args)
    assert clean_receipt.read_bytes() == previous
    with (art / "tokenizer_config.json").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="tokenizer identity"):
        mtv._discover_artifact_dir(config, None)
