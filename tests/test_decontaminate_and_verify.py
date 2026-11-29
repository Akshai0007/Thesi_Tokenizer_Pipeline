"""Offline CPU tests for DecontaminateFilter, main_tok_verify, and dgx_final_mingram dry-run."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from experiments.mom_bpe import main_tok_verify as mtv
from mltok import contract_checks, ingest, registry, runner
from mltok.contracts import TrainContext
from mltok.lib.bpe_core import DEFAULT_SPECIALS

REPO = Path(__file__).resolve().parents[1]


def test_decontaminate_filter_exact_substring_ngram_and_strict_mode(tmp_path):
    registry.load_plugins()
    missing = tmp_path / "absent.jsonl"

    # Non-strict skips missing path with warning and keeps text
    with pytest.warns(RuntimeWarning, match="skipping missing"):
        flt_warn = registry.make("filter", {"type": "decontaminate", "paths": [str(missing)], "strict": False})
    assert flt_warn.keep("കേരളം ഇന്ത്യയിലെ സുന്ദരമായ സംസ്ഥാനമാണ്.") is True

    # Strict raises FileNotFoundError when required path is absent
    with pytest.raises(FileNotFoundError, match="missing"):
        registry.make("filter", {"type": "decontaminate", "paths": [str(missing)], "strict": True})

    held_sentence = "വിദ്യാർത്ഥികൾ പുതിയ മലയാളം അക്ഷരമാലയും വ്യാകരണവും സ്കൂളിൽ ശ്രദ്ധയോടെ പഠിക്കുന്നു."
    held_long = (
        "തിരുവനന്തപുരം കേരളത്തിന്റെ തലസ്ഥാനമാണ്. പത്മനാഭസ്വാമി ക്ഷേത്രവും ടെക്നോപാർക്കും "
        "ഇവിടെ സ്ഥിതി ചെയ്യുന്നു. കടൽത്തീരങ്ങൾ വിനോദസഞ്ചാരികളെ ആകർഷിക്കുന്നു."
    )
    held_path = tmp_path / "heldout.jsonl"
    held_path.write_text(
        "\n".join([
            json.dumps({"text": held_sentence}, ensure_ascii=False),
            json.dumps({"text": held_long}, ensure_ascii=False),
        ]) + "\n",
        encoding="utf-8",
    )

    flt = registry.make("filter", {"type": "decontaminate", "paths": [str(held_path)], "strict": True})
    assert flt.heldout_docs_indexed == 2

    # 1. Exact duplicate (with minor whitespace/line differences)
    assert flt.keep("  " + held_sentence.replace(" ", "  ")) is False
    # 2. Held-out embedded inside a larger training document
    assert flt.keep(f"ആമുഖം: കൊച്ചി ഒരു തുറമുഖ നഗരമാണ്. {held_sentence} അവസാനം.") is False
    # 3. Partial >= 35 char substring / >= 6 word overlap from held-out article
    partial_leak = "തിരുവനന്തപുരം കേരളത്തിന്റെ തലസ്ഥാനമാണ്. പത്മനാഭസ്വാമി ക്ഷേത്രവും ടെക്നോപാർക്കും ഇവിടെ"
    assert flt.keep(partial_leak + " മറ്റു വിവരങ്ങൾ ചേർക്കുന്നു.") is False
    # 3b. Arbitrary unaligned offset (1..15) and boundary 35-char substring with disjoint word boundaries
    sub_35 = held_long[7:42]
    assert len(sub_35) == 35
    assert flt.keep("മുന്നൊട്ട്" + sub_35 + "പിന്നൊട്ട്") is False
    # 4. Completely disjoint clean Malayalam text passes
    clean_doc = "വയനാട്ടിലെ തേയിലത്തോട്ടങ്ങളും മഞ്ഞുമൂടിയ മലനിരകളും മനോഹരമായ കാഴ്ചയാണ് നൽകുന്നത്."
    assert flt.keep(clean_doc) is True

    # 5. In-process pickle round-trip on registry-created filter preserves exact behavior
    import pickle
    flt_unpickled = pickle.loads(pickle.dumps(flt))
    assert flt_unpickled.keep(clean_doc) is True
    assert flt_unpickled.keep("മുന്നൊട്ട്" + sub_35 + "പിന്നൊട്ട്") is False

    # Integration with clean_corpus preserves clean_doc and drops leaks
    raw_shard = tmp_path / "raw/wiki.jsonl.gz"
    raw_shard.parent.mkdir(parents=True)
    with gzip.open(raw_shard, "wt", encoding="utf-8") as f:
        for t in (held_sentence, partial_leak + " കൂടുതൽ വാചകങ്ങൾ.", clean_doc + " പ്രകൃതി രമണീയമാണ്."):
            f.write(json.dumps({"text": t, "src": "wiki"}, ensure_ascii=False) + "\n")
    clean_dir = tmp_path / "clean"
    stats = ingest.clean_corpus(
        [str(raw_shard)],
        clean_dir,
        filters=[{"type": "decontaminate", "paths": [str(held_path)], "strict": True}],
        eval_permille=0,
    )
    assert stats["filtered_by_decontaminate"] == 2
    assert stats["train_docs"] == 1


def test_filter_contract_and_lf_line_endings():
    assert contract_checks.check_independence(str(REPO / "mltok/plugins/filter/decontaminate.py"))[0][0] == "PASS"
    for rel in ("configs/dgx_final_mingram.yaml", "scripts/run_dgx_main_mingram.sh"):
        raw = (REPO / rel).read_bytes()
        assert b"\r\n" not in raw, f"{rel} must use Unix LF line endings"


def test_main_tok_verify_and_dgx_final_config_dryrun(tmp_path, monkeypatch):
    registry.load_plugins()

    # Prepare synthetic clean corpus via raw + ingest.clean_corpus wired through configs/dgx_final_mingram.yaml
    heldout = tmp_path / "heldout.jsonl"
    heldout_texts = [
        "തിരുവനന്തപുരം കേരളത്തിലെ ഒരു പ്രധാന നഗരമാണ്. വിദ്യാർത്ഥികൾ പഠിക്കുന്നു.",
        "കിളികൾ കേരളം എൻ്റ ൎക്കു് ക്\u200dഷ അക്ഷരം ▁ മലയാളം 2026.",
    ]
    heldout.write_text("\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in heldout_texts) + "\n", encoding="utf-8")

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    runs_dir = tmp_path / "runs"
    raw_dir.mkdir(parents=True)
    raw_shard = raw_dir / "synthetic.jsonl.gz"

    base_train = [
        "കേരളം ഇന്ത്യയിലെ തെക്കുപടിഞ്ഞാറൻ തീരത്തുള്ള സുന്ദരമായ സംസ്ഥാനമാണ് മലയാള ഭാഷ സംസാരിക്കുന്നു.",
        "വയനാടും ഇടുക്കിയും മൂന്നാറും കേരളത്തിലെ പ്രധാന വിനോദസഞ്ചാര കേന്ദ്രങ്ങളാണ് യാത്രക്കാർ എത്തുന്നു.",
        "മഴക്കാലത്ത് കേരളത്തിലെ നദികളും കായലുകളും നിറഞ്ഞൊഴുകുന്നു പ്രകൃതി ഹരിതാഭമാകുന്നു കർഷകർ സന്തോഷിക്കുന്നു.",
        "പുതിയ ടോക്കണൈസർ പരീക്ഷണം വിജയകരമായി പൂർത്തിയായി കമ്പ്യൂട്ടർ ശാസ്ത്രവും ഗവേഷണവും വളരുന്നു.",
    ]
    docs_all = [f"{t} രേഖ {i} പദങ്ങൾ പഠനം കേരളം മലയാളം." for i in range(45) for t in base_train]
    # Include 1 leaked held-out doc to ensure YAML-configured decontaminate drops it
    docs_all.append(heldout_texts[0])
    with gzip.open(raw_shard, "wt", encoding="utf-8") as f:
        for d in docs_all:
            f.write(json.dumps({"text": d, "src": "synthetic"}, ensure_ascii=False) + "\n")

    cfg_path = tmp_path / "synthetic_config.yaml"
    template = (REPO / "configs/dgx_final_mingram.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(template.replace("production: true\n", ""), encoding="utf-8")
    overrides = [
        f"paths.raw={json.dumps(str(raw_dir))}",
        f"paths.clean={json.dumps(str(clean_dir))}",
        f"paths.runs={json.dumps(str(runs_dir))}",
        "name=dryrun_mingram",
        f"filters={json.dumps([{'type': 'length', 'min_chars': 20, 'max_chars': 50000}, {'type': 'ml_ratio', 'min_ratio': 0.5}, {'type': 'decontaminate', 'strict': True, 'paths': [str(heldout)]}])}",
        "split.eval_permille=80",
        "split.max_train_mb=1",
        "components.vocab=800",
        "components.algorithm.hybrid_min_count=2",
        "components.algorithm.alphabet_coverage=0.99",
        "resources.workers=1",
        "resources.threads=1",
        "sync.enabled=false",
    ]
    from mltok.cli import _kv

    cfg = runner.load_config(str(cfg_path), _kv(overrides))
    clean_stats = ingest.clean_corpus(
        [str(raw_shard)],
        clean_dir,
        cfg["filters"],
        eval_permille=cfg["split"]["eval_permille"],
        max_train_mb=cfg["split"]["max_train_mb"],
    )
    assert clean_stats["filtered_by_decontaminate"] == 1
    assert clean_stats["eval_docs"] >= 1

    runner.run(cfg, "intrinsic")
    manifest = mtv.verify_and_package(
        config_path=cfg_path,
        overrides=overrides,
        heldout_path=heldout,
    )
    art_dir = Path(manifest["artifact_dir"])
    assert (art_dir / "production_manifest.json").is_file()
    assert (art_dir / "README.md").is_file()
    assert manifest["vocab_size"] == 800
    assert manifest["autotokenizer_check"]["vocab_size"] == manifest["occupied_vocab"] <= 800
    assert manifest["autotokenizer_check"]["plain_text_canonical_roundtrip"] is True
    assert manifest["ood_heldout"]["mingram_roundtrip_mismatches"] == 0
    assert manifest["ood_heldout"]["hf_rust_roundtrip_mismatches"] == 0
    assert manifest["ood_heldout"]["bytes_per_token"] > 0
    assert manifest["ood_heldout"]["fertility"] > 0
    assert manifest["ood_heldout"]["renyi_eff_2_5"] > 0
    assert manifest["ood_heldout"]["guarded_vs_hf_doc_parity_rate"] >= 0.0
    for name, ref in manifest["files"].items():
        p = art_dir / name
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == ref["sha256"]

    # Verify --push-hub mock with Xet disabled and private-repo check
    monkeypatch.setenv("HF_TOKEN", "hf_dummy")

    class FakeApi:
        def __init__(self, token=None):
            self.ops = []

        def repo_info(self, repo, repo_type="model", timeout=20, revision=None):
            return SimpleNamespace(private=True, sha=revision or "0" * 40)

        def create_commit(self, repo, repo_type="model", parent_commit=None, operations=None, commit_message=None):
            self.ops = operations
            return SimpleNamespace(oid="1" * 40)

        def list_repo_files(self, *args, **kwargs):
            return []

        def hf_hub_download(self, *, filename, revision, local_dir, **kwargs):
            op = next(o for o in self.ops if o.path_in_repo == filename)
            target = Path(local_dir) / Path(filename).name
            payload = Path(op.path_or_fileobj).read_bytes()
            target.write_bytes(payload)
            return str(target)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    pushed = mtv._publish_verified_package(
            art_dir, json.loads((art_dir / "production_manifest.json").read_bytes()),
            {}, heldout, "Akzhai/mom-bpe-dgx-results-private", "main_tokenizer",
        )
    assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
    assert pushed["hub_upload"]["prefix"] == "main_tokenizer"
    assert pushed["hub_upload"]["files_uploaded"] >= 5
    assert (art_dir / "hub_upload_receipt.json").is_file()
    assert "hub_upload" not in json.loads((art_dir / "production_manifest.json").read_text(encoding="utf-8"))


def test_discover_artifact_dir_best_priority_and_no_mtime_fallback(tmp_path):
    cfg_path = tmp_path / "synthetic_config.yaml"
    template = (REPO / "configs/dgx_final_mingram.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(template.replace("production: true\n", ""), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    run_root = runs_dir / "disc_test"
    older = run_root / "variants" / "z_variant"
    newer = run_root / "variants" / "a_variant"
    best = run_root / "best"
    for d in (older, newer):
        d.mkdir(parents=True)
        (d / "ml-mingram.json").write_text("{}", encoding="utf-8")

    # Set explicit mtimes; without best/ or deterministic clean tok_key dir, mtime guessing MUST fail closed
    os.utime(older / "ml-mingram.json", (1_700_000_000, 1_700_000_000))
    os.utime(newer / "ml-mingram.json", (1_700_001_000, 1_700_001_000))

    overrides = [f"paths.runs={json.dumps(str(runs_dir))}", f"paths.clean={json.dumps(str(tmp_path / 'empty_clean'))}", "name=disc_test"]
    with pytest.raises(FileNotFoundError, match="Deterministic artifact lookup failed"):
        mtv._discover_artifact_dir(cfg_path, None, overrides)

    # Once best/ml-mingram.json exists, it takes priority cleanly
    best.mkdir(parents=True)
    (best / "ml-mingram.json").write_text("{}", encoding="utf-8")
    os.utime(best / "ml-mingram.json", (1_699_000_000, 1_699_000_000))
    found_best = mtv._discover_artifact_dir(cfg_path, None, overrides)
    assert found_best == best.resolve()


def test_missing_heldout_raises_and_cli_kv_parses_store_json(tmp_path, monkeypatch):
    from mltok.cli import _kv

    store_arg = 'store={"type":"hf_hub","repo":"Akzhai/mom-bpe-dgx-results-private","private":true,"prefix":"main_tokenizer"}'
    parsed = _kv([store_arg, "components.vocab=64000", "split.max_train_mb=2000"])
    assert parsed["store"] == {
        "type": "hf_hub",
        "repo": "Akzhai/mom-bpe-dgx-results-private",
        "private": True,
        "prefix": "main_tokenizer",
    }
    assert parsed["components.vocab"] == 64000
    assert parsed["split.max_train_mb"] == 2000

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    monkeypatch.setattr(mtv, "load_mingram_backend", lambda _p: SimpleNamespace(vocab_size=800, encode_batch=lambda xs: [[0]], decode=lambda _ids: "ok", expected=lambda x: "ok"))
    monkeypatch.setattr(mtv, "validate_autotokenizer", lambda _d, _b: {"class": "Stub", "vocab_size": 800, "plain_text_canonical_roundtrip": True})
    missing = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(FileNotFoundError, match="Held-out file not found"):
        mtv.verify_and_package(artifact_dir=art_dir, heldout_path=missing)
