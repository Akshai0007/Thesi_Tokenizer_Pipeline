"""Stage 1 regression tests for fail-closed HF authorization and remote verification."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mltok import registry
from mltok.contracts import StoreAccessError
from mltok.plugins.store.hf_hub import HFHubStore

REPO = Path(__file__).resolve().parents[1]


def test_hf_hub_store_read_only_blocks_writes(tmp_path):
    class FakeROApi:
        def __init__(self):
            self.created = False
            self.committed = False

        def repo_info(self, repo, repo_type="model", revision=None):
            return SimpleNamespace(private=True, sha=revision or "a" * 40)

        def create_repo(self, *args, **kwargs):
            self.created = True

        def create_commit(self, *args, **kwargs):
            self.committed = True

        def list_repo_files(self, repo, revision=None, repo_type="model"):
            return []

    fake_api = FakeROApi()
    with pytest.raises(ValueError, match="read_only"):
        HFHubStore(repo="org/private-repo", private=True, read_only="yes")

    store = HFHubStore(repo="org/private-repo", private=True, retries=1, read_only=True)
    store.api_factory = lambda: fake_api

    sample = tmp_path / "sample.txt"
    sample.write_text("hello", encoding="utf-8")

    with pytest.raises(StoreAccessError, match="read-only"):
        store.push(sample, "sample.txt")
    with pytest.raises(StoreAccessError, match="read-only"):
        store.push_at([("sample.txt", sample)], "tok_check", "fp123")
    with pytest.raises(StoreAccessError, match="read-only"):
        store._ensure_repo(fake_api)

    assert fake_api.created is False
    assert fake_api.committed is False
    assert store.list_at(store.revision()) == set()
    assert store.pull("main_tokenizer", tmp_path / "restore") == 0


def test_main_tok_verify_remote_size_verification_and_immutable_manifest(tmp_path, monkeypatch):
    registry.load_plugins()
    from mltok import ingest, runner
    from mltok.cli import _kv
    from mltok.lib.mingram_core import load_mingram_backend
    from experiments.mom_bpe import main_tok_verify as mtv

    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    runs_dir = tmp_path / "runs"
    raw_dir.mkdir()
    docs = [
        {
            "id": f"doc_{i}",
            "text": (
                f"മലയാളം ഭാഷയുടെ കമ്പ്യൂട്ടേഷണൽ പഠനവും ടോക്കണൈസർ നിർമ്മാണവും പ്രമാണം {i}. "
                "കേരളത്തിലെ വിവിധ പ്രദേശങ്ങളിലെ ഭാഷാഭേദങ്ങൾ സംരക്ഷിക്കപ്പെടേണ്ടതാണ്. "
                "അക്ഷരങ്ങളും ചില്ലക്ഷരങ്ങളും കൂട്ടക്ഷരങ്ങളും കൃത്യമായി കൈകാര്യം ചെയ്യണം."
            ),
        }
        for i in range(60)
    ]
    raw_shard = raw_dir / "toy.jsonl.gz"
    with gzip.open(raw_shard, "wt", encoding="utf-8") as f:
        for row in docs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        "\n".join(
            json.dumps(
                {"id": f"ho_{i}", "text": f"തികച്ചും വ്യത്യസ്തമായ ഹെൽഡ്‌ഔട്ട് വാക്യം {i} മലയാളത്തിൽ എഴുതിയത്."},
                ensure_ascii=False,
            )
            for i in range(3)
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "synthetic_config.yaml"
    template = (REPO / "configs/dgx_final_mingram.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(template.replace("production: true\n", ""), encoding="utf-8")
    overrides = [
        f"paths.raw={json.dumps(str(raw_dir))}",
        f"paths.clean={json.dumps(str(clean_dir))}",
        f"paths.runs={json.dumps(str(runs_dir))}",
        "name=stage1_verify_test",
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

    # First local verification without pushing
    initial = mtv.verify_and_package(config_path=cfg_path, overrides=overrides, heldout_path=heldout)
    art_dir = Path(initial["artifact_dir"])
    manifest_bytes_before = (art_dir / "production_manifest.json").read_bytes()

    class BrokenRemoteSizeApi:
        def __init__(self, token=None):
            self.ops = []

        def repo_info(self, repo, repo_type="model", timeout=20, revision=None):
            return SimpleNamespace(private=True, sha=revision or "0" * 40)

        def create_commit(self, repo, repo_type="model", parent_commit=None, operations=None, commit_message=None):
            self.ops = operations
            return SimpleNamespace(oid="f" * 40)

        def list_repo_files(self, *args, **kwargs):
            return []

        def hf_hub_download(self, *, filename, revision, local_dir, **kwargs):
            op = next(o for o in self.ops if o.path_in_repo == filename)
            target = Path(local_dir) / Path(filename).name
            payload = Path(op.path_or_fileobj).read_bytes()
            payload = bytes([payload[0] ^ 1]) + payload[1:]
            target.write_bytes(payload)
            return str(target)

    import huggingface_hub

    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    monkeypatch.setattr(huggingface_hub, "HfApi", BrokenRemoteSizeApi)
    with pytest.raises(RuntimeError, match="verification failed"):
        mtv._publish_verified_package(
            art_dir, json.loads((art_dir / "production_manifest.json").read_bytes()),
            {}, heldout, "Akzhai/mom-bpe-dgx-results-private", "main_tokenizer",
        )
    assert (art_dir / "production_manifest.json").read_bytes() == manifest_bytes_before
    assert not (art_dir / "hub_upload_receipt.json").exists()

    class GoodRemoteApi:
        def __init__(self, token=None):
            self.ops = []

        def repo_info(self, repo, repo_type="model", timeout=20, revision=None):
            return SimpleNamespace(private=True, sha=revision or "0" * 40)

        def create_commit(self, repo, repo_type="model", parent_commit=None, operations=None, commit_message=None):
            self.ops = operations
            return SimpleNamespace(oid="e" * 40)

        def list_repo_files(self, *args, **kwargs):
            return []

        def hf_hub_download(self, *, filename, revision, local_dir, **kwargs):
            op = next(o for o in self.ops if o.path_in_repo == filename)
            target = Path(local_dir) / Path(filename).name
            payload = Path(op.path_or_fileobj).read_bytes()
            target.write_bytes(payload)
            return str(target)

    monkeypatch.setattr(huggingface_hub, "HfApi", GoodRemoteApi)
    manifest_bytes_before = (art_dir / "production_manifest.json").read_bytes()
    out = mtv._publish_verified_package(
            art_dir, json.loads((art_dir / "production_manifest.json").read_bytes()),
            {}, heldout, "Akzhai/mom-bpe-dgx-results-private", "main_tokenizer",
        )
    assert (art_dir / "production_manifest.json").read_bytes() == manifest_bytes_before
    receipt = json.loads((art_dir / "hub_upload_receipt.json").read_text(encoding="utf-8"))
    assert receipt["revision"] == "e" * 40
    assert receipt["verified_paths"] == out["hub_upload"]["verified_paths"]
    assert load_mingram_backend(art_dir).vocab_size > 0


def test_run_dgx_main_mingram_shell_opt_in_and_dry_run(tmp_path):
    bash_exe = shutil.which("bash")
    if not bash_exe:
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            bash_exe = str(git_bash)
    if not bash_exe:
        pytest.skip("bash executable unavailable")
    script = REPO / "scripts/run_dgx_main_mingram.sh"
    assert b"\r\n" not in script.read_bytes()

    syntax = subprocess.run([bash_exe, "-n", str(script)], cwd=REPO, capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    env = os.environ.copy()
    env["PY_BIN"] = sys.executable
    env["DRY_RUN"] = "1"
    env["HELDOUT_JSONL"] = str(tmp_path / "custom_heldout.jsonl")
    env["STAGE_MB"] = "100"
    env.pop("HF_REPO", None)
    env.pop("HF_TOKEN", None)

    res = subprocess.run([bash_exe, str(script)], cwd=REPO, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert 'SET: store={"type":"none"}' in res.stdout
    assert "SET: sync.enabled=false" in res.stdout
    assert "SET: split.max_train_mb=100" in res.stdout
    assert str(tmp_path / "custom_heldout.jsonl").replace("\\", "\\\\") in res.stdout

    # Enabling HF publish without HF_REPO must fail closed
    env_fail = env.copy()
    env_fail["ENABLE_HF_PUBLISH"] = "1"
    res_fail = subprocess.run([bash_exe, str(script)], cwd=REPO, env=env_fail, capture_output=True, text=True)
    assert res_fail.returncode != 0
    assert "HF_REPO must be set" in res_fail.stderr

    blocked = env.copy()
    blocked["EXTRA_SETS"] = "store=hf_hub sync.enabled=true"
    result = subprocess.run([bash_exe, str(script)], cwd=REPO, env=blocked, capture_output=True, text=True)
    assert result.returncode != 0
    assert "cannot override Hub authorization" in result.stderr


def test_resolved_production_hub_access_rejects_conflicts():
    from mltok.runner import load_config

    cfg = REPO / "configs/dgx_final_mingram.yaml"
    store = {"type": "hf_hub", "repo": "example/mock", "private": True, "read_only": False}
    with pytest.raises(ValueError, match="authorization"):
        load_config(str(cfg), {"store": store})
    with pytest.raises(ValueError, match="authorization"):
        load_config(str(cfg), {"store": store, "hub_access": "restore"})
    assert load_config(str(cfg), {"store": {**store, "read_only": True},
                                 "hub_access": "restore"})["store"]["read_only"]
