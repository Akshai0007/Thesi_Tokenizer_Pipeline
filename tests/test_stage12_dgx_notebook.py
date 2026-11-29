"""Stage 12 validation tests for notebooks/dgx_mingram_production_readiness.ipynb."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB_PATH = REPO / "notebooks/dgx_mingram_production_readiness.ipynb"


def test_dgx_production_notebook_structure_safety_and_compilation():
    assert NB_PATH.is_file()
    raw = NB_PATH.read_bytes()
    assert b"\r\n" not in raw, "Notebook must use Unix LF line endings"

    nb = json.loads(raw.decode("utf-8"))
    assert nb["nbformat"] == 4
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(not c["outputs"] and c["execution_count"] is None
               for c in nb["cells"] if c["cell_type"] == "code")
    assert len(code_cells) == 19, f"Expected 19 stage code cells, got {len(code_cells)}"

    for idx, src in enumerate(code_cells, 1):
        compile(src, f"dgx_stage_{idx:02d}", "exec")
        assert not re.search(r"^\s*[!%]", src, re.M), f"Stage {idx} must avoid IPython magics"
        assert "print(os.environ" not in src
        assert "print(HF_TOKEN" not in src

    full_text = "\n".join(code_cells)
    assert "require_resources(production_fit=True)" in code_cells[14]
    # Archive-free repo delivery: must never extract repo zip/tarballs
    assert "ZipFile" not in full_text
    assert ".zip" not in full_text

    # Safe default toggles in Stage 1 config cell
    c0 = code_cells[0]
    for flag in (
        "ENABLE_GIT_PULL = False",
        "ENABLE_LOCAL_TESTS = False",
        "ENABLE_HELDOUT_FETCH = False",
        "ENABLE_HF_RESTORE = False",
        "ENABLE_PROFILE_100MB = False",
        "ENABLE_PROFILE_300MB = False",
        "ENABLE_INGEST_1000MB = False",
        "ENABLE_CLEAN_1000MB = False",
        "ENABLE_TRAIN_1000MB = False",
        "ENABLE_VERIFY_PACKAGE = False",
        "ENABLE_HF_PUBLISH = False",
    ):
        assert flag in c0, f"Missing safe False default: {flag}"
    assert 'HF_REPO = ""' in c0
    assert 'CUDA_VISIBLE_DEVICES"] = ""' in c0 or 'CUDA_VISIBLE_DEVICES = ""' in c0
    assert 'HF_HUB_DISABLE_XET"] = "1"' in c0 or 'HF_HUB_DISABLE_XET = "1"' in c0

    # All referenced config paths & scripts must exist in the repo
    for cfg in re.findall(r"configs/[\w./-]+\.yaml", full_text):
        assert (REPO / cfg).is_file(), f"Missing referenced config: {cfg}"
    for receipt in re.findall(r"experiments/[\w./-]+\.json", full_text):
        assert (REPO / receipt).is_file(), f"Missing referenced receipt: {receipt}"


def test_dgx_source_pin_rejects_wrong_head_and_dirty_working_bytes(tmp_path, monkeypatch):
    import subprocess
    import pytest

    repo = tmp_path / "checkout"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    git("init", "-q")
    sample = repo / "source.py"
    sample.write_bytes(b"pass\n")
    git("add", "source.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    approved = git("rev-parse", "HEAD")
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    state_path = home / ".mltok" / "dgx-mingram-production.json"
    state_path.parent.mkdir(parents=True)
    cell = next(c for c in json.loads(NB_PATH.read_bytes())["cells"] if c.get("id") == "stage03-git")
    code = compile("".join(cell["source"]), "dgx_stage_03", "exec")
    state = {"REPO_DIR": str(repo), "PINNED_COMMIT": "f" * 40, "flags": {"ENABLE_GIT_PULL": False}}
    state_path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match="Git HEAD"):
        exec(code, {})
    state_path.write_text(json.dumps({**state, "PINNED_COMMIT": approved}))
    exec(code, {})
    git("update-index", "--assume-unchanged", "source.py")
    sample.write_bytes(b"fail\n")
    with pytest.raises(RuntimeError, match="Tracked content"):
        exec(code, {})
