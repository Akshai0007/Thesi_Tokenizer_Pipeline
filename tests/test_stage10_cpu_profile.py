"""Stage 10 tests for 100/300 MB profiling YAML configs and CPU resource telemetry harness."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import yaml

from experiments.mom_bpe.mingram_profile import profile_run

REPO = Path(__file__).resolve().parents[1]


def test_profile_configs_schema_lf_and_isolation():
    cfg_main = yaml.safe_load((REPO / "configs/dgx_final_mingram.yaml").read_text(encoding="utf-8"))
    for cap_mb, rel in ((100, "configs/dgx_profile_mingram_100mb.yaml"), (300, "configs/dgx_profile_mingram_300mb.yaml")):
        raw = (REPO / rel).read_bytes()
        assert b"\r\n" not in raw, f"{rel} must use Unix LF line endings"
        cfg = yaml.safe_load(raw.decode("utf-8"))
        assert cfg["split"]["max_train_mb"] == cap_mb
        assert cfg["split"]["strict_balance"] is True
        assert cfg["split"]["shortfall_policy"] == "scale_down"
        assert cfg["split"]["weights"] == cfg_main["split"]["weights"]
        assert cfg["sync"]["enabled"] is False
        assert cfg["store"] == "none"
        assert cfg["ingest"]["strict_sources"] is True
        assert [s["revision"] for s in cfg["sources"]] == [s["revision"] for s in cfg_main["sources"]]

    left, right = [yaml.safe_load((REPO / f"configs/dgx_profile_mingram_{n}mb.yaml").read_bytes())
                   for n in (100, 300)]
    assert left["sources"] == right["sources"] == cfg_main["sources"]
    assert left["split"]["eval_permille"] == right["split"]["eval_permille"] == cfg_main["split"]["eval_permille"]
    assert left["components"] == right["components"] == cfg_main["components"]
    assert left["paths"]["raw"] == right["paths"]["raw"]


def test_mingram_profile_harness_cpu_end_to_end(tmp_path):
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    runs_dir = tmp_path / "runs"
    raw_dir.mkdir()
    for sid in ("fineweb2", "sangraha", "wikipedia"):
        with gzip.open(raw_dir / f"{sid}.jsonl.gz", "wt", encoding="utf-8") as f:
            for i in range(45):
                text = (
                    f"{sid} പ്രമാണം {i} കേരളം ഇന്ത്യയിലെ സുന്ദരമായ സംസ്ഥാനമാണ്. "
                    "മലയാളം ടോക്കണൈസർ പ്രൊഫൈലിംഗ് പരീക്ഷണം അക്ഷരങ്ങൾ സംരക്ഷിക്കുന്നു."
                )
                f.write(json.dumps({"text": text, "src": sid}, ensure_ascii=False) + "\n")

    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        json.dumps({"text": "തികച്ചും വ്യത്യസ്തമായ ഹെൽഡ്‌ഔട്ട് വാക്യം മലയാളത്തിൽ എഴുതിയത്."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "profile_receipt.json"
    overrides = [
        f"paths.raw={json.dumps(str(raw_dir))}",
        f"paths.clean={json.dumps(str(clean_dir))}",
        f"paths.runs={json.dumps(str(runs_dir))}",
        "name=stage10_profile_smoke",
        f"filters={json.dumps([{'type': 'length', 'min_chars': 20, 'max_chars': 50000}, {'type': 'ml_ratio', 'min_ratio': 0.5}, {'type': 'decontaminate', 'strict': True, 'paths': [str(heldout)]}])}",
        "split.eval_permille=80",
        "split.max_train_mb=1",
        "split.share_tolerance=0.1",
        "components.vocab=700",
        "components.algorithm.hybrid_min_count=2",
        "components.algorithm.alphabet_coverage=0.99",
        "resources.workers=1",
        "resources.threads=1",
        "sync.enabled=false",
    ]
    cfg_path = tmp_path / "synthetic_profile.yaml"
    profile_config = (REPO / "configs/dgx_profile_mingram_100mb.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(profile_config.replace("production: true\n", ""), encoding="utf-8")
    report = profile_run(
        config_path=cfg_path,
        overrides=overrides,
        heldout_path=heldout,
        skip_ingest=True,
        out_json=out_json,
    )
    assert out_json.is_file()
    assert report["schema"] == "mltok.mingram_profile.v1"
    assert report["timings_s"]["clean_s"] >= 0
    assert report["timings_s"]["train_s"] >= 0
    assert report["timings_s"]["verify_s"] >= 0
    assert report["disk_bytes"]["artifact_dir"] > 0
    assert report["disk_sampling"]["samples"] >= 2
    assert report["disk_sampling"]["peak_logical_bytes"]["runs"] >= report["disk_bytes"]["artifact_dir"]
    assert report["tokenizer_stats"]["vocab_size"] == 700
    assert report["ood_heldout"]["mingram_roundtrip_mismatches"] == 0
