"""CPU-only memory, disk, and runtime profiler for 100 MB / 300 MB / 1,000 MB ML-MinGram scaling checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.mom_bpe.main_tok_verify import verify_and_package
from mltok import ingest, registry, runner
from mltok.cli import _kv
from mltok.lib.artifact_paths import extended_path
from mltok.lib.atomic import atomic_writer
from mltok.lib.io import data_fingerprint, list_shards
from mltok.snapshots import identity


def _peak_rss_bytes() -> int:
    try:
        import resource  # type: ignore[import-not-found]

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss * (1024 if sys.platform != "darwin" else 1))
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except Exception:
            pass
    return 0


def _dir_bytes(path: Path) -> int:
    path = extended_path(path)
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except FileNotFoundError:
            continue
    return total


@contextmanager
def _disk_samples(paths, interval_s=1.0):
    peaks = {name: 0 for name in paths}
    measurement = {"interval_s": interval_s, "samples": 0, "peak_logical_bytes": peaks}
    stop = threading.Event()

    def measure():
        for name, path in paths.items():
            peaks[name] = max(peaks[name], _dir_bytes(path))
        measurement["samples"] += 1

    def worker():
        while not stop.wait(interval_s):
            measure()

    measure()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        yield measurement
    finally:
        stop.set()
        thread.join()
        measure()


def profile_run(
    *,
    config_path: Path,
    overrides: list[str] | None = None,
    heldout_path: Path | None = None,
    raw_paths: list[str] | None = None,
    skip_ingest: bool = True,
    out_json: Path | None = None,
) -> dict:
    """Execute timed clean -> train -> verify CPU profiling and persist structured telemetry."""
    registry.load_plugins()
    cfg = runner.load_config(str(config_path), _kv(overrides or []))
    production = cfg.get("production") is True
    run_root = Path(cfg["paths"]["runs"]) / cfg["name"]
    dest = out_json or (run_root / "profile_receipt.json")
    if dest.exists():
        raise FileExistsError("Profile receipt exists. Choose a new run or receipt path.")
    t_start = time.perf_counter()

    paths = cfg["paths"]
    with _disk_samples({"raw": Path(paths["raw"]), "clean_workspace": Path(paths["clean"]).parent,
                        "runs": Path(paths["runs"])}) as disk_samples:
        ingest_s = 0.0
        if not skip_ingest:
            t0 = time.perf_counter()
            strict_src = bool(cfg.get("ingest", {}).get("strict_sources", cfg.get("strict_sources", False)))
            raw_paths = ingest.ingest_sources(cfg["sources"], cfg["paths"]["raw"], strict_sources=strict_src)
            ingest_s = time.perf_counter() - t0
        elif production:
            verified = ingest.verified_raw_sources(cfg["sources"], cfg["paths"]["raw"])
            if raw_paths is not None and list(map(Path, raw_paths)) != list(map(Path, verified)):
                raise ValueError("Profiling uses the exact verified source inventory")
            raw_paths = verified
        elif raw_paths is None:
            raw_paths = list_shards(cfg["paths"]["raw"])
        if not raw_paths:
            raise FileNotFoundError(f"No raw shards found under {cfg['paths']['raw']}")

        t0 = time.perf_counter()
        split_cfg = dict(cfg.get("split", {}))
        extra = {}
        if production:
            extra = {"canonical_normalizer": cfg["components"]["normalizer"], "preserve_existing": True,
                     "raw_identity": {"sha256": data_fingerprint(raw_paths),
                                      **{k: identity(cfg[k]) for k in ("sources", "split", "filters")}}}
        if production and (Path(cfg["paths"]["clean"]) / "clean_stats.json").is_file():
            runner.verified_clean_generation(cfg)
            clean_stats = json.loads((Path(cfg["paths"]["clean"]) / "clean_stats.json").read_bytes())
            if clean_stats.get("raw_identity") != extra["raw_identity"]:
                raise ValueError("Existing clean profile used different raw sources")
            clean_reused = True
        else:
            clean_reused = False
            clean_stats = ingest.clean_corpus(
                raw_paths, cfg["paths"]["clean"], cfg.get("filters", []), **split_cfg, **extra,
            )
        clean_s = time.perf_counter() - t0

        run = runner.Run(cfg)
        variant = run.vdir(run.base)
        cached_fit = (variant / "tokenizer.ok").is_file()
        resumed_fit = not cached_fit and any((variant / ".checkpoints").glob("*.json"))
        t0 = time.perf_counter()
        runner.run(cfg, "intrinsic")
        train_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        manifest = verify_and_package(
            config_path=config_path,
            overrides=overrides,
            heldout_path=heldout_path,
            overwrite_manifest=not production,
        )
        verify_s = time.perf_counter() - t0

    clean_dir = Path(cfg["paths"]["clean"])
    art_dir = Path(manifest["artifact_dir"])
    tok_ok = json.loads((art_dir / "tokenizer.ok").read_text(encoding="utf-8")) if (art_dir / "tokenizer.ok").is_file() else {}

    report = {
        "schema": "mltok.mingram_profile.v1",
        "config_name": cfg["name"],
        "config_path": str(config_path),
        "split": split_cfg,
        "resources": cfg.get("resources", {}),
        "accepted_canonical_train_bytes": clean_stats.get("train_bytes") if production else None,
        "clean_reused": clean_reused,
        "fit_mode": "cached" if cached_fit else "resumed" if resumed_fit else "cold",
        "timings_s": {
            "ingest_s": round(ingest_s, 3),
            "clean_s": round(clean_s, 3),
            "train_s": round(train_s, 3),
            "fit_this_invocation_s": 0 if cached_fit else tok_ok.get("train_seconds_total"),
            "intrinsic_and_pipeline_overhead_s": round(
                max(0, train_s - (0 if cached_fit else tok_ok.get("train_seconds_total", 0))), 3),
            "verify_s": round(verify_s, 3),
            "total_s": round(time.perf_counter() - t_start, 3),
        },
        "peak_rss_bytes": _peak_rss_bytes(),
        "rss_scope": "current process lifetime high-water mark",
        "disk_sampling": disk_samples,
        "disk_bytes": {
            "clean_dir": _dir_bytes(clean_dir),
            "run_root": _dir_bytes(run_root),
            "artifact_dir": _dir_bytes(art_dir),
        },
        "clean_stats": clean_stats,
        "tokenizer_stats": {
            "vocab_size": manifest["vocab_size"],
            "occupied_vocab": manifest["occupied_vocab"],
            "word_types_used": tok_ok.get("word_types_used"),
            "word_mass_covered": tok_ok.get("word_mass_covered"),
            "pruning_rounds": tok_ok.get("pruning_rounds"),
        },
        "ood_heldout": manifest.get("ood_heldout"),
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    with atomic_writer(dest, overwrite=False) as stream:
        stream.write((json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--skip-ingest", action="store_true", default=True)
    parser.add_argument("--with-ingest", action="store_true")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    out = profile_run(
        config_path=args.config,
        overrides=args.set,
        heldout_path=args.heldout,
        skip_ingest=not args.with_ingest,
        out_json=args.out_json,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
