"""ENGINE data stage (not a plugin). Knows nothing about any particular dataset or filter:

  sources (plugins)  --iter_docs-->  raw/<id>.jsonl.gz
  raw  --filters (plugins), control-char strip, exact dedup, hash split-->  clean/{train,eval}/*.jsonl.gz

Config:
  sources: [{type: <source plugin>, id: <unique>, max_docs: N, ...plugin params}]
  filters: [{type: <filter plugin>, ...params}]      (applied in order; counted per filter)
  split:   {eval_permille: 5, shard_mb: 64, max_train_mb: 0}
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from . import registry
from .lib.atomic import atomic_writer
from .lib.io import iter_docs, list_shards

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def ingest_sources(sources: list, raw_dir, log=print, *, strict_sources: bool = False) -> list[str]:
    """Run every source plugin once; finished raw files are reused (delete one to refetch)."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "ingest_manifest.json"
    existing_manifest: dict = {}
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("sources", {})
        except Exception:
            existing_manifest = {}

    out_paths = []
    manifest_sources: dict[str, dict] = {}
    for spec in sources:
        s = registry.spec_of(spec)
        sid, max_docs = s.get("id", s["type"]), int(s.get("max_docs", 0) or 0)
        if strict_sources and s.get("type") == "hf_stream" and not s.get("revision"):
            raise ValueError(f"[ingest] {sid}: hf_stream source must pin a 'revision' when strict_sources=True")

        out = raw_dir / f"{sid}.jsonl.gz"
        out_paths.append(str(out))
        if out.exists():
            log(f"[ingest] {sid}: exists, skipping")
            prev = existing_manifest.get(sid, {})
            manifest_sources[sid] = {
                "id": sid,
                "type": s.get("type"),
                "revision": s.get("revision"),
                "license": s.get("license"),
                "max_docs": max_docs,
                "path": str(out),
                "bytes": out.stat().st_size,
                "docs": prev.get("docs"),
                "status": "reused",
            }
            continue
        try:
            src = registry.make("source", {**s, "id": sid})
        except Exception as e:  # noqa: BLE001
            if strict_sources:
                raise RuntimeError(f"[ingest] {sid}: cannot build source plugin ({type(e).__name__}: {e})") from e
            log(f"[ingest] {sid}: cannot build source plugin ({type(e).__name__}: {e})")
            out_paths.pop()
            continue
        n, tmp = 0, str(out) + ".partial"
        try:
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                for d in src.iter_docs():
                    t = d.get("text")
                    if not t:
                        continue
                    f.write(json.dumps({"text": t, "src": d.get("src", sid)}, ensure_ascii=False) + "\n")
                    n += 1
                    if max_docs and n >= max_docs:
                        break
                    if n % 100_000 == 0:
                        log(f"[ingest] {sid}: {n} docs")
            if strict_sources and n == 0:
                raise RuntimeError(f"[ingest] {sid}: source yielded 0 documents under strict_sources=True")
            os.replace(tmp, out)
            file_bytes = out.stat().st_size
            sha_h = hashlib.sha256()
            with open(out, "rb") as rf:
                for chunk in iter(lambda: rf.read(65536), b""):
                    sha_h.update(chunk)
            manifest_sources[sid] = {
                "id": sid,
                "type": s.get("type"),
                "hf": s.get("hf"),
                "name": s.get("name"),
                "data_dir": s.get("data_dir"),
                "revision": s.get("revision"),
                "license": s.get("license"),
                "max_docs": max_docs,
                "path": str(out),
                "docs": n,
                "bytes": file_bytes,
                "sha256": sha_h.hexdigest(),
                "status": "ingested",
            }
            log(f"[ingest] {sid}: wrote {n} docs -> {out}")
        except Exception as e:  # noqa: BLE001 - a failing dataset aborts strict runs; non-strict logs & continues
            Path(tmp).unlink(missing_ok=True)
            out_paths.pop()
            if strict_sources:
                raise RuntimeError(f"[ingest] {sid}: FAILED after {n} docs ({type(e).__name__}: {e})") from e
            log(f"[ingest] {sid}: FAILED after {n} docs ({type(e).__name__}: {e}); check the source params")

    if manifest_sources:
        with atomic_writer(manifest_path, overwrite=True) as stream:
            stream.write(
                (json.dumps({"schema": "mltok.ingest_manifest.v1", "sources": manifest_sources}, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
    return out_paths


def _source_key(path) -> str:
    return Path(path).name.split(".")[0]  # raw files are named <source id>.jsonl.gz


def clean_corpus(in_paths, out_dir, filters: list, *, eval_permille=5, shard_mb=64, max_train_mb=0,
                 balance=True, weights=None, strict_balance: bool = False,
                 shortfall_policy: str = "reallocate", share_tolerance: float = 0.03, log=print) -> dict:
    """Filters (plugins) + exact dedup + deterministic hash split + sharding.
    Text is NOT normalized here, so normalization remains an experimental factor.

    Source mixing (matters only when `max_train_mb` caps the training set, using decimal MB = 10^6 bytes):
      balance=True   sources are INTERLEAVED, always taking the next document from the source that is furthest
                     below its target share (accepted train bytes / weight). `weights` maps source id -> weight
                     (default: equal).
      shortfall_policy:
        "reallocate" (default legacy): exhausted sources stop contributing; active sources fill `max_train_mb`.
        "scale_down": scales the effective train byte cap down to maintain exact target source proportions.
        "fail": raises RuntimeError if a source exhausts early or share deviates beyond `share_tolerance`.
      balance=False  files are read one after another, so a cap is filled by the FIRST source alone.
    """
    if shortfall_policy not in ("reallocate", "fail", "scale_down"):
        raise ValueError(f"Unsupported shortfall_policy: {shortfall_policy!r}")
    if strict_balance and not balance:
        raise ValueError("strict_balance=True requires balance=True")

    flt = [registry.make("filter", f) for f in filters]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = out_dir / ".mltok-cleaning"
    with atomic_writer(pending) as stream:
        stream.write(b"cleaning in progress\n")
    for sub in ("train", "eval"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
        for old in (out_dir / sub).glob("*.jsonl.gz"):
            old.unlink()
    seen: set[bytes] = set()
    split_hashes: dict[str, set[bytes]] = {"train": set(), "eval": set()}
    st: Counter = Counter()
    writers: dict[str, dict] = {}
    cap = int(round(max_train_mb * 1_000_000)) if max_train_mb else 0
    effective_cap = cap
    exhausted_sources: list[str] = []

    def writer(split):
        w = writers.get(split)
        if w is None or w["bytes"] >= shard_mb * 1_000_000:
            if w is not None:
                w["f"].close()
            idx = (w["idx"] + 1) if w else 0
            w = {"f": gzip.open(out_dir / split / f"{split}-{idx:04d}.jsonl.gz", "wt", encoding="utf-8"), "bytes": 0, "idx": idx}
            writers[split] = w
        return w

    train_bytes = 0
    train_by_src: Counter = Counter()

    def process(text: str, src: str, src_cap: int | None = None) -> int:
        """Handle one raw document; returns the train bytes it added (0 if filtered/duplicate/eval/capped)."""
        nonlocal train_bytes
        st["seen"] += 1
        text = _CTRL.sub("", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
        rejected = next((f.name for f in flt if not f.keep(text)), None)
        if rejected:
            st["filtered"] += 1
            st[f"filtered_by_{rejected}"] += 1
            return 0
        h = hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()
        if h in seen:
            st["duplicate"] += 1
            return 0
        seen.add(h)
        split = "eval" if int.from_bytes(h[:4], "big") % 1000 < eval_permille else "train"
        if split == "train":
            if effective_cap and train_bytes >= effective_cap:
                return 0
            if src_cap is not None and train_by_src[src] >= src_cap:
                return 0
        w = writer(split)
        line = json.dumps({"text": text, "src": src}, ensure_ascii=False) + "\n"
        w["f"].write(line)
        nb = len(text.encode("utf-8"))
        w["bytes"] += len(line.encode("utf-8"))
        split_hashes[split].add(h)
        st[f"{split}_docs"] += 1
        st[f"{split}_bytes"] += nb
        st[f"{split}_docs_{src}"] += 1
        if split == "train":
            train_by_src[src] += nb
            st[f"train_bytes_{src}"] += nb
            train_bytes += nb
            return nb
        return 0

    paths = list(in_paths)
    target_shares: dict[str, float] = {}
    if not balance or len(paths) == 1:
        if cap and len(paths) > 1:
            log("[clean] WARNING: balance=False with a training cap - the first source will fill the cap alone")
        for p in paths:
            for text, src in iter_docs(p):
                process(text, src)
    else:
        keys = [_source_key(p) for p in paths]
        w = {k: float((weights or {}).get(k, 1.0)) for k in keys}
        if any(x <= 0 for x in w.values()):
            raise ValueError("source weights must be > 0 (remove a source from `sources` to exclude it)")
        total_w = sum(w.values())
        target_shares = {k: w[k] / total_w for k in keys}
        its = {k: iter_docs(p) for k, p in zip(keys, paths)}
        acc = {k: 0.0 for k in keys}       # accepted train bytes per source
        consumed = {k: 0 for k in keys}    # raw docs consumed per source (keeps eval proportional after the cap)
        active = list(keys)
        scale_down_frozen = False
        while active:
            if effective_cap and (train_bytes >= effective_cap or (
                shortfall_policy == "scale_down" and scale_down_frozen and all(
                    acc[x] >= target_shares[x] * effective_cap for x in active
                )
            )):
                effective_cap = min(effective_cap, train_bytes)
                k = min(active, key=lambda x: (consumed[x] / w[x], keys.index(x)))
            elif shortfall_policy == "scale_down" and scale_down_frozen:
                elig = [x for x in active if acc[x] < target_shares[x] * effective_cap]
                if not elig:
                    effective_cap = min(effective_cap, train_bytes)
                    continue
                k = min(elig, key=lambda x: (acc[x] / w[x], keys.index(x)))
            else:
                k = min(active, key=lambda x: (acc[x] / w[x], keys.index(x)))
            try:
                text, src = next(its[k])
            except StopIteration:
                active.remove(k)
                exhausted_sources.append(k)
                if effective_cap and train_bytes < effective_cap:
                    if shortfall_policy == "fail":
                        raise RuntimeError(
                            f"[clean] Source '{k}' exhausted at {acc[k]:.0f} bytes before meeting {effective_cap} byte cap"
                        )
                    if shortfall_policy == "scale_down":
                        scaled_from_k = int(round(acc[k] / target_shares[k]))
                        if scaled_from_k <= 0:
                            raise RuntimeError(
                                f"[clean] Source '{k}' yielded 0 training bytes under shortfall_policy='scale_down'"
                            )
                        effective_cap = min(effective_cap, scaled_from_k)
                        scale_down_frozen = True
                continue
            consumed[k] += 1
            src_cap = int(round(target_shares[k] * effective_cap)) if (scale_down_frozen and effective_cap) else None
            acc[k] += process(text, src, src_cap=src_cap)
    for wr in writers.values():
        wr["f"].close()
    assert split_hashes["train"].isdisjoint(split_hashes["eval"]), "Train/eval hash overlap detected"
    stats = dict(st)
    tot = sum(v for k, v in stats.items() if k.startswith("train_bytes_")) or 1
    stats["train_share"] = {k[len("train_bytes_"):]: round(v / tot, 6) for k, v in stats.items() if k.startswith("train_bytes_")}
    if target_shares:
        stats["target_share"] = {k: round(v, 6) for k, v in target_shares.items()}
        stats["train_share_deviation"] = {
            k: round(stats["train_share"].get(k, 0.0) - target_shares[k], 6) for k in target_shares
        }
        if strict_balance and max_train_mb:
            for k, dev in stats["train_share_deviation"].items():
                if abs(dev) > share_tolerance:
                    raise RuntimeError(
                        f"[clean] Strict balance violated for '{k}': actual={stats['train_share'].get(k, 0.0):.4f}, "
                        f"target={target_shares[k]:.4f}, tol={share_tolerance}"
                    )
    decon_drops: dict[str, int] = {}
    for f in flt:
        dc = getattr(f, "drop_counts", None)
        if isinstance(dc, dict):
            for rk, rv in dc.items():
                decon_drops[rk] = decon_drops.get(rk, 0) + int(rv)
    if decon_drops:
        stats["decontaminate_drop_counts"] = decon_drops
    stats["cap_mb"] = max_train_mb
    stats["cap_bytes_unit"] = "decimal_mb_1e6"
    stats["target_train_bytes"] = cap
    stats["effective_train_cap_bytes"] = effective_cap
    stats["strict_balance"] = strict_balance
    stats["shortfall_policy"] = shortfall_policy
    stats["exhausted_sources"] = exhausted_sources
    stats["train_eval_hash_overlap"] = len(split_hashes["train"] & split_hashes["eval"])
    stats["shards"] = sorted(p.relative_to(out_dir).as_posix()
                             for split in ("train", "eval") for p in (out_dir / split).glob("*.jsonl.gz"))
    with atomic_writer(out_dir / "clean_stats.json") as stream:
        stream.write(json.dumps(stats, indent=2).encode("utf-8"))
    pending.unlink()
    log(f"[clean] {stats}")
    return stats
