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
import tempfile
from collections import Counter
from pathlib import Path

from . import registry
from .lib.artifact_paths import unlinked_path
from .lib.atomic import atomic_writer
from .lib.corpus_audit import decontamination_content, validate_realized_quotas
from .lib.io import data_fingerprint, iter_docs, list_shards
from .snapshots import _lock

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _source_records(sources, raw_dir):
    seen = set()
    for spec in sources:
        source = registry.spec_of(spec)
        sid = source.get("id", source["type"])
        if not isinstance(sid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", sid) or sid in seen:
            raise ValueError("Strict ingestion requires distinct, safe source IDs")
        seen.add(sid)
        if source["type"] == "hf_stream" and not re.fullmatch(r"[0-9a-f]{40}", source.get("revision") or ""):
            raise ValueError(f"[ingest] {sid}: hf_stream source must pin a 'revision' using a full immutable commit")
        count = source.get("max_docs", 0)
        if type(count) is not int or count < 0:
            raise ValueError(f"[ingest] {sid}: max_docs must be a non-negative integer")
        spec_hash = hashlib.sha256(json.dumps(
            {"source": source, "plugin_sha256": hashlib.sha256(Path(
                registry.plugin_class("source", source["type"])._plugin_file
            ).read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
            sort_keys=True, allow_nan=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        yield source, sid, count, spec_hash, unlinked_path(raw_dir / f"{sid}.jsonl.gz")


def _raw_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _strict_raw_sources(sources, raw_dir, *, build, log=print):
    raw_dir = unlinked_path(raw_dir)
    with _lock(raw_dir / ".ingest.lock"):
        return _locked_raw_sources(sources, raw_dir, build=build, log=log)


def _locked_raw_sources(sources, raw_dir, *, build, log):
    records = list(_source_records(sources, raw_dir))
    if not records:
        raise ValueError("Strict ingestion requires at least one source")
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for spec, sid, limit, spec_sha, out in records:
        receipt = unlinked_path(raw_dir / f"{sid}.receipt.json")
        partial = unlinked_path(raw_dir / f".{sid}.{spec_sha}.partial")
        if receipt.is_file():
            entry = json.loads(receipt.read_bytes())
            if (entry["schema"] != "mltok.raw_source.v2" or entry["source_sha256"] != spec_sha
                    or type(entry["docs"]) is not int or not 0 < entry["docs"]
                    or (limit and entry["docs"] > limit)):
                raise ValueError(f"[ingest] {sid}: cached source receipt is incompatible")
            candidate = out if out.is_file() else partial
            if (not candidate.is_file() or candidate.stat().st_size != entry["bytes"]
                    or _raw_digest(candidate) != entry["sha256"]):
                raise ValueError(f"[ingest] {sid}: source file failed completion receipt verification")
            if candidate == partial:
                os.link(partial, out)
                partial.unlink()
        else:
            if out.exists():
                raise ValueError(f"[ingest] {sid}: existing raw file has no verified completion receipt")
            if not build:
                raise FileNotFoundError(f"[ingest] {sid}: missing verified source")
            n = 0
            with atomic_writer(partial) as pending:
                with gzip.GzipFile(filename="", fileobj=pending, mode="wb", mtime=0) as stream:
                    for doc in registry.make("source", {**spec, "id": sid}).iter_docs():
                        val = doc.get("text")
                        if not isinstance(val, str) or not val.strip():
                            continue
                        stream.write((json.dumps({"text": val, "src": sid}, ensure_ascii=False) + "\n").encode("utf-8"))
                        n += 1
                        if limit and n >= limit:
                            break
                if not n:
                    raise RuntimeError(f"[ingest] {sid}: source yielded 0 documents")
            entry = {"schema": "mltok.raw_source.v2", "source_sha256": spec_sha, "revision": spec.get("revision"),
                     "license": spec.get("license"), "docs": n, "status": "ingested", "bytes": partial.stat().st_size,
                     "sha256": _raw_digest(partial)}
            with atomic_writer(receipt, overwrite=False) as stream:
                stream.write(json.dumps(entry, sort_keys=True).encode("utf-8"))
            os.link(partial, out)
            partial.unlink()
            log(f"[ingest] {sid}: verified {n} docs")
        manifest[sid] = entry
    if build:
        with atomic_writer(raw_dir / "ingest_manifest.json") as stream:
            stream.write(json.dumps({"schema": "mltok.ingest_manifest.v2", "sources": manifest},
                                    indent=2, sort_keys=True).encode("utf-8"))
    return [str(item[-1]) for item in records]


def verified_raw_sources(sources, raw_dir):
    return _strict_raw_sources(sources, raw_dir, build=False)


def ingest_sources(sources: list, raw_dir, log=print, *, strict_sources: bool = False) -> list[str]:
    """Run every source plugin once; finished raw files are reused (delete one to refetch)."""
    if strict_sources:
        try:
            return _strict_raw_sources(sources, raw_dir, build=True, log=log)
        except (ValueError, FileNotFoundError):
            raise
        except Exception as exc:
            raise RuntimeError(f"Strict ingestion FAILED ({type(exc).__name__})") from None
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
                 shortfall_policy: str = "reallocate", share_tolerance: float = 0.03,
                 canonical_normalizer=None, preserve_existing=False, raw_identity=None,
                 min_train_fill=None, log=print) -> dict:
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
    if (type(strict_balance) is not bool or type(balance) is not bool
            or type(share_tolerance) not in (float, int) or not 0 <= share_tolerance <= 1
            or type(max_train_mb) not in (int, float) or not 0 <= max_train_mb < float("inf")
            or type(eval_permille) is not int or not 0 <= eval_permille <= 1000
            or type(shard_mb) not in (int, float) or not 0 < shard_mb < float("inf")):
        raise ValueError("Invalid split settings")
    if shortfall_policy not in ("reallocate", "fail", "scale_down"):
        raise ValueError(f"Unsupported shortfall_policy: {shortfall_policy!r}")
    if strict_balance and not balance:
        raise ValueError("strict_balance=True requires balance=True")

    paths = list(in_paths)
    keys = [_source_key(p) for p in paths]
    if strict_balance and (len(set(keys)) != len(keys) or not keys
                           or (weights is not None and set(weights) != set(keys))):
        raise ValueError("Strict source weights must match the exact input source IDs")
    w = {k: float((weights or {}).get(k, 1.0)) for k in keys}
    if any(not 0 < x < float("inf") for x in w.values()):
        raise ValueError("Source weights must be positive and finite")
    if min_train_fill is not None and (not strict_balance or not canonical_normalizer or not max_train_mb):
        raise ValueError("min_train_fill requires strict canonical byte allocation and a positive budget")
    canon = registry.make("normalizer", canonical_normalizer).normalize if canonical_normalizer else None
    out_dir = Path(out_dir)
    if preserve_existing:
        out_dir = unlinked_path(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        with _lock(out_dir.parent / f".{out_dir.name}.lock"):
            if out_dir.exists():
                raise FileExistsError("Clean generation already exists. Use a new clean directory.")
            with tempfile.TemporaryDirectory(prefix=".clean-", dir=out_dir.parent) as staging:
                generation = Path(staging) / "corpus"
                stats = clean_corpus(
                    paths, generation, filters, eval_permille=eval_permille, shard_mb=shard_mb,
                    max_train_mb=max_train_mb, balance=balance, weights=weights, strict_balance=strict_balance,
                    shortfall_policy=shortfall_policy, share_tolerance=share_tolerance,
                    canonical_normalizer=canonical_normalizer, raw_identity=raw_identity,
                    min_train_fill=min_train_fill, log=log,
                )
                os.rename(generation, out_dir)
                return stats
    holdouts = decontamination_content(filters) if raw_identity is not None else None
    flt = [registry.make("filter", f) for f in filters]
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
        canonical = canon(text) if canon else text
        h = hashlib.blake2b(canonical.encode("utf-8"), digest_size=12).digest()
        if h in seen:
            st["duplicate"] += 1
            return 0
        seen.add(h)
        split = "eval" if int.from_bytes(h[:4], "big") % 1000 < eval_permille else "train"
        nb = len(canonical.encode("utf-8"))
        if split == "train":
            if strict_balance and ((cap and train_bytes + nb > cap)
                                   or (effective_cap and train_bytes + nb > effective_cap)
                                   or (src_cap is not None and train_by_src[src] + nb > src_cap)):
                st["train_quota_rejected"] += 1
                return 0
            if effective_cap and train_bytes >= effective_cap:
                return 0
            if src_cap is not None and train_by_src[src] >= src_cap:
                return 0
        w = writer(split)
        line = json.dumps({"text": text, "src": src}, ensure_ascii=False) + "\n"
        w["f"].write(line)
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

    target_shares: dict[str, float] = {}
    if not balance or len(paths) == 1:
        if cap and len(paths) > 1:
            log("[clean] WARNING: balance=False with a training cap - the first source will fill the cap alone")
        if len(paths) == 1 and strict_balance:
            target_shares = {keys[0]: 1.0}
        for p in paths:
            for text, src in iter_docs(p):
                if strict_balance and src != _source_key(p):
                    raise ValueError("Raw document source does not match its verified shard")
                process(text, src)
    else:
        total_w = sum(w.values())
        target_shares = {k: w[k] / total_w for k in keys}
        its = {k: iter_docs(p) for k, p in zip(keys, paths)}
        acc = {k: 0.0 for k in keys}       # accepted train bytes per source
        consumed = {k: 0 for k in keys}    # raw docs consumed per source (keeps eval proportional after the cap)
        active = list(keys)
        scale_down_frozen = False
        while active:
            if not strict_balance and effective_cap and (train_bytes >= effective_cap or (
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
                    k = min(active, key=lambda x: (consumed[x] / w[x], keys.index(x)))
                else:
                    k = min(elig, key=lambda x: (acc[x] / w[x], keys.index(x)))
            else:
                k = min(active, key=lambda x: (acc[x] / w[x], keys.index(x)))
            try:
                text, src = next(its[k])
            except StopIteration:
                active.remove(k)
                exhausted_sources.append(k)
                if effective_cap and train_bytes < effective_cap and not scale_down_frozen:
                    if shortfall_policy == "fail" and (not strict_balance
                            or acc[k] < target_shares[k] * cap * (1 - share_tolerance)):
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
            if strict_balance and src != k:
                raise ValueError("Raw document source does not match its verified shard")
            consumed[k] += 1
            src_cap = None
            if strict_balance and cap and shortfall_policy != "reallocate":
                src_cap = int(target_shares[k] * effective_cap)
            elif scale_down_frozen and effective_cap:
                src_cap = int(round(target_shares[k] * effective_cap))
            acc[k] += process(text, src, src_cap=src_cap)
    for wr in writers.values():
        wr["f"].close()
    if strict_balance and cap and shortfall_policy == "fail" and train_bytes < cap * (1 - share_tolerance):
        raise RuntimeError("[clean] Strict whole-document allocation exhausted the inputs beyond the permitted shortfall")
    if strict_balance and shortfall_policy == "scale_down":
        effective_cap = train_bytes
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
    if min_train_fill is not None:
        validate_realized_quotas(train_by_src, cap, w, min_train_fill)
    decon_drops: dict[str, int] = {}
    for f in flt:
        dc = getattr(f, "drop_counts", None)
        if isinstance(dc, dict):
            for rk, rv in dc.items():
                decon_drops[rk] = decon_drops.get(rk, 0) + int(rv)
    if decon_drops:
        stats["decontaminate_drop_counts"] = decon_drops
    if raw_identity is not None:
        if holdouts != decontamination_content(filters):
            raise ValueError("Decontamination file content changed during cleaning")
        stats["decontamination_content"] = holdouts
        stats["raw_identity"] = raw_identity
        stats["clean_fingerprints"] = {
            split: data_fingerprint(list_shards(out_dir / split)) for split in ("train", "eval")
        }
    stats["quota_basis"] = "canonical_utf8" if canon else "clean_surface_utf8"
    stats["canonical_normalizer"] = canonical_normalizer
    stats["heldout_identities"] = [f.heldout_identity for f in flt if getattr(f, "heldout_identity", None)]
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
