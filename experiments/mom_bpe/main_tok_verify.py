"""Verify, benchmark OOD held-out metrics, package tokenizer card/manifest, and optionally upload."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
import yaml

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mltok import registry
from mltok.lib.backends import HFBackend
from mltok.lib.mingram_core import load_mingram_backend
from mltok.lib.mom_backend import SurfaceEncoding
from mltok.plugins.metric.basic import renyi_efficiency


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_heldout_texts(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    is_jsonl = path.name.endswith((".jsonl", ".jsonl.gz"))
    texts: list[str] = []
    with opener(path, "rb") as stream:
        for raw_line in stream:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if is_jsonl:
                val = json.loads(line).get("text", "")
            else:
                val = line
            if val:
                texts.append(val)
    return texts


def _discover_artifact_dir(config_path: Path | None, artifact_dir: Path | None, overrides: list[str] | None = None) -> Path:
    if artifact_dir is not None:
        return artifact_dir.resolve()
    if config_path is None:
        raise ValueError("Provide either --artifact-dir or --config")
    from mltok.cli import _kv
    from mltok.runner import load_config

    cfg = load_config(str(config_path), _kv(overrides or []))
    run_dir = Path(cfg["paths"]["runs"]) / cfg["name"]
    best_mg = run_dir / "best" / "ml-mingram.json"
    if best_mg.is_file():
        return best_mg.parent.resolve()
    mg_files = list(run_dir.rglob("ml-mingram.json"))
    if not mg_files:
        raise FileNotFoundError(f"No ml-mingram.json found under {run_dir}")
    mg_files.sort(key=lambda p: (p.stat().st_mtime, str(p)))
    return mg_files[-1].parent.resolve()


class _HFOffsetWrapper:
    """Expose `encode_offsets` / `decode` over `tokenizers.Tokenizer` for `mom_surface` parity."""

    def __init__(self, hf_tok, fallback_ids, special_ids, vocab_size: int):
        self.tok = hf_tok
        self.fallback_ids = fallback_ids
        self.special_ids = special_ids
        self.vocab_size = vocab_size

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def encode_offsets(self, text: str) -> SurfaceEncoding:
        enc = self.tok.encode(text, add_special_tokens=False)
        return SurfaceEncoding(text, list(enc.ids), list(enc.tokens), list(enc.offsets))


def validate_autotokenizer(art_dir: Path, backend) -> dict:
    """Validate transformers.AutoTokenizer loading, special IDs, chat template, and plain lossless decode."""
    from transformers import AutoTokenizer

    auto_tok = AutoTokenizer.from_pretrained(str(art_dir))
    specials = {s: auto_tok.convert_tokens_to_ids(s) for s in backend.special_ids}
    occupied = len(backend._pieces)
    if len(auto_tok) != occupied or occupied > backend.vocab_size:
        raise ValueError(
            f"AutoTokenizer vocab size ({len(auto_tok)}) != occupied backend pieces ({occupied}/{backend.vocab_size})"
        )
    if specials != backend.special_ids:
        raise ValueError(f"AutoTokenizer specials {specials} != backend {backend.special_ids}")

    messages = [
        {"role": "user", "content": "കേരളം ഇന്ത്യയിലെ സുന്ദരമായ ഒരു സംസ്ഥാനമാണ്. എൻ്റ ൎക്കു്."},
        {"role": "assistant", "content": "ശരിയാണ്! Mixed English 2026."},
    ]
    templated = auto_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = auto_tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    chat_ids = list(enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "input_ids") else enc)
    chat_decoded = auto_tok.decode(chat_ids, skip_special_tokens=False)
    if backend.special_ids.get("<|im_start|>") not in chat_ids or backend.special_ids.get("<|im_end|>") not in chat_ids:
        raise ValueError("apply_chat_template did not emit <|im_start|> / <|im_end|> special token IDs")

    plain_probes = [
        "കേരളം India മലയാളം 2026! എൻ്റ ൎക്കു് ക്\u200dഷ ക്\u200cഷ സദ്\u200cവാരം",
        "പുതിയ ടോക്കണൈസർ പരീക്ഷണം വിജയകരമായി പൂർത്തിയായി.",
    ]
    plain_rt = all(
        auto_tok.decode(auto_tok(p, add_special_tokens=False)["input_ids"], skip_special_tokens=False) == backend.expected(p)
        for p in plain_probes
    )
    if not plain_rt:
        raise ValueError("AutoTokenizer failed canonical lossless round-trip on Malayalam plain-text probes")

    return {
        "class": type(auto_tok).__name__,
        "vocab_size": len(auto_tok),
        "specials": specials,
        "chat_template_ids_len": len(chat_ids),
        "chat_template_exact_raw_decode": chat_decoded == templated,
        "plain_text_canonical_roundtrip": plain_rt,
    }


def _evaluate_ood(art_dir: Path, backend, hf_tok, heldout_path: Path) -> dict:
    docs_raw = _load_heldout_texts(heldout_path)
    if not docs_raw:
        raise ValueError(f"Held-out file has zero documents: {heldout_path}")

    registry.load_plugins()
    mom_surface = registry.make("metric", "mom_surface")
    boundary_v2 = registry.make("metric", "boundary_offsets_v2")

    canon_texts = [backend.expected(t) for t in docs_raw]
    total_bytes = sum(len(c.encode("utf-8")) for c in canon_texts)
    total_words = sum(len(c.split()) for c in canon_texts)

    mg_encoded = backend.encode_batch(docs_raw)
    mg_decoded = [backend.decode(ids) for ids in mg_encoded]
    mg_mismatches = sum(1 for dec, ref in zip(mg_decoded, canon_texts) if dec != ref)
    mg_total_ids = sum(len(x) for x in mg_encoded)
    mg_counts = np.bincount(
        np.fromiter((i for x in mg_encoded for i in x), dtype=np.int64, count=mg_total_ids),
        minlength=backend.vocab_size,
    ) if mg_total_ids else np.zeros(backend.vocab_size, dtype=np.int64)

    doc_pairs = [(c, "heldout") for c in canon_texts]
    mg_surf = mom_surface.compute(backend, doc_pairs)

    report = {
        "heldout_file": str(heldout_path),
        "heldout_sha256": _sha256_file(heldout_path),
        "docs": len(canon_texts),
        "canonical_bytes": total_bytes,
        "words": total_words,
        "mingram_ids": mg_total_ids,
        "bytes_per_token": round(total_bytes / max(mg_total_ids, 1), 4),
        "fertility": round(mg_total_ids / max(total_words, 1), 4),
        "renyi_eff_2_5": round(renyi_efficiency(mg_counts, backend.vocab_size, alpha=2.5), 4),
        "vocab_used": round(float((mg_counts > 0).mean()), 4),
        "byte_fallback_ids": int(mg_surf["mom_byte_fallback_ids"]),
        "akshara_breaks": int(mg_surf["mom_akshara_breaks"]),
        "akshara_breaks_per_1k": round(float(mg_surf["mom_akshara_breaks_per_1000_reference_sites"] or 0.0), 4),
        "egc_breaks": int(mg_surf["mom_egc_breaks"]),
        "egc_breaks_per_1k": round(float(mg_surf["mom_egc_breaks_per_1000_reference_sites"] or 0.0), 4),
        "mingram_roundtrip_mismatches": mg_mismatches,
        "mingram_canonical_equal": f"{mg_surf['mom_canonical_equal']}/{mg_surf['mom_docs']}",
    }

    if hf_tok is not None:
        hf_encoded = [e.ids for e in hf_tok.encode_batch(docs_raw, add_special_tokens=False)]
        hf_decoded = [hf_tok.decode(ids, skip_special_tokens=False) for ids in hf_encoded]
        hf_mismatches = sum(1 for dec, ref in zip(hf_decoded, canon_texts) if dec != ref)
        hf_total_ids = sum(len(x) for x in hf_encoded)
        exact_doc_matches = sum(1 for g, h in zip(mg_encoded, hf_encoded) if g == h)

        hf_surf_wrap = _HFOffsetWrapper(hf_tok, backend.fallback_ids, backend.special_ids, backend.vocab_size)
        hf_surf = mom_surface.compute(hf_surf_wrap, doc_pairs)
        norm_inst = registry.make("normalizer", {"type": "ml_conservative", "terminal_chillu": True})
        hf_bv2 = boundary_v2.compute(HFBackend(hf_tok, norm_inst, name="hf"), doc_pairs)

        report.update({
            "hf_rust_ids": hf_total_ids,
            "hf_rust_bytes_per_token": round(total_bytes / max(hf_total_ids, 1), 4),
            "hf_rust_roundtrip_mismatches": hf_mismatches,
            "hf_rust_akshara_breaks": int(hf_surf["mom_akshara_breaks"]),
            "hf_rust_akshara_breaks_per_1k": round(float(hf_surf["mom_akshara_breaks_per_1000_reference_sites"] or 0.0), 4),
            "hf_rust_egc_breaks": int(hf_surf["mom_egc_breaks"]),
            "hf_rust_egc_breaks_per_1k": round(float(hf_surf["mom_egc_breaks_per_1000_reference_sites"] or 0.0), 4),
            "hf_rust_byte_fallback_ids": int(hf_surf["mom_byte_fallback_ids"]),
            "boundary_offsets_v2_akshara_breaks": int(hf_bv2.get("offset_v2_akshara_breaks", 0)),
            "boundary_offsets_v2_egc_breaks": int(hf_bv2.get("offset_v2_egc_breaks", 0)),
            "guarded_vs_hf_exact_doc_matches": exact_doc_matches,
            "guarded_vs_hf_doc_parity_rate": round(exact_doc_matches / len(canon_texts), 4),
            "hf_to_guarded_token_ratio": round(hf_total_ids / max(mg_total_ids, 1), 4),
        })
        if hf_mismatches != 0:
            raise AssertionError(f"HF Rust lossless round-trip failed on {hf_mismatches} held-out docs!")

    if mg_mismatches != 0:
        raise AssertionError(f"MinGram lossless round-trip failed on {mg_mismatches} held-out docs!")
    return report


def _render_tokenizer_card(art_dir: Path, backend, ood: dict | None, auto_info: dict) -> str:
    art = backend.artifact
    lines = [
        f"# ML-MinGram Malayalam Tokenizer (`{art_dir.name}`)",
        "",
        "Boundary-guarded Hard-EM Unigram tokenizer (`ml_mingram`) paired with `lossless_word_prefix`.",
        "",
        "## Configuration",
        f"- **Vocabulary size**: `{backend.vocab_size:,}` (`{len(backend.special_ids)}` specials, `{len(backend.fallback_ids)}` UTF-8 byte fallbacks, `{len(art.get('scores', {})):,}` lexical tokens)",
        f"- **Orthographic guard (`guard_milli` / `akshara_guard_milli`)**: `{art.get('orthographic_guard_milli')}` / `{art.get('akshara_guard_milli')}`",
        f"- **Alphabet coverage**: `{art.get('alphabet_coverage')}`",
        f"- **Uniform prefix transport**: `{art.get('uniform_prefix')}`",
        f"- **AutoTokenizer (`{auto_info['class']}`) verified**: `True` (vocab `{auto_info['vocab_size']:,}`, plain canonical roundtrip `{auto_info['plain_text_canonical_roundtrip']}`)",
        "",
        "## Special Tokens",
        "| Token | ID |",
        "| --- | ---: |",
        *[f"| `{tok}` | {idx} |" for tok, idx in backend.special_ids.items()],
        "",
    ]
    if ood is not None:
        lines.extend([
            "## Held-Out OOD Evaluation",
            f"- **Source**: `{Path(ood['heldout_file']).name}` (`{ood['docs']}` docs, `{ood['canonical_bytes']:,}` canonical bytes)",
            f"- **Bytes / token (Guarded MinGram)**: `{ood['bytes_per_token']}` | **Fertility**: `{ood['fertility']}` | **Rényi (α=2.5)**: `{ood['renyi_eff_2_5']}`",
            f"- **Byte fallback IDs**: `{ood['byte_fallback_ids']}` | **Roundtrip mismatches**: `{ood['mingram_roundtrip_mismatches']}`",
            f"- **Akshara breaks**: `{ood['akshara_breaks']}` (`{ood['akshara_breaks_per_1k']}/1k`) | **EGC breaks**: `{ood['egc_breaks']}` (`{ood['egc_breaks_per_1k']}/1k`)",
            *(
                [
                    f"- **HF Rust parity**: `{ood['guarded_vs_hf_exact_doc_matches']}/{ood['docs']}` exact docs (`{ood['guarded_vs_hf_doc_parity_rate']:.2%}`), "
                    f"HF `B/tok={ood['hf_rust_bytes_per_token']}`, HF Akshara `{ood['hf_rust_akshara_breaks_per_1k']}/1k`, `0` roundtrip mismatches"
                ]
                if "hf_rust_ids" in ood
                else []
            ),
            "",
        ])
    lines.extend([
        "## Usage",
        "```python",
        "from mltok.lib.mingram_core import load_mingram_backend",
        "tok = load_mingram_backend('<artifact_dir>')  # Enforces akshara_guard_milli at decode/encode",
        "```",
        "",
        "```python",
        "from transformers import AutoTokenizer",
        "hf_tok = AutoTokenizer.from_pretrained('<artifact_dir>')  # Fast Rust Unigram export",
        "```",
        "",
    ])
    return "\n".join(lines)


def verify_and_package(
    *,
    artifact_dir: Path | None = None,
    config_path: Path | None = None,
    overrides: list[str] | None = None,
    heldout_path: Path | None = None,
    push_hub: str | None = None,
    hub_prefix: str = "main_tokenizer",
) -> dict:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    from tokenizers import Tokenizer

    art_dir = _discover_artifact_dir(config_path, artifact_dir, overrides)
    backend = load_mingram_backend(art_dir)
    hf_path = art_dir / "tokenizer.json"
    hf_tok = Tokenizer.from_file(str(hf_path)) if hf_path.is_file() else None

    probe = "കേരളം India മലയാളം 2026! എൻ്റ ൎക്കു് ക്\u200dഷ ക്\u200cഷ"
    probe_ids = backend.encode_batch([probe])[0]
    if backend.decode(probe_ids) != backend.expected(probe):
        raise AssertionError("MinGram backend failed basic probe round-trip")

    auto_info = validate_autotokenizer(art_dir, backend)
    if heldout_path is not None:
        if not heldout_path.is_file():
            raise FileNotFoundError(f"Held-out file not found: {heldout_path}")
        ood = _evaluate_ood(art_dir, backend, hf_tok, heldout_path)
    else:
        ood = None

    readme_path = art_dir / "README.md"
    readme_path.write_text(_render_tokenizer_card(art_dir, backend, ood, auto_info), encoding="utf-8")

    manifest_path = art_dir / "production_manifest.json"
    files_meta = {}
    for p in sorted(art_dir.iterdir()):
        if not p.is_file() or p.name in ("production_manifest.json",) or p.name.startswith(".") or p.suffix in (".pt", ".tmp", ".lock"):
            continue
        files_meta[p.name] = {"size": p.stat().st_size, "sha256": _sha256_file(p)}

    manifest = {
        "schema": "ml-mingram-production-v1",
        "artifact_dir": str(art_dir),
        "vocab_size": backend.vocab_size,
        "occupied_vocab": len(backend._pieces),
        "uniform_prefix": backend.artifact.get("uniform_prefix"),
        "akshara_guard_milli": backend.artifact.get("akshara_guard_milli"),
        "autotokenizer_check": auto_info,
        "ood_heldout": ood,
        "files": files_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    if push_hub:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", push_hub):
            raise ValueError(f"Invalid Hub repository ID: {push_hub!r}")
        hub_prefix = hub_prefix.strip("/")
        from huggingface_hub import CommitOperationAdd, HfApi, get_token

        token = get_token()
        if not token:
            raise ValueError("Authenticate with an approved Hugging Face write token before --push-hub")
        api = HfApi(token=token)
        info = api.repo_info(push_hub, repo_type="model", timeout=20)
        if info.private is not True:
            raise ValueError(f"Refusing to push to non-private Hugging Face repository: {push_hub}")
        upload_files = [art_dir / name for name in sorted(files_meta)] + [manifest_path]
        expected_sizes: dict[str, int] = {}
        ops = []
        for p in upload_files:
            remote_path = f"{hub_prefix}/{p.name}" if hub_prefix else p.name
            expected_sizes[remote_path] = p.stat().st_size
            ops.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=str(p)))
        commit = api.create_commit(
            push_hub,
            repo_type="model",
            parent_commit=info.sha,
            operations=ops,
            commit_message=f"Upload verified ML-MinGram production tokenizer ({art_dir.name})",
        )
        remote_infos = api.get_paths_info(
            push_hub,
            paths=sorted(expected_sizes),
            revision=commit.oid,
            repo_type="model",
        )
        verified_remote: dict[str, int] = {}
        for item in remote_infos or []:
            rpath = getattr(item, "path", None)
            rsize = getattr(item, "size", None)
            if rpath is not None and rsize is not None:
                verified_remote[str(rpath)] = int(rsize)
        missing_or_mismatch = [
            f"{rp} (expected={exp}, got={verified_remote.get(rp)!r})"
            for rp, exp in sorted(expected_sizes.items())
            if verified_remote.get(rp) != exp
        ]
        if missing_or_mismatch:
            raise RuntimeError(
                "Hugging Face upload verification failed for paths: " + ", ".join(missing_or_mismatch)
            )
        hub_receipt = {
            "repo": push_hub,
            "prefix": hub_prefix,
            "revision": commit.oid,
            "files_uploaded": len(ops),
            "verified_paths": verified_remote,
        }
        receipt_path = art_dir / "hub_upload_receipt.json"
        receipt_path.write_text(
            json.dumps(hub_receipt, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifest["hub_upload"] = hub_receipt

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("-c", "--config", type=Path)
    parser.add_argument("--set", action="append", default=[], help="Config dotted key=val overrides matching mltok CLI")
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--push-hub")
    parser.add_argument("--hub-prefix", default="main_tokenizer")
    args = parser.parse_args()
    result = verify_and_package(
        artifact_dir=args.artifact_dir,
        config_path=args.config,
        overrides=args.set,
        heldout_path=args.heldout,
        push_hub=args.push_hub,
        hub_prefix=args.hub_prefix,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
