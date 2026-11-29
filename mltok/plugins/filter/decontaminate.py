"""Exclude training documents matching or overlapping held-out datasets (exact, substring, and n-gram checks)."""

from __future__ import annotations

import gzip
import hashlib
import json
import unicodedata
import warnings
from collections import defaultdict
from pathlib import Path

from mltok.contracts import DocFilter
from mltok.registry import load_plugins, make, register

_ANCHOR_LEN = 16


def _duplicate_view(text: str) -> str:
    if not unicodedata.is_normalized("NFC", text):
        text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def _canonical_normalizer_fn(name: str):
    if name == "nfc":
        return lambda t: unicodedata.normalize("NFC", t)
    load_plugins()
    norm = make("normalizer", name)
    return norm.normalize


def _char_ngrams(text: str, n: int = 5) -> frozenset[str]:
    if len(text) < n:
        return frozenset()
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def _has_long_anchor_match(view: str, off: int, anchor: str, h_view: str, min_chars: int) -> bool:
    v_len = len(view)
    h_len = len(h_view)
    if v_len < min_chars or h_len < min_chars:
        return False
    anchor_len = len(anchor)
    start = h_view.find(anchor)
    while start != -1:
        left = 0
        max_left = off if off < start else start
        while left < max_left and view[off - left - 1] == h_view[start - left - 1]:
            left += 1
        right = anchor_len
        max_right = v_len - off
        h_rem = h_len - start
        if h_rem < max_right:
            max_right = h_rem
        while right < max_right and view[off + right] == h_view[start + right]:
            right += 1
        if left + right >= min_chars:
            return True
        start = h_view.find(anchor, start + 1)
    return False


def _iter_heldout_texts(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    is_jsonl = path.name.endswith((".jsonl", ".jsonl.gz"))
    with opener(path, "rb") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.decode("utf-8", errors="strict").strip()
            if not line:
                continue
            if is_jsonl:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in held-out file {path} line {line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Held-out JSONL row {line_no} in {path} must be a JSON object")
                if "text" not in obj or not isinstance(obj["text"], str):
                    raise ValueError(f"Held-out JSONL row {line_no} in {path} must contain string field 'text'")
                text = obj["text"]
                if not text.strip():
                    raise ValueError(f"Held-out JSONL row {line_no} in {path} has empty 'text'")
            else:
                text = line
            yield text


@register("filter", "decontaminate")
class DecontaminateFilter(DocFilter):
    """Drop documents colliding with held-out/dev texts via exact, substring, word n-gram, or Jaccard checks.

    Detection rules and complexity:
    1. Exact match: SHA-256 over NFC-normalized whitespace-collapsed text (`O(L)`).
    2. Contiguous substring match (`>= min_substring_chars`): non-overlapping `16`-char aligned
       anchors (`min_substring_chars >= 31` guarantees any aligned/unaligned substring match shares
       at least one 16-char anchor) (`O(L)`).
    3. Word shingle match (`>= ngram_words` consecutive whitespace-delimited words).
    4. Bounded near-duplicate check (`char_ngram_size`-gram Jaccard `>= jaccard_threshold`),
       evaluated over candidate held-out texts sharing at least one 16-char anchor (`O(L)` bounded;
       documents with high Jaccard overlap that share zero 16-char contiguous anchors and zero
       6-word shingles fall outside the anchor candidate set by construction).
    """

    def __init__(
        self,
        paths: list[str] | str | None = None,
        *,
        optional_paths: list[str] | str | None = None,
        strict: bool = False,
        min_substring_chars: int = 35,
        ngram_words: int = 6,
        char_ngram_size: int = 5,
        jaccard_threshold: float = 0.85,
        receipt_path: str | None = None,
        expected_docs: int | None = None,
        expected_canonical_bytes: int | None = None,
        expected_canonical_sha256: str | None = None,
        canonical_normalizer: str | None = None,
    ):
        if isinstance(paths, str):
            paths = [paths]
        if isinstance(optional_paths, str):
            optional_paths = [optional_paths]
        if type(strict) is not bool:
            raise ValueError("strict must be a boolean")
        if min_substring_chars < 2 * _ANCHOR_LEN - 1:
            raise ValueError(f"min_substring_chars must be >= {2 * _ANCHOR_LEN - 1} for aligned anchor coverage")
        if ngram_words < 2:
            raise ValueError("ngram_words must be >= 2")
        if not 0.0 < jaccard_threshold <= 1.0:
            raise ValueError("jaccard_threshold must be within (0, 1]")

        self.paths = [str(p) for p in (paths or [])]
        self.optional_paths = [str(p) for p in (optional_paths or [])]
        self.strict = strict
        self.min_substring_chars = int(min_substring_chars)
        self.ngram_words = int(ngram_words)
        self.char_ngram_size = int(char_ngram_size)
        self.jaccard_threshold = float(jaccard_threshold)
        self.receipt_path = str(receipt_path) if receipt_path else None

        receipt: dict = {}
        if self.receipt_path:
            rpath = Path(self.receipt_path)
            if not rpath.is_file():
                raise FileNotFoundError(f"Held-out decontamination receipt missing: {rpath}")
            receipt = json.loads(rpath.read_text(encoding="utf-8"))

        self.expected_docs = int(expected_docs) if expected_docs is not None else (
            int(receipt["expected_docs"]) if receipt.get("expected_docs") is not None else None
        )
        self.expected_canonical_bytes = (
            int(expected_canonical_bytes)
            if expected_canonical_bytes is not None
            else (
                int(receipt["expected_canonical_bytes"])
                if receipt.get("expected_canonical_bytes") is not None
                else None
            )
        )
        self.expected_canonical_sha256 = (
            str(expected_canonical_sha256)
            if expected_canonical_sha256 is not None
            else (
                str(receipt["expected_canonical_sha256"])
                if receipt.get("expected_canonical_sha256") is not None
                else None
            )
        )
        self.canonical_normalizer = str(
            canonical_normalizer or receipt.get("normalizer") or "ml_conservative"
        )

        self._exact_hashes: set[str] = set()
        self._views: list[str] = []
        self._grams: list[frozenset[str]] = []
        self._anchor_index: dict[str, tuple[int, ...]] = {}
        self._word_shingles: set[str] = set()
        self.loaded_files: list[str] = []
        self.heldout_docs_indexed = 0
        self.primary_docs_count = 0
        self.primary_canonical_bytes = 0
        self.primary_canonical_sha256: str | None = None
        self.drop_counts: dict[str, int] = {
            "exact": 0,
            "substring": 0,
            "word_ngram": 0,
            "char_jaccard": 0,
        }
        self.last_drop_reason: str | None = None

        self._load_sources()

    def _load_sources(self) -> None:
        anchor_buckets: dict[str, set[int]] = defaultdict(set)
        all_specs = [(Path(p), True) for p in self.paths] + [(Path(p), False) for p in self.optional_paths]
        nw = self.ngram_words
        need_canon = any(
            x is not None
            for x in (self.expected_docs, self.expected_canonical_bytes, self.expected_canonical_sha256)
        )
        canon_fn = _canonical_normalizer_fn(self.canonical_normalizer) if need_canon else None
        primary_hasher = hashlib.sha256() if need_canon else None
        primary_docs = 0
        primary_bytes = 0

        for path, is_primary in all_specs:
            if not path.is_file():
                if is_primary and self.strict:
                    raise FileNotFoundError(f"Required held-out decontamination file missing: {path}")
                warnings.warn(f"DecontaminateFilter skipping missing path: {path}", RuntimeWarning, stacklevel=2)
                continue
            self.loaded_files.append(str(path))
            file_docs = 0
            for text in _iter_heldout_texts(path):
                if is_primary and need_canon:
                    primary_docs += 1
                    canon = canon_fn(text)
                    encoded_line = (canon + "\n").encode("utf-8")
                    primary_bytes += len(canon.encode("utf-8"))
                    primary_hasher.update(encoded_line)
                file_docs += 1
                view = _duplicate_view(text)
                if len(view) < 8:
                    continue
                self._exact_hashes.add(hashlib.sha256(view.encode("utf-8")).hexdigest())
                idx = len(self._views)
                self._views.append(view)
                self._grams.append(_char_ngrams(view, self.char_ngram_size))
                if len(view) >= self.min_substring_chars:
                    for off in range(len(view) - _ANCHOR_LEN + 1):
                        anchor_buckets[view[off : off + _ANCHOR_LEN]].add(idx)
                words = view.split()
                if len(words) >= nw:
                    for i in range(len(words) - nw + 1):
                        self._word_shingles.add(" ".join(words[i : i + nw]))
                self.heldout_docs_indexed += 1
            if is_primary and self.strict and file_docs == 0:
                raise ValueError(f"Strict held-out decontamination file contains 0 documents: {path}")

        self._anchor_index = {k: tuple(sorted(v)) for k, v in anchor_buckets.items()}
        self.primary_docs_count = primary_docs
        if need_canon:
            self.primary_canonical_bytes = primary_bytes
            self.primary_canonical_sha256 = primary_hasher.hexdigest()
            if self.expected_docs is not None and primary_docs != self.expected_docs:
                raise ValueError(
                    f"Held-out document count mismatch: expected {self.expected_docs}, got {primary_docs}"
                )
            if self.expected_canonical_bytes is not None and primary_bytes != self.expected_canonical_bytes:
                raise ValueError(
                    f"Held-out canonical byte count mismatch: expected {self.expected_canonical_bytes}, got {primary_bytes}"
                )
            if self.expected_canonical_sha256 is not None and self.primary_canonical_sha256 != self.expected_canonical_sha256:
                raise ValueError(
                    f"Held-out canonical SHA-256 mismatch: expected {self.expected_canonical_sha256}, got {self.primary_canonical_sha256}"
                )

    def match_reason(self, text: str) -> str | None:
        if not self._exact_hashes:
            return None
        view = _duplicate_view(text)
        if not view:
            return None
        digest = hashlib.sha256(view.encode("utf-8")).hexdigest()
        if digest in self._exact_hashes:
            return "exact"

        candidates: set[int] = set()
        anchor_index = self._anchor_index
        if len(view) >= _ANCHOR_LEN and anchor_index:
            views = self._views
            min_sub = self.min_substring_chars
            for off in range(0, len(view) - _ANCHOR_LEN + 1, _ANCHOR_LEN):
                anchor = view[off : off + _ANCHOR_LEN]
                hits = anchor_index.get(anchor)
                if hits:
                    for idx in hits:
                        if _has_long_anchor_match(view, off, anchor, views[idx], min_sub):
                            return "substring"
                    candidates.update(hits)

        word_shingles = self._word_shingles
        if word_shingles:
            words = view.split()
            nw = self.ngram_words
            if len(words) >= nw:
                for i in range(len(words) - nw + 1):
                    if " ".join(words[i : i + nw]) in word_shingles:
                        return "word_ngram"

        if not candidates:
            return None

        doc_grams = _char_ngrams(view, self.char_ngram_size)
        if not doc_grams:
            return None
        d_len = len(doc_grams)
        thr = self.jaccard_threshold
        grams = self._grams
        for idx in candidates:
            h_grams = grams[idx]
            if not h_grams:
                continue
            h_len = len(h_grams)
            if h_len < d_len:
                if h_len < thr * d_len:
                    continue
            elif d_len < thr * h_len:
                continue
            shared = len(doc_grams & h_grams)
            union = d_len + h_len - shared
            if union > 0 and (shared / union) >= thr:
                return "char_jaccard"
        return None

    def keep(self, text: str) -> bool:
        reason = self.match_reason(text)
        self.last_drop_reason = reason
        if reason is not None:
            self.drop_counts[reason] += 1
            return False
        return True
