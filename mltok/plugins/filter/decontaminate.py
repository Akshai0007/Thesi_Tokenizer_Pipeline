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
from mltok.registry import register

_ANCHOR_LEN = 16


def _duplicate_view(text: str) -> str:
    if not unicodedata.is_normalized("NFC", text):
        text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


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
        for raw_line in stream:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if is_jsonl:
                obj = json.loads(line)
                text = obj.get("text", "")
            else:
                text = line
            if text:
                yield text


@register("filter", "decontaminate")
class DecontaminateFilter(DocFilter):
    """Drop documents colliding with held-out/dev texts via exact, substring, word n-gram, or 5-gram Jaccard."""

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

        self._exact_hashes: set[str] = set()
        self._views: list[str] = []
        self._grams: list[frozenset[str]] = []
        self._anchor_index: dict[str, tuple[int, ...]] = {}
        self._word_shingles: set[str] = set()
        self.loaded_files: list[str] = []
        self.heldout_docs_indexed = 0

        self._load_sources()

    def _load_sources(self) -> None:
        anchor_buckets: dict[str, set[int]] = defaultdict(set)
        all_specs = [(Path(p), True) for p in self.paths] + [(Path(p), False) for p in self.optional_paths]
        nw = self.ngram_words
        for path, is_primary in all_specs:
            if not path.is_file():
                if is_primary and self.strict:
                    raise FileNotFoundError(f"Required held-out decontamination file missing: {path}")
                warnings.warn(f"DecontaminateFilter skipping missing path: {path}", RuntimeWarning, stacklevel=2)
                continue
            self.loaded_files.append(str(path))
            for text in _iter_heldout_texts(path):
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
        self._anchor_index = {k: tuple(sorted(v)) for k, v in anchor_buckets.items()}

    def keep(self, text: str) -> bool:
        if not self._exact_hashes:
            return True
        view = _duplicate_view(text)
        if not view:
            return True
        digest = hashlib.sha256(view.encode("utf-8")).hexdigest()
        if digest in self._exact_hashes:
            return False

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
                            return False
                    candidates.update(hits)

        word_shingles = self._word_shingles
        if word_shingles:
            words = view.split()
            nw = self.ngram_words
            if len(words) >= nw:
                for i in range(len(words) - nw + 1):
                    if " ".join(words[i : i + nw]) in word_shingles:
                        return False

        if not candidates:
            return True

        doc_grams = _char_ngrams(view, self.char_ngram_size)
        if not doc_grams:
            return True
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
                return False
        return True
