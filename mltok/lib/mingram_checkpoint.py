"""Crash-safe generationed checkpointing and resumable Unigram Hard-EM for ML-MinGram."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .artifact_paths import extended_path, unlinked_path
from .atomic import atomic_writer
from .mingram_core import (
    _em_step,
    _initial_log_probs,
    build_trie,
    guarded_akshara_positions,
    is_malayalam_dangling,
    viterbi_segment,
)

CHECKPOINT_SCHEMA = "mltok.mingram_ckpt.v2"
_GENERATION = re.compile(r"([0-9]{12})\.json")
_STAGE = re.compile(r"[a-z0-9_]{1,40}")


class CheckpointCompatibilityError(ValueError):
    """An existing checkpoint cannot safely restore this experiment."""


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _unique_object(fields):
    result = {}
    for key, value in fields:
        if key in result:
            raise ValueError("Duplicate checkpoint field")
        result[key] = value
    return result


class CheckpointManager:
    """Immutable generations with a disposable advisory index.

    Checkpoint retirement is deliberately external to training, after backup verification.
    A writer must observe the previous generation before it may create the next one.
    """

    def __init__(self, directory: Path | str, *, compat_key: str,
                 keep_generations: int = 2, validate=None) -> None:
        if type(keep_generations) is not int or keep_generations < 1:
            raise ValueError("keep_generations must be a positive integer")
        if ".." in Path(directory).parts:
            raise ValueError("Checkpoint directory must not contain traversal")
        self.dir = unlinked_path(extended_path(directory))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.compat_key = str(compat_key)
        self.keep_generations = keep_generations
        self.validate = validate
        self._index_path = self.dir / "index.json"
        self._generation = max(self._generations(), default=0)
        self._checked_existing = False

    def _generations(self):
        unlinked_path(self.dir)
        result = {}
        for path in self.dir.iterdir():
            match = _GENERATION.fullmatch(path.name)
            if match:
                unlinked_path(path)
                if not path.is_file():
                    raise CheckpointCompatibilityError("A generation is not a regular file")
                result[int(match[1])] = path
        return result

    def _check_index(self):
        # The index is never used to open or remove a generation. A crashed or
        # malformed index must not hide an already committed generation.
        unlinked_path(self._index_path)
        if not self._index_path.is_file():
            return
        try:
            index = json.loads(self._index_path.read_bytes(), object_pairs_hook=_unique_object)
            entries = index["generations"]
            if index["schema"] != CHECKPOINT_SCHEMA or not isinstance(entries, list):
                return
            for item in entries:
                gen = item["generation"]
                if (type(gen) is not int or gen < 1
                        or item["file"] != f"{gen:012d}.json"):
                    return
        except (ValueError, TypeError, KeyError, UnicodeError):
            return

    def save(self, stage: str, payload: dict[str, Any]) -> Path:
        if not isinstance(stage, str) or not _STAGE.fullmatch(stage) or type(payload) is not dict:
            raise ValueError("Invalid checkpoint stage or payload")
        if not self._checked_existing:
            self.load_latest()
        generations = self._generations()
        if max(generations, default=0) != self._generation:
            raise CheckpointCompatibilityError("Another writer advanced the checkpoint directory")
        self._check_index()
        if self.validate is not None:
            self.validate(stage, payload)
        gen = self._generation + 1
        ckpt_path = unlinked_path(self.dir / f"{gen:012d}.json")
        record = {"schema": CHECKPOINT_SCHEMA, "compat_key": self.compat_key,
                  "generation": gen, "stage": stage, "payload": payload}
        envelope = {"record": record, "sha256": hashlib.sha256(_json_bytes(record)).hexdigest()}
        with atomic_writer(ckpt_path, overwrite=False) as stream:
            stream.write(_json_bytes(envelope))
        self._generation = gen
        generations[gen] = ckpt_path
        retained = sorted(generations)[-self.keep_generations:]
        index = {"schema": CHECKPOINT_SCHEMA, "generations": [
            {"generation": number, "file": generations[number].name} for number in retained
        ]}
        with atomic_writer(self._index_path) as stream:
            stream.write(_json_bytes(index))
        return ckpt_path

    def load_latest(self) -> tuple[str, dict[str, Any]] | None:
        self._check_index()
        candidates = self._generations()
        for gen, path in sorted(candidates.items(), reverse=True):
            try:
                envelope = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
                if type(envelope) is not dict or set(envelope) != {"record", "sha256"}:
                    continue
                record = envelope["record"]
                if (type(record) is not dict or set(record) != {
                    "schema", "compat_key", "generation", "stage", "payload"
                } or record["schema"] != CHECKPOINT_SCHEMA or type(record["generation"]) is not int
                    or record["generation"] != gen or not isinstance(record["stage"], str)
                    or not _STAGE.fullmatch(record["stage"]) or type(record["payload"]) is not dict
                    or hashlib.sha256(_json_bytes(record)).hexdigest() != envelope["sha256"]):
                    continue
                if record["compat_key"] != self.compat_key:
                    raise CheckpointCompatibilityError("Checkpoint compatibility key mismatch")
                if self.validate is not None:
                    self.validate(record["stage"], record["payload"])
            except CheckpointCompatibilityError:
                raise
            except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
                continue
            self._checked_existing = True
            return record["stage"], record["payload"]
        if candidates:
            raise CheckpointCompatibilityError("No valid checkpoint generation remains")
        if any(self.dir.glob("ckpt_*.bin")):
            raise CheckpointCompatibilityError("Legacy pickle checkpoints are preserved and require trusted offline migration")
        self._checked_existing = True
        return None


def validate_mingram_state(stage, payload, *, seed_budget, forced=()):
    """Validate stage completeness and the dimensions consumed by the MinGram trainer."""
    stages = ("corpus_counts", "alphabet", "seed_bpe", "unigram_em_init",
              "unigram_prune_round", "unigram_final")
    if stage not in stages:
        raise ValueError("Unknown MinGram checkpoint stage")
    rank = stages.index(stage)

    def nonnegative(value):
        return type(value) is int and value >= 0

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    def unique_tokens(value):
        return (type(value) is list and len(value) <= seed_budget
                and all(type(token) is str and token for token in value)
                and len(set(value)) == len(value))

    counts, exposure = payload["counts"], payload["exposure"]
    if (type(counts) is not dict or not counts or any(
            not token or type(n) is not int or n < 1 for token, n in counts.items())
            or type(exposure) is not dict or set(exposure) != {"documents", "raw_bytes", "canonical_bytes"}
            or not all(nonnegative(n) for n in exposure.values()) or exposure["documents"] < 1):
        raise ValueError("Invalid MinGram corpus counts or exposure")
    if rank >= 1 and (not unique_tokens(payload["alphabet"]) or not unique_tokens(payload["atoms"])
                      or not finite(payload["unit_coverage"]) or not 0 <= payload["unit_coverage"] <= 1):
        raise ValueError("Invalid MinGram alphabet state")
    if rank >= 2 and (not unique_tokens(payload["seed_vocabulary"])
                      or type(payload["seed_info"]) is not dict
                      or not nonnegative(payload["fallback_bytes"])
                      or not nonnegative(payload["weighted_sites"])):
        raise ValueError("Invalid MinGram seed state")
    if rank >= 3:
        allowed = set(payload["seed_vocabulary"]) | set(payload["alphabet"]) | set(forced)
        em = payload["unigram_state"]
        if type(em) is not dict or not unique_tokens(em["active"]) or not em["active"]:
            raise ValueError("Invalid MinGram EM vocabulary")
        active = set(em["active"])
        if (not active.issubset(allowed)
                or type(em["log_probs"]) is not dict or set(em["log_probs"]) != active
                or not all(finite(x) for x in em["log_probs"].values())
                or type(em["counts"]) is not dict or not set(em["counts"]).issubset(allowed)
                or not all(nonnegative(x) for x in em["counts"].values())
                or not all(finite(em[k]) for k in ("fallback_cost", "total_nll"))
                or not all(nonnegative(em[k]) for k in (
                    "dangling_filtered", "pruning_rounds", "zero_pruned", "loss_pruned"))
                or em["final_done"] is not (stage == "unigram_final")):
            raise ValueError("Invalid MinGram EM state")


def train_mingram_unigram_resumable(
    word_counts: dict[str, int],
    seed_tokens: list[str],
    *,
    target_vocab: int,
    protected: set[str],
    shrink_factor: float = 0.75,
    em_iters: int = 2,
    final_em_iters: int = 2,
    filter_malayalam_dangling: bool = True,
    akshara_guard_milli: int = 1000,
    checkpoint_mgr: CheckpointManager | None = None,
    initial_state: tuple[str, dict[str, Any]] | None = None,
    on_checkpoint: Callable[[str, int], None] | None = None,
) -> tuple[dict[str, float], dict]:
    """Exact bit-equivalent resumable counterpart to `mingram_core.train_mingram_unigram`."""
    if target_vocab < 1:
        raise ValueError("target_vocab must be positive")
    if not 0 < shrink_factor <= 1:
        raise ValueError("shrink_factor must be within (0, 1]")
    if type(akshara_guard_milli) is not int or akshara_guard_milli < 0:
        raise ValueError("akshara_guard_milli must be a non-negative integer")

    protected_set = set(protected)
    if len(protected_set) > target_vocab:
        raise ValueError(f"Protected unit count ({len(protected_set)}) exceeds target vocabulary ({target_vocab})")

    word_items = sorted(word_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    guarded_map = (
        {piece: pos for piece, _ in word_items if (pos := guarded_akshara_positions(piece))}
        if akshara_guard_milli > 0
        else {}
    )

    resumed_stage = initial_state[0] if initial_state else None
    resumed_payload = initial_state[1] if initial_state else {}

    if resumed_stage in ("unigram_em_init", "unigram_prune_round", "unigram_final"):
        em_state = resumed_payload["unigram_state"]
        dangling_filtered = int(em_state["dangling_filtered"])
        active = set(em_state["active"])
        log_probs = dict(em_state["log_probs"])
        fallback_cost = float(em_state["fallback_cost"])
        counts = Counter(em_state["counts"])
        total_nll = float(em_state["total_nll"])
        pruning_rounds = int(em_state["pruning_rounds"])
        zero_pruned = int(em_state["zero_pruned"])
        loss_pruned = int(em_state["loss_pruned"])
        final_done = bool(em_state.get("final_done", False))
        tok_guarded = (
            {tok: pos for tok in active if (pos := guarded_akshara_positions(tok))}
            if akshara_guard_milli > 0
            else {}
        )
    else:
        dangling_filtered = 0
        active_list = []
        seen = set()
        for tok in [*protected, *seed_tokens]:
            if not tok or tok in seen:
                continue
            if filter_malayalam_dangling and tok not in protected_set and is_malayalam_dangling(tok):
                dangling_filtered += 1
                continue
            seen.add(tok)
            active_list.append(tok)

        active = set(active_list)
        tok_guarded = (
            {tok: pos for tok in active if (pos := guarded_akshara_positions(tok))}
            if akshara_guard_milli > 0
            else {}
        )
        log_probs = _initial_log_probs(word_items, active)
        fallback_cost = max(20.0, -min(log_probs.values(), default=-10.0) + 5.0)

        counts = Counter()
        total_nll = 0.0
        for _ in range(max(1, em_iters)):
            counts, log_probs, total_nll = _em_step(
                word_items,
                active,
                log_probs,
                fallback_cost,
                akshara_guard_milli=akshara_guard_milli,
                guarded_map=guarded_map,
            )
        pruning_rounds = 0
        zero_pruned = 0
        loss_pruned = 0
        final_done = False

        if checkpoint_mgr is not None:
            checkpoint_mgr.save(
                "unigram_em_init",
                {
                    **resumed_payload,
                    "unigram_state": {
                        "dangling_filtered": dangling_filtered,
                        "active": sorted(active),
                        "log_probs": log_probs,
                        "fallback_cost": fallback_cost,
                        "counts": dict(counts),
                        "total_nll": total_nll,
                        "pruning_rounds": pruning_rounds,
                        "zero_pruned": zero_pruned,
                        "loss_pruned": loss_pruned,
                        "final_done": False,
                    },
                },
            )
        if on_checkpoint is not None:
            on_checkpoint("unigram_em_init", pruning_rounds)

    while not final_done and len(active) > target_vocab:
        pruning_rounds += 1
        excess = len(active) - target_vocab
        prunable = [tok for tok in active if tok not in protected_set]
        if not prunable:
            break

        zero_tokens = sorted(
            (tok for tok in prunable if counts.get(tok, 0) == 0),
            key=lambda tok: (log_probs[tok], -len(tok), tok),
        )
        if zero_tokens:
            drop_zero = zero_tokens[:excess]
            active.difference_update(drop_zero)
            zero_pruned += len(drop_zero)
            for tok in drop_zero:
                log_probs.pop(tok, None)
            if len(active) == target_vocab:
                break
            excess = len(active) - target_vocab

        prunable = [tok for tok in active if tok not in protected_set]
        if not prunable:
            break

        trie = build_trie(log_probs)
        scored = []
        for tok in prunable:
            cnt = counts.get(tok, 0)
            _, alt_cost = viterbi_segment(
                tok,
                log_probs,
                trie=trie,
                forbidden=tok,
                fallback_cost=fallback_cost,
                akshara_guard_milli=akshara_guard_milli,
                guarded=tok_guarded.get(tok, frozenset()),
            )
            marginal_loss = cnt * (alt_cost - (-log_probs[tok]))
            scored.append((marginal_loss, cnt, -len(tok), tok))
        scored.sort()

        target_drop = min(excess, max(1, int(math.ceil(excess * shrink_factor))))
        to_drop = [row[-1] for row in scored[:target_drop]]
        active.difference_update(to_drop)
        loss_pruned += len(to_drop)
        for tok in to_drop:
            log_probs.pop(tok, None)

        for _ in range(max(1, em_iters)):
            counts, log_probs, total_nll = _em_step(
                word_items,
                active,
                log_probs,
                fallback_cost,
                akshara_guard_milli=akshara_guard_milli,
                guarded_map=guarded_map,
            )

        if checkpoint_mgr is not None:
            checkpoint_mgr.save(
                "unigram_prune_round",
                {
                    **resumed_payload,
                    "unigram_state": {
                        "dangling_filtered": dangling_filtered,
                        "active": sorted(active),
                        "log_probs": log_probs,
                        "fallback_cost": fallback_cost,
                        "counts": dict(counts),
                        "total_nll": total_nll,
                        "pruning_rounds": pruning_rounds,
                        "zero_pruned": zero_pruned,
                        "loss_pruned": loss_pruned,
                        "final_done": False,
                    },
                },
            )
        if on_checkpoint is not None:
            on_checkpoint("unigram_prune_round", pruning_rounds)

    if not final_done:
        for _ in range(max(0, final_em_iters)):
            counts, log_probs, total_nll = _em_step(
                word_items,
                active,
                log_probs,
                fallback_cost,
                akshara_guard_milli=akshara_guard_milli,
                guarded_map=guarded_map,
            )
        if checkpoint_mgr is not None:
            checkpoint_mgr.save(
                "unigram_final",
                {
                    **resumed_payload,
                    "unigram_state": {
                        "dangling_filtered": dangling_filtered,
                        "active": sorted(active),
                        "log_probs": log_probs,
                        "fallback_cost": fallback_cost,
                        "counts": dict(counts),
                        "total_nll": total_nll,
                        "pruning_rounds": pruning_rounds,
                        "zero_pruned": zero_pruned,
                        "loss_pruned": loss_pruned,
                        "final_done": True,
                    },
                },
            )
        if on_checkpoint is not None:
            on_checkpoint("unigram_final", pruning_rounds)

    ordered = sorted(active, key=lambda tok: (-log_probs[tok], -len(tok), tok))
    final_scores = {tok: float(log_probs[tok]) for tok in ordered}
    stats = {
        "seed_tokens_input": len(seed_tokens),
        "dangling_malayalam_filtered": dangling_filtered,
        "protected_tokens": len(protected_set),
        "final_lexical_tokens": len(final_scores),
        "pruning_rounds": pruning_rounds,
        "zero_count_pruned": zero_pruned,
        "marginal_loss_pruned": loss_pruned,
        "final_em_nll": total_nll,
        "unused_lexical_train": sum(1 for tok in final_scores if counts.get(tok, 0) == 0),
        "akshara_guard_milli": akshara_guard_milli,
    }
    return final_scores, stats
