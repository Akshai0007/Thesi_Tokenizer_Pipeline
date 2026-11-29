"""Crash-safe generationed checkpointing and resumable Unigram Hard-EM for ML-MinGram."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .atomic import atomic_writer
from .mingram_core import (
    _em_step,
    _initial_log_probs,
    build_trie,
    guarded_akshara_positions,
    is_malayalam_dangling,
    viterbi_segment,
)

CHECKPOINT_SCHEMA = "mltok.mingram_ckpt.v1"


class CheckpointCompatibilityError(ValueError):
    """Raised when an existing checkpoint belongs to an incompatible run/config."""


class CheckpointManager:
    """Atomic, SHA-256 verified, generation-retained checkpoint store."""

    def __init__(
        self,
        directory: Path | str,
        *,
        compat_key: str,
        keep_generations: int = 2,
    ) -> None:
        if keep_generations < 1:
            raise ValueError("keep_generations must be >= 1")
        self.dir = Path(directory)
        self.compat_key = str(compat_key)
        self.keep_generations = int(keep_generations)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.dir / "index.json"
        self._generation = self._scan_max_generation()

    def _scan_max_generation(self) -> int:
        max_gen = 0
        if self._index_path.is_file():
            try:
                data = json.loads(self._index_path.read_text(encoding="utf-8"))
                max_gen = max(max_gen, int(data.get("latest_generation", 0)))
            except Exception:
                pass
        for p in self.dir.glob("ckpt_*.bin"):
            stem_parts = p.stem.split("_", 2)
            if len(stem_parts) >= 2 and stem_parts[1].isdigit():
                max_gen = max(max_gen, int(stem_parts[1]))
        return max_gen

    def save(self, stage: str, payload: dict[str, Any]) -> Path:
        self._generation += 1
        gen = self._generation
        safe_stage = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stage)
        ckpt_path = self.dir / f"ckpt_{gen:06d}_{safe_stage}.bin"
        raw_payload = pickle.dumps(payload, protocol=4)
        payload_sha = hashlib.sha256(raw_payload).hexdigest()
        envelope = {
            "schema": CHECKPOINT_SCHEMA,
            "compat_key": self.compat_key,
            "generation": gen,
            "stage": stage,
            "payload_sha256": payload_sha,
            "payload": raw_payload,
        }
        with atomic_writer(ckpt_path, overwrite=True) as stream:
            stream.write(pickle.dumps(envelope, protocol=4))

        meta = self._read_index()
        entries = list(meta.get("generations", []))
        entries.append(
            {
                "generation": gen,
                "stage": stage,
                "file": ckpt_path.name,
                "payload_sha256": payload_sha,
            }
        )
        # Keep only the latest N generation files on disk AFTER the new one is durable
        to_prune = entries[: -self.keep_generations] if len(entries) > self.keep_generations else []
        retained = entries[-self.keep_generations :]
        index_doc = {
            "schema": CHECKPOINT_SCHEMA,
            "compat_key": self.compat_key,
            "latest_generation": gen,
            "generations": retained,
        }
        with atomic_writer(self._index_path, overwrite=True) as stream:
            stream.write((json.dumps(index_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        for old in to_prune:
            (self.dir / old["file"]).unlink(missing_ok=True)
        return ckpt_path

    def _read_index(self) -> dict[str, Any]:
        if not self._index_path.is_file():
            return {}
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _candidate_paths(self) -> list[Path]:
        candidates: list[Path] = []
        meta = self._read_index()
        if meta:
            if meta.get("compat_key") and meta["compat_key"] != self.compat_key:
                raise CheckpointCompatibilityError(
                    f"Checkpoint compatibility key mismatch: expected {self.compat_key}, found {meta['compat_key']}"
                )
            for item in reversed(meta.get("generations", [])):
                p = self.dir / str(item.get("file", ""))
                if p.is_file():
                    candidates.append(p)
        # Also include on-disk ckpt_*.bin files sorted descending in case index.json lagged behind
        seen = {p.name for p in candidates}
        disk_files = sorted(self.dir.glob("ckpt_*.bin"), reverse=True)
        for p in disk_files:
            if p.name not in seen:
                candidates.append(p)
        return candidates

    def load_latest(self) -> tuple[str, dict[str, Any]] | None:
        """Load the newest SHA-256-verified checkpoint matching `compat_key`, falling back to prior generation."""
        candidates = self._candidate_paths()
        if not candidates:
            return None
        for p in candidates:
            try:
                envelope = pickle.loads(p.read_bytes())
                if not isinstance(envelope, dict) or envelope.get("schema") != CHECKPOINT_SCHEMA:
                    continue
                if envelope.get("compat_key") != self.compat_key:
                    raise CheckpointCompatibilityError(
                        f"Checkpoint compatibility key mismatch in {p.name}: expected {self.compat_key}, found {envelope.get('compat_key')}"
                    )
                raw_payload = envelope.get("payload")
                if not isinstance(raw_payload, (bytes, bytearray)):
                    continue
                if hashlib.sha256(raw_payload).hexdigest() != envelope.get("payload_sha256"):
                    continue
                payload = pickle.loads(raw_payload)
                if not isinstance(payload, dict):
                    continue
                return str(envelope["stage"]), payload
            except CheckpointCompatibilityError:
                raise
            except Exception:
                continue
        return None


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
                        "active": active,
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
                        "active": active,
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
                        "active": active,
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
