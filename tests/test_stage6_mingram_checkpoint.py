"""Stage 6 regression tests for crash-safe ML-MinGram checkpointing and deterministic resumption."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from mltok import contract_checks, registry
from mltok.contracts import TrainContext
from mltok.lib.bpe_core import DEFAULT_SPECIALS
from mltok.lib.mingram_checkpoint import (
    CheckpointCompatibilityError,
    CheckpointManager,
    train_mingram_unigram_resumable,
)
from mltok.lib.mingram_core import mingram_encoder_identity, train_mingram_unigram

REPO = Path(__file__).resolve().parents[1]


def _make_shards(tmp_path: Path) -> list[str]:
    shard = tmp_path / "train-0000.jsonl.gz"
    extra_words = [
        "തിരുവനന്തപുരം", "കൊച്ചി", "കോഴിക്കോട്", "തൃശ്ശൂർ", "കണ്ണൂർ", "പാലക്കാട്",
        "മലപ്പുറം", "ഇടുക്കി", "വയനാട്", "ആലപ്പുഴ", "കൊല്ലം", "കോട്ടയം", "പത്തനംതിട്ട", "കാസർഗോഡ്",
        "കമ്പ്യൂട്ടർ", "ശാസ്ത്രം", "ഗവേഷണം", "വിദ്യാഭ്യാസം", "സർവ്വകലാശാല", "സാങ്കേതികം",
        "മലയാളഭാഷ", "സാഹിത്യം", "കവിതകൾ", "കഥകൾ", "നോവലുകൾ", "നാടകങ്ങൾ", "ചരിത്രം", "സംസ്കാരം",
        "വ്യാകരണം", "അക്ഷരമാല", "ചില്ലക്ഷരം", "കൂട്ടക്ഷരം", "സ്വരങ്ങൾ", "വ്യഞ്ജനങ്ങൾ", "മാത്രകൾ",
    ]
    rows = [
        {
            "text": (
                f"മലയാളം ടോക്കണൈസർ ഗവേഷണ പ്രമാണം {i} {extra_words[i % len(extra_words)]} "
                f"{extra_words[(i * 7 + 3) % len(extra_words)]}. "
                "അക്ഷരങ്ങളും കൂട്ടക്ഷരങ്ങളും ചില്ലക്ഷരങ്ങളും കൃത്യമായി സംരക്ഷിക്കണം. "
                "കേരളം ഇന്ത്യയിലെ സുന്ദരമായ സംസ്ഥാനമാണ് 2026."
            ),
            "src": "syn",
        }
        for i in range(90)
    ]
    with gzip.open(shard, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return [str(shard)]


def test_mingram_interrupted_resumption_bit_exact_and_identity_preserved(tmp_path):
    registry.load_plugins()
    assert contract_checks.check_independence(str(REPO / "mltok/plugins/algorithm/ml_mingram.py"))[0][0] == "PASS"

    norm = registry.make("normalizer", {"type": "ml_conservative", "terminal_chillu": True})
    pre = registry.make("pretokenizer", {"type": "lossless_word_prefix"})
    algo = registry.make(
        "algorithm",
        {
            "type": "ml_mingram",
            "seed_multiplier": 1.6,
            "hybrid_min_count": 2,
            "alphabet_coverage": 0.99,
            "shrink_factor": 0.35,
            "akshara_guard_milli": 1000,
        },
    )
    shards = _make_shards(tmp_path)

    # 1. Uninterrupted reference run (no checkpointing)
    out_fresh = tmp_path / "fresh"
    out_fresh.mkdir()
    be_fresh, info_fresh = algo.train(
        TrainContext(
            vocab=460,
            specials=DEFAULT_SPECIALS,
            normalizer=norm,
            pretokenizer=pre,
            out_dir=out_fresh,
            word_counts=None,
            shard_paths=shards,
            resources={"checkpoint": False},
        )
    )

    # 2. Interrupted run that crashes right after seed_bpe
    out_resumed = tmp_path / "resumed"
    out_resumed.mkdir()
    events = []

    def crash_on_seed(stage: str, rnd: int) -> None:
        events.append((stage, rnd))
        if stage == "seed_bpe":
            raise KeyboardInterrupt(f"Simulated kill at {stage}:{rnd}")

    with pytest.raises(KeyboardInterrupt):
        algo.train(
            TrainContext(
                vocab=460,
                specials=DEFAULT_SPECIALS,
                normalizer=norm,
                pretokenizer=pre,
                out_dir=out_resumed,
                word_counts=None,
                shard_paths=shards,
                resources={"checkpoint": True, "checkpoint_keep": 2, "_on_checkpoint": crash_on_seed},
            )
        )
    assert ("seed_bpe", 0) in events
    assert (out_resumed / ".checkpoints" / "index.json").is_file()

    # 3. Resume from checkpoint without crashing
    be_resumed, info_resumed = algo.train(
        TrainContext(
            vocab=460,
            specials=DEFAULT_SPECIALS,
            normalizer=norm,
            pretokenizer=pre,
            out_dir=out_resumed,
            word_counts=None,
            shard_paths=shards,
            resources={"checkpoint": True, "checkpoint_keep": 2},
        )
    )

    assert be_resumed.artifact["scores"] == be_fresh.artifact["scores"]
    assert list(be_resumed.artifact["scores"].items()) == list(be_fresh.artifact["scores"].items())
    probe = "കേരളം India മലയാളം 2026! എൻ്റ ൎക്കു് ക്\u200dഷ"
    assert be_resumed.encode_batch([probe])[0] == be_fresh.encode_batch([probe])[0]
    assert info_resumed["occupied_vocab"] == info_fresh["occupied_vocab"]

    # Encoder identity must remain strictly unchanged (mingram_core.py untouched)
    assert "mingram_core.py" in mingram_encoder_identity()


def test_resumable_unigram_pruning_round_interruption_is_bit_exact(tmp_path):
    word_counts = {
        "അ": 200, "ക": 180, "ത": 170, "പ": 160, "മ": 150, "ല": 140, "ന": 130, "ര": 120,
        "അക": 90, "കത": 85, "തപ": 80, "പമ": 75, "മല": 70, "ലന": 65, "നര": 60, "രഅ": 55,
        "അകത": 50, "കതപ": 45, "തപമ": 40, "പമല": 35, "മലന": 30, "ലനര": 28, "നരഅ": 26,
        "അകതപ": 22, "കതപമ": 20, "തപമല": 18, "പമലന": 16, "മലനര": 14, "അകതപമ": 12,
        "വിദ്യാർത്ഥി": 33, "കേരളം": 44, "മലയാളം": 52, "സാഹിത്യം": 25, "ശാസ്ത്രം": 21,
    }
    protected = {"അ", "ക", "ത", "പ", "മ", "ല", "ന", "ര"}
    seed_tokens = list(word_counts.keys()) + ["വി", "ദ്യ", "കേ", "രള", "മല", "യാ", "സാ", "ഹി", "ശാ", "സ്"]
    target_vocab = 18

    fresh_scores, fresh_stats = train_mingram_unigram(
        word_counts,
        seed_tokens,
        target_vocab=target_vocab,
        protected=protected,
        shrink_factor=0.35,
        em_iters=2,
        final_em_iters=2,
        akshara_guard_milli=1000,
    )
    assert fresh_stats["pruning_rounds"] >= 2

    ckpt_dir = tmp_path / "em_ckpts"
    mgr1 = CheckpointManager(ckpt_dir, compat_key="em_test_v1", keep_generations=2)

    def crash_round_1(stage: str, rnd: int) -> None:
        if stage == "unigram_prune_round" and rnd == 1:
            raise KeyboardInterrupt("Simulated SIGKILL after round 1")

    with pytest.raises(KeyboardInterrupt):
        train_mingram_unigram_resumable(
            word_counts,
            seed_tokens,
            target_vocab=target_vocab,
            protected=protected,
            shrink_factor=0.35,
            em_iters=2,
            final_em_iters=2,
            akshara_guard_milli=1000,
            checkpoint_mgr=mgr1,
            on_checkpoint=crash_round_1,
        )

    mgr2 = CheckpointManager(ckpt_dir, compat_key="em_test_v1", keep_generations=2)
    loaded = mgr2.load_latest()
    assert loaded is not None and loaded[0] == "unigram_prune_round"
    resumed_scores, resumed_stats = train_mingram_unigram_resumable(
        word_counts,
        seed_tokens,
        target_vocab=target_vocab,
        protected=protected,
        shrink_factor=0.35,
        em_iters=2,
        final_em_iters=2,
        akshara_guard_milli=1000,
        checkpoint_mgr=mgr2,
        initial_state=loaded,
    )
    assert resumed_scores == fresh_scores
    assert list(resumed_scores.items()) == list(fresh_scores.items())
    assert resumed_stats == fresh_stats


def test_checkpoint_manager_corruption_fallback_and_compat_check(tmp_path):
    ckpt_dir = tmp_path / "ckpts"
    mgr = CheckpointManager(ckpt_dir, compat_key="key_v1", keep_generations=2)
    mgr.save("stage_1", {"val": 101})
    gen2 = mgr.save("stage_2", {"val": 202})

    # Corrupt newest generation -> must automatically fall back to generation 1
    gen2.write_bytes(b"corrupted-partial-bytes")
    loaded = mgr.load_latest()
    assert loaded is not None
    assert loaded == ("stage_1", {"val": 101})

    # Incompatible compat_key fails closed
    wrong_mgr = CheckpointManager(ckpt_dir, compat_key="key_v2", keep_generations=2)
    with pytest.raises(CheckpointCompatibilityError, match="compatibility key mismatch"):
        wrong_mgr.load_latest()


def test_checkpoint_legacy_index_and_concurrent_writers(tmp_path):
    import json
    from mltok.lib.mingram_checkpoint import CHECKPOINT_SCHEMA

    root = tmp_path / "ckpts"
    old = CheckpointManager(root, compat_key="run")
    legacy = root / "ckpt_000001_old.bin"
    legacy.write_bytes(b"legacy fixture")
    with pytest.raises(CheckpointCompatibilityError, match="Legacy pickle"):
        old.load_latest()
    assert legacy.read_bytes() == b"legacy fixture"

    safe = CheckpointManager(tmp_path / "safe", compat_key="run", keep_generations=1)
    first = safe.save("alphabet", {"count": 1})
    writer = CheckpointManager(safe.dir, compat_key="run")
    index = safe.dir / "index.json"
    previous = index.read_bytes()
    second = safe.save("seed_bpe", {"count": 2})
    index.write_bytes(previous)
    assert CheckpointManager(safe.dir, compat_key="run").load_latest() == ("seed_bpe", {"count": 2})
    with pytest.raises(CheckpointCompatibilityError, match="Another writer"):
        writer.save("seed_bpe", {"count": 3})

    neighbor = tmp_path / "neighbor"
    neighbor.write_text("retain")
    index.write_text(json.dumps({"schema": CHECKPOINT_SCHEMA, "generations": [
        {"generation": 1, "file": "../neighbor"}
    ]}))
    safe.save("unigram_final", {"count": 3})
    assert first.is_file() and second.is_file()
    assert neighbor.read_text() == "retain"


def test_snapshot_inventory_can_restore_unfinished_safe_mingram_generation(tmp_path):
    from mltok.snapshots import Snapshots

    run = tmp_path / "run"
    checkpoint = run / "variants" / "variant-key" / ".checkpoints"
    manager = CheckpointManager(checkpoint, compat_key="verified")
    generation = manager.save("seed_bpe", {"values": [1, 2, 3]})
    (checkpoint / "ckpt_000001_old.bin").write_bytes(b"legacy")
    snaps = Snapshots({}, None, run, None, lambda *_: None)
    inventory = snaps._inventory("run")
    assert set(inventory) == {f"variants/variant-key/.checkpoints/{generation.name}"}
    assert not snaps._inventory("run", include_ckpt=False)


def test_checkpoint_rejects_changed_normalization_before_recovery(tmp_path):
    registry.load_plugins()
    pre = registry.make("pretokenizer", "lossless_word_prefix")
    shards = _make_shards(tmp_path)
    out = tmp_path / "same-output"
    out.mkdir()
    algo = registry.make("algorithm", "ml_mingram")

    def stop(stage, _round):
        if stage == "corpus_counts":
            raise KeyboardInterrupt

    def context(chillu):
        norm = registry.make("normalizer", {"type": "ml_conservative", "terminal_chillu": chillu})
        return TrainContext(vocab=600, specials=DEFAULT_SPECIALS, normalizer=norm, pretokenizer=pre,
                            out_dir=out, word_counts=None, shard_paths=shards,
                            resources={"_on_checkpoint": stop})

    with pytest.raises(KeyboardInterrupt):
        algo.train(context(True))
    path = next((out / ".checkpoints").glob("0*.json"))
    original = path.read_bytes()
    with pytest.raises(CheckpointCompatibilityError, match="compatibility key mismatch"):
        algo.train(context(False))
    assert path.read_bytes() == original
