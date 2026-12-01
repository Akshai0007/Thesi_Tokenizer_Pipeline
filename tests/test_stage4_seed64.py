import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from mltok import registry
from mltok.contracts import TrainContext
from mltok.lib.bpe_core import DEFAULT_SPECIALS
from mltok.lib.stage4_seed import RECEIPT, select_bare_aksharas
from scripts import freeze_and_score_stage4_ablation as panel
from scripts import run_stage4_ablation as driver
from test_stage6_mingram_checkpoint import _make_shards

PIN = "144ff8802038742413d306aa9362529c218f8ab3"
REPO = Path(__file__).resolve().parents[1]


def test_training_only_selection_uses_weighted_medial_total_and_byte_order():
    counts = {"▁കകി": 5, "▁ഗകി": 4, "▁കിക": 100,
              "▁കഗി": 5, "▁ഗഗി": 4, "▁ഗിഗ": 100,
              "▁കചി": 5, "▁ഗചി": 4,
              "▁കടു": 120, "▁ഗടു": 120,
              "▁കകു": 900, "▁പുനി": 1, "▁പുനിപ": 1,
              "▁കര്\u200dക്ക്": 2, "▁പര്\u200dക്ക്": 3}
    receipt = select_bare_aksharas(counts, ["ടു"], 64)
    assert [row["unit"] for row in receipt["selected_units"]][:3] == ["കി", "ഗി", "ചി"]
    first = receipt["selected_units"][0]
    assert (first["non_initial_intra_domain_occ"], first["total_occ"], first["distinct_types"]) == (9, 109, 3)
    assert all(row["unit"] not in {"ടു", "കു"} for row in receipt["selected_units"])
    assert any(row["is_legacy_zwj"] and "\u200d" in row["unit"] for row in receipt["selected_units"])
    assert select_bare_aksharas(dict(reversed(list(counts.items()))), ["ടു"], 64) == receipt
    assert select_bare_aksharas(counts, ["ടു"], 2)["injected_count"] == 2


def context(tmp_path, out):
    registry.load_plugins()
    return TrainContext(vocab=460, specials=DEFAULT_SPECIALS,
                        normalizer=registry.make("normalizer", "ml_conservative"),
                        pretokenizer=registry.make("pretokenizer", "lossless_word_prefix"),
                        out_dir=tmp_path / out, word_counts=None, shard_paths=_make_shards(tmp_path),
                        resources={"checkpoint": False})


def test_zero_limit_bit_identical_to_pinned_source(tmp_path):
    path = "mltok/plugins/algorithm/ml_mingram.py"
    original = subprocess.check_output(["git", "show", f"{PIN}:{path}"], cwd=REPO).decode()
    namespace = {}
    exec(compile(original.replace('@register("algorithm", "ml_mingram")\n', ""), path, "exec"), namespace)
    params = {"hybrid_min_count": 2, "seed_multiplier": 1.6}
    ctx = context(tmp_path, "old")
    namespace["MLMinGram"](**params).train(ctx)
    new = replace(ctx, out_dir=tmp_path / "new")
    registry.make("algorithm", {"type": "ml_mingram", **params, "stage4_bare_akshara_seed_limit": 0}).train(new)
    assert {p.name: p.read_bytes() for p in ctx.out_dir.iterdir()} == {
        p.name: p.read_bytes() for p in new.out_dir.iterdir()}
    assert not (new.out_dir / RECEIPT).exists()


def test_seed_augmentation_is_unprotected_and_resumable(tmp_path, monkeypatch):
    ctx = context(tmp_path, "augmented")
    latin = tmp_path / "lexical-capacity.jsonl"
    write_jsonl(latin, [(f"warm{a}{b} warm{a}{b}", "syn")
                        for a in "abcdefghijklm" for b in "nopqrstuvwxyz"])
    ctx = replace(ctx, shard_paths=[*ctx.shard_paths, str(latin)])
    algo = registry.make("algorithm", {"type": "ml_mingram", "seed_multiplier": 1.6,
                                      "atom_cap": 0, "stage4_bare_akshara_seed_limit": 8})
    module = __import__(type(algo).__module__)
    original = module.train_mingram_unigram_resumable
    calls = []

    def observed(counts, seed, **kwargs):
        rows = kwargs["initial_state"][1]["stage4_seed"]["selected_units"]
        chosen = [row["unit"] for row in rows]
        assert chosen and seed[-len(chosen):] == chosen
        assert set(chosen).isdisjoint(kwargs["protected"])
        calls.append(chosen)
        return original(counts, seed, **kwargs)

    monkeypatch.setattr(module, "train_mingram_unigram_resumable", observed)

    def interrupt(stage, number):
        if stage == "unigram_em_init":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        algo.train(replace(ctx, resources={"_on_checkpoint": interrupt}))
    be, info = algo.train(replace(ctx, resources={}))
    assert calls[0] == calls[1]
    assert len(be._pieces) == ctx.vocab == info["occupied_vocab"]
    receipt = panel.read_json(ctx.out_dir / RECEIPT)
    assert receipt["surviving_units"] == [unit for unit in calls[0] if unit in be.artifact["scores"]]
    assert info["stage4_seed_augmentation"]["sha256"] == panel.sha((ctx.out_dir / RECEIPT).read_bytes())
    fresh = replace(ctx, out_dir=tmp_path / "fresh", resources={})
    algo.train(fresh)
    for name in ("ml-mingram.json", "tokenizer.json", RECEIPT):
        assert (ctx.out_dir / name).read_bytes() == (fresh.out_dir / name).read_bytes()


def write_jsonl(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(panel.json_bytes({"text": text, "src": src}) for text, src in texts))


def test_freezer_filters_all_exclusions_and_resamples_independent_groups(tmp_path, monkeypatch):
    clean = tmp_path / "clean"
    write_jsonl(clean / "train" / "docs.jsonl", [("train", "A")])
    eval_texts = ["train", "flores", "dev", "hash", "sealed", "near", "yes1", "yes2", "yes3"]
    write_jsonl(clean / "eval" / "docs.jsonl", [(text, "A") for text in eval_texts])
    flores, dev = tmp_path / "flores.jsonl", tmp_path / "dev.jsonl"
    write_jsonl(flores, [("flores", "A")])
    write_jsonl(dev, [("dev", "A")])
    previous, sealed = tmp_path / "previous.txt", tmp_path / "sealed.txt"
    previous.write_text(panel.canonical_sha("hash"))
    sealed.write_text(panel.canonical_sha("sealed"))
    group_path = tmp_path / "groups.json"
    groups = {panel.canonical_sha(text): text for text in eval_texts}
    groups[panel.canonical_sha("near")] = "train"
    groups[panel.canonical_sha("yes3")] = "yes2"
    group_path.write_bytes(panel.json_bytes(groups))
    monkeypatch.setattr(panel, "receipt_identity", lambda *_: True)
    monkeypatch.setattr(driver, "clean_identity", lambda _: {"sources": ["A"]})
    frozen = panel.freeze_panel(clean, flores, [dev], [previous], [sealed], group_path, tmp_path / "panel")
    recovered, rows = panel.load_panel(tmp_path / "panel" / "panel_manifest.json")
    assert frozen == recovered
    assert [row["text"] for row in rows] == ["yes1", "yes3", "yes2"]
    assert len({row["group"] for row in rows}) == 2


def observations(candidate_ids=(10000, 10000), candidate_cuts=0):
    return [{"src": source, "group": f"{source}-{i}",
             "baseline": {"sites": 1000, "cuts": 1, "ids": 10000},
             "candidate": {"sites": 1000, "cuts": candidate_cuts, "ids": ids}}
            for source, ids in zip(("A", "B"), candidate_ids) for i in range(3)]


def test_paired_stratified_bootstrap_pass_and_threshold_failures():
    estimates = panel.bootstrap(observations())
    assert estimates == panel.bootstrap(observations())
    assert estimates["bootstrap_draws"] == 10000 and estimates["cut_delta_ci95"] == [-1, -1]
    assert all(panel.gates(estimates, True, True).values())
    per_source = panel.bootstrap(observations((9800, 10101)))
    assert per_source["id_ratio_ci95"][1] <= 1.002
    assert not panel.gates(per_source, True, True)["compression_fertility"]
    assert not panel.gates({**estimates, "cut_delta_ci95": [-1, 0]}, True, True)["orthography"]
    assert not panel.gates({**estimates, "id_ratio_ci95": [1, 1.002001]}, True, True)["compression_fertility"]
    assert not panel.gates(estimates, False, True)["hard_correctness"]
    assert not panel.gates(estimates, True, False)["experimental_identity"]


def test_evaluate_fails_closed_without_matching_fit_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "load_panel", lambda _: ({"panel_sha256": "frozen"}, []))
    result = panel.evaluate(tmp_path / "panel_manifest.json", tmp_path / "baseline",
                            tmp_path / "candidate", tmp_path / "fixtures")
    assert result["overall_pass"] is False
    assert result["gate_results"]["experimental_identity"] is False
    assert result["gate_results"]["orthography"] is None
