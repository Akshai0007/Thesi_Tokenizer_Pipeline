"""Stage 7 regression tests for GuardedMinGramPreTrainedTokenizer HF API & parity."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch
from transformers import DataCollatorWithPadding

from mltok.lib.guarded_hf_tokenizer import GuardedMinGramPreTrainedTokenizer
from mltok.lib.mingram_core import load_mingram_backend

REPO = Path(__file__).resolve().parents[1]
SCALE_A_DIR = REPO.parent / "nextgen-runs/scale48k-v2/cov9999/ML-MinGram-WP-G1000"
FLORES_PATH = REPO.parent / "nextgen-runs/local-audit/flores_plus/flores200_mal_Mlym_heldout.jsonl"


def _make_sample_backend_dir(tmp_path: Path) -> Path:
    import gzip
    from mltok import registry
    from mltok.contracts import TrainContext
    from mltok.lib.bpe_core import DEFAULT_SPECIALS

    registry.load_plugins()
    shard = tmp_path / "train.jsonl.gz"
    rows = [
        {
            "text": (
                f"കേരളം ഇന്ത്യയിലെ സുന്ദരമായ സംസ്ഥാനമാണ് പ്രമാണം {i}. "
                "മലയാളം ഭാഷയും അക്ഷരമാലയും ചില്ലക്ഷരങ്ങളും കൃത്യമായി പഠിക്കാം."
            ),
            "src": "syn",
        }
        for i in range(40)
    ]
    with gzip.open(shard, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    art_dir = tmp_path / "art"
    art_dir.mkdir()
    norm = registry.make("normalizer", {"type": "ml_conservative", "terminal_chillu": True})
    pre = registry.make("pretokenizer", {"type": "lossless_word_prefix"})
    algo = registry.make(
        "algorithm",
        {"type": "ml_mingram", "hybrid_min_count": 2, "alphabet_coverage": 0.99},
    )
    algo.train(
        TrainContext(
            vocab=600,
            specials=DEFAULT_SPECIALS,
            normalizer=norm,
            pretokenizer=pre,
            out_dir=art_dir,
            word_counts=None,
            shard_paths=[str(shard)],
            resources={"checkpoint": False},
        )
    )
    return art_dir


def test_guarded_hf_tokenizer_exact_parity_save_reload_and_torch_collator(tmp_path):
    art_dir = _make_sample_backend_dir(tmp_path)
    backend = load_mingram_backend(art_dir)
    hf_tok = GuardedMinGramPreTrainedTokenizer.from_pretrained(str(art_dir))

    assert hf_tok.vocab_size == len(backend._pieces)
    assert len(hf_tok) == len(backend._pieces)
    for sp, expected_id in backend.special_ids.items():
        assert hf_tok.convert_tokens_to_ids(sp) == expected_id

    probes = [
        "",
        "കേരളം India മലയാളം 2026!",
        "എൻ്റ ൎക്കു് ക്\u200dഷ ക്\u200cഷ സദ്\u200cവാരം",
        "▁▂ leading  double   spaces\nnewline",
        "<|im_start|>literal control string in plain text<|im_end|>",
    ]
    for p in probes:
        native_ids = backend.encode_batch([p])[0]
        hf_ids = hf_tok(p, add_special_tokens=False)["input_ids"]
        assert hf_ids == native_ids
        assert hf_tok.decode(hf_ids, skip_special_tokens=False) == backend.expected(p)
        assert set(hf_ids).isdisjoint(backend._control_ids)

    # Batch encoding + DataCollatorWithPadding + PyTorch tensors
    batch = hf_tok(probes[1:4], padding=True, return_tensors="pt")
    assert isinstance(batch["input_ids"], torch.Tensor)
    assert batch["input_ids"].shape[0] == 3
    assert hf_tok.pad_token_id == backend.special_ids["<pad>"]

    samples = [{"input_ids": hf_tok.encode(p)} for p in probes[1:4]]
    collated = DataCollatorWithPadding(hf_tok)(samples)
    assert collated["input_ids"].shape == batch["input_ids"].shape

    # save_pretrained + reload preserves exact vocab & outputs
    saved_dir = tmp_path / "saved_hf"
    hf_tok.save_pretrained(str(saved_dir))
    reloaded = GuardedMinGramPreTrainedTokenizer.from_pretrained(str(saved_dir))
    assert reloaded.vocab_size == hf_tok.vocab_size
    for p in probes:
        assert reloaded(p)["input_ids"] == hf_tok(p)["input_ids"]


def test_guarded_hf_tokenizer_scale_a_and_flores200_zero_divergence():
    if not SCALE_A_DIR.is_dir() or not FLORES_PATH.is_file():
        pytest.skip("Scale-A artifact or FLORES-200 heldout not present locally")

    backend = load_mingram_backend(SCALE_A_DIR)
    hf_tok = GuardedMinGramPreTrainedTokenizer.from_pretrained(str(SCALE_A_DIR))
    docs = [json.loads(line)["text"] for line in FLORES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(docs) == 562

    t0 = time.perf_counter()
    native_encoded = backend.encode_batch(docs)
    t_native = time.perf_counter() - t0

    t1 = time.perf_counter()
    hf_encoded = hf_tok(docs, add_special_tokens=False)["input_ids"]
    t_hf = time.perf_counter() - t1

    assert len(hf_encoded) == 562
    assert hf_encoded == native_encoded
    for text, ids in zip(docs, hf_encoded):
        assert hf_tok.decode(ids, skip_special_tokens=False) == backend.expected(text)
    assert t_native > 0 and t_hf > 0
