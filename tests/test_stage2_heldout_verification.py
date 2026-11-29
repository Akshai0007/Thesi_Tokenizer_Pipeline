"""Stage 2 regression tests for held-out receipt validation and decontamination hardening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mltok import contract_checks, registry

REPO = Path(__file__).resolve().parents[1]


def test_decontaminate_receipt_verification_and_drop_reasons(tmp_path):
    registry.load_plugins()

    docs = [
        "തിരുവനന്തപുരം കേരളത്തിലെ ഒരു പ്രധാന നഗരമാണ് ഇവിടെ വിദ്യാർത്ഥികൾ പഠിക്കുന്നു.",
        "വയനാട്ടിലെ തേയിലത്തോട്ടങ്ങളും മഞ്ഞുമൂടിയ മലനിരകളും വിനോദസഞ്ചാരികളെ ആകർഷിക്കുന്നു.",
    ]
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in docs) + "\n",
        encoding="utf-8",
    )
    norm = registry.make("normalizer", "ml_conservative")
    canon_lines = [norm.normalize(t) for t in docs]
    canon_bytes = sum(len(t.encode("utf-8")) for t in canon_lines)
    hasher = hashlib.sha256()
    for t in canon_lines:
        hasher.update((t + "\n").encode("utf-8"))

    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema": "mltok.heldout_receipt.v1",
                "normalizer": "ml_conservative",
                "expected_docs": 2,
                "expected_canonical_bytes": canon_bytes,
                "expected_canonical_sha256": hasher.hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    flt = registry.make(
        "filter",
        {"type": "decontaminate", "paths": [str(heldout)], "strict": True, "receipt_path": str(receipt)},
    )
    assert flt.primary_docs_count == 2
    assert flt.primary_canonical_bytes == canon_bytes
    assert flt.primary_canonical_sha256 == hasher.hexdigest()

    # Exact, substring, word_ngram, and char_jaccard drop counters
    assert flt.keep(docs[0]) is False
    assert flt.last_drop_reason == "exact"
    assert flt.keep("പ്രാരംഭം " + docs[1][5:45] + " അവസാനം") is False
    assert flt.last_drop_reason == "substring"
    assert flt.keep("വേറെ മുന്നൊട്ട് തിരുവനന്തപുരം കേരളത്തിലെ ഒരു പ്രധാന നഗരമാണ് ഇവിടെ") is False
    assert flt.last_drop_reason in ("substring", "word_ngram")
    # Pure word_ngram hit (< 35 chars contiguous due to punctuation tweak inside anchor)
    w_hit = "ആമുഖം തിരുവനന്തപുരം  കേരളത്തിലെ\nഒരു   പ്രധാന\tനഗരമാണ് ഇവിടെ വിദ്യാർത്ഥികൾ കൂട്ടിച്ചേർക്കൽ"
    flt_sub_high = registry.make(
        "filter",
        {"type": "decontaminate", "paths": [str(heldout)], "strict": True, "min_substring_chars": 80, "ngram_words": 5},
    )
    assert flt_sub_high.keep(w_hit) is False
    assert flt_sub_high.last_drop_reason == "word_ngram"
    # Char Jaccard hit (shares 16-char anchor for candidate retrieval, breaks 6-word & 65-char match, >=0.6 Jaccard)
    jac_flt = registry.make(
        "filter",
        {
            "type": "decontaminate",
            "paths": [str(heldout)],
            "strict": True,
            "min_substring_chars": 65,
            "ngram_words": 20,
            "jaccard_threshold": 0.6,
        },
    )
    perturbed = docs[0][:25] + "!" + docs[0][26:]
    assert jac_flt.keep(perturbed) is False
    assert jac_flt.last_drop_reason == "char_jaccard"
    assert jac_flt.drop_counts["char_jaccard"] == 1

    # Mismatched expected count / bytes / hash fail closed
    with pytest.raises(ValueError, match="document count"):
        registry.make(
            "filter",
            {"type": "decontaminate", "paths": [str(heldout)], "strict": True, "expected_docs": 3},
        )
    with pytest.raises(ValueError, match="canonical byte"):
        registry.make(
            "filter",
            {"type": "decontaminate", "paths": [str(heldout)], "strict": True, "expected_canonical_bytes": canon_bytes + 1},
        )
    with pytest.raises(ValueError, match="SHA-256"):
        registry.make(
            "filter",
            {"type": "decontaminate", "paths": [str(heldout)], "strict": True, "expected_canonical_sha256": "0" * 64},
        )


def test_decontaminate_rejects_bad_utf8_bad_json_and_empty_strict(tmp_path):
    registry.load_plugins()

    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b'{"text": "\xff\xfe"}\n')
    with pytest.raises(UnicodeDecodeError):
        registry.make("filter", {"type": "decontaminate", "paths": [str(bad_utf8)], "strict": True})

    bad_json = tmp_path / "bad_json.jsonl"
    bad_json.write_text('["not-a-dict"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        registry.make("filter", {"type": "decontaminate", "paths": [str(bad_json)], "strict": True})

    missing_text = tmp_path / "missing_text.jsonl"
    missing_text.write_text('{"id": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="string field 'text'"):
        registry.make("filter", {"type": "decontaminate", "paths": [str(missing_text)], "strict": True})

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 documents"):
        registry.make("filter", {"type": "decontaminate", "paths": [str(empty_file)], "strict": True})


def test_real_flores200_heldout_matches_committed_receipt():
    registry.load_plugins()
    receipt_path = REPO / "experiments/mom_bpe/flores200_heldout_receipt_v1.json"
    assert receipt_path.is_file()
    assert contract_checks.check_independence(str(REPO / "mltok/plugins/filter/decontaminate.py"))[0][0] == "PASS"

    real_heldout = REPO.parent / "nextgen-runs/local-audit/flores_plus/flores200_mal_Mlym_heldout.jsonl"
    if not real_heldout.is_file():
        pytest.skip("Local FLORES-200 heldout artifact not present outside repo")

    flt = registry.make(
        "filter",
        {
            "type": "decontaminate",
            "paths": [str(real_heldout)],
            "strict": True,
            "receipt_path": str(receipt_path),
        },
    )
    assert flt.primary_docs_count == 562
    assert flt.primary_canonical_bytes == 803710


def test_exact_heldout_receipt_rejects_metadata_only_change(tmp_path):
    from mltok.lib.heldout import iter_heldout_texts
    registry.load_plugins()
    text = "Synthetic held-out text for exact split verification"
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_bytes((json.dumps({"split": "dev", "text": text}) + "\n").encode())
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({
        "schema": "mltok.heldout_receipt.v1", "normalizer": "nfc",
        "expected_docs": 1, "expected_canonical_bytes": len(text.encode()),
        "expected_canonical_sha256": hashlib.sha256((text + "\n").encode()).hexdigest(),
        "file_lf_sha256": hashlib.sha256(heldout.read_bytes()).hexdigest(),
    }))
    opts = {"type": "decontaminate", "strict": True, "paths": [str(heldout)],
            "receipt_path": str(receipt)}
    assert registry.make("filter", opts).heldout_identity["documents"] == 1
    heldout.write_bytes(heldout.read_bytes().replace(b'"dev"', b'"devtest"'))
    assert list(iter_heldout_texts(heldout)) == [text]
    with pytest.raises(ValueError, match="pinned exact"):
        registry.make("filter", opts)
    heldout.write_text('{"text":"  "}', encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        list(iter_heldout_texts(heldout))
