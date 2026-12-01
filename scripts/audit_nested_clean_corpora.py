"""Verify exact nested canonical document hashes for matched-mixture clean corpora."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from mltok import registry
from mltok.lib.corpus_audit import canonical_train_rows
from mltok.lib.io import data_fingerprint, list_shards


def audit(paths):
    registry.load_plugins()
    previous = None
    pairs, inventory = [], []
    basis = None
    for path in paths:
        stats = json.loads((path / "clean_stats.json").read_bytes())
        identity = stats["canonical_normalizer"], stats["target_share"]
        if basis is None:
            basis = identity
        if identity != basis or stats["quota_basis"] != "canonical_utf8":
            raise ValueError("Size-only audit requires the same canonical normalizer and target source mixture")
        shards = list_shards(path / "train")
        fingerprint = data_fingerprint(shards)
        if not shards or fingerprint != stats["clean_fingerprints"]["train"]:
            raise ValueError(f"Training shard fingerprint mismatch in {path}")
        norm = registry.make("normalizer", basis[0]).normalize
        current = {}
        source_bytes = Counter()
        for canonical, source in canonical_train_rows(shards, norm):
            digest = hashlib.sha256(canonical).digest()
            if digest in current:
                raise ValueError(f"Duplicate canonical document hash in {path}")
            current[digest] = source
            source_bytes[source] += len(canonical)
        actual_bytes = sum(source_bytes.values())
        if not actual_bytes or actual_bytes != stats["train_bytes"] or stats["train_docs"] != len(current):
            raise ValueError(f"Realized training counts differ from the receipt in {path}")
        shares = {source: count / actual_bytes for source, count in sorted(source_bytes.items())}
        inventory.append({"corpus": str(path), "documents": len(current), "canonical_bytes": actual_bytes,
                          "train_fingerprint": fingerprint, "realized_source_shares": shares})
        if previous is not None:
            missing = previous.keys() - current.keys()
            moved = sum(source != current[digest] for digest, source in previous.items() if digest in current)
            pairs.append({"missing": len(missing), "source_attribution_changes": moved,
                          "strict_subset": not missing and len(previous) < len(current)})
        previous = current
    mix_ok = all(set(item["realized_source_shares"]) == set(basis[1]) and
                 all(abs(item["realized_source_shares"][source] - share) <= .03
                     for source, share in basis[1].items()) for item in inventory)
    return {"schema": "mltok.nested_clean_audit.v1", "target_share": basis[1],
            "source_share_tolerance": .03, "realized_mix_matches_target": mix_ok,
            "inventory": inventory, "pairs": pairs,
            "matched_mix_nested": mix_ok and all(row["strict_subset"] and row["source_attribution_changes"] == 0
                                                  for row in pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpora", nargs="+", type=Path, help="Verified clean directories, smallest first")
    args = parser.parse_args()
    if len(args.corpora) < 2:
        parser.error("Provide at least two clean directories")
    result = audit(args.corpora)
    print(json.dumps(result, indent=2))
    return 0 if result["matched_mix_nested"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
