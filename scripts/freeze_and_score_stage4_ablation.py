"""Freeze and evaluate the independent Stage 4 decision panel."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mltok.lib.atomic import atomic_writer
from mltok.lib.heldout import FLORES_RECEIPT, receipt_identity
from mltok.lib.io import list_shards, open_text
from mltok.lib.mingram_core import load_mingram_backend
from mltok.lib.orthographic_units import UNITIZERS
from mltok.lib.stage4_seed import RECEIPT, contains_malayalam, is_legacy_zwj, selected_digest
from mltok.plugins.metric import akshara_offsets_v2
from mltok.plugins.normalizer.malayalam_conservative import MalayalamConservative

NORMALIZE = MalayalamConservative().normalize
SCORER = "akshara_offsets_v2"
DRAWS = 10_000
SEED = 20261201


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def write_new(path, data):
    with atomic_writer(path, overwrite=False) as stream:
        stream.write(data)


def read_json(path):
    return json.loads(path.read_bytes())


def rows(paths):
    for path in paths:
        with open_text(path) as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError(f"Invalid text record at {path}:{number}")
                yield row


def canonical_sha(text):
    return sha(NORMALIZE(text).encode())


def validate_hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError("Expected lowercase canonical SHA-256")
    return value


def hash_list(path):
    return {validate_hash(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def freeze_panel(clean, flores, excludes, hash_files, sealed_files, duplicate_groups, out):
    if not excludes and not hash_files:
        raise ValueError("Supply Scale-A and previously inspected development exclusions")
    if (out / "panel_manifest.json").exists():
        raise FileExistsError("Decision panel already frozen")
    receipt_identity(FLORES_RECEIPT, [flores], read_json(FLORES_RECEIPT))
    from scripts.run_stage4_ablation import clean_identity

    clean_binding = clean_identity(clean)
    groups = read_json(duplicate_groups)
    if not isinstance(groups, dict) or any(not isinstance(group, str) or not group for group in groups.values()):
        raise ValueError("Expected a JSON map of canonical SHA-256 to duplicate group ID")
    for digest in groups:
        validate_hash(digest)
    excluded = {canonical_sha(row["text"]) for row in rows(list_shards(clean / "train"))}
    for path in (flores, *excludes):
        excluded.update(canonical_sha(row["text"]) for row in rows([path]))
    for path in (*hash_files, *sealed_files):
        excluded.update(hash_list(path))
    excluded_groups = {groups[key] for key in excluded if key in groups}
    panel, group_sources = [], {}
    seen = set()
    for row in rows(list_shards(clean / "eval")):
        surface = NORMALIZE(row["text"])
        digest = sha(surface.encode())
        if digest in seen or digest in excluded:
            continue
        group = groups.get(digest)
        if group is None:
            raise ValueError(f"Missing duplicate-group assignment for {digest}")
        if group in excluded_groups:
            continue
        source = row.get("src")
        if not isinstance(source, str) or not source:
            raise ValueError("Missing evaluation source")
        if group_sources.setdefault(group, source) != source:
            raise ValueError(f"Duplicate group crosses bootstrap source strata: {group}")
        seen.add(digest)
        panel.append({"text": row["text"], "canonical_sha256": digest, "src": source,
                      "words": len(surface.split()), "group": group})
    if not panel or any(count < 2 for count in Counter(group_sources.values()).values()):
        raise ValueError("The panel requires at least two independent groups per represented source")
    if set(group_sources.values()) != set(clean_binding["sources"]):
        raise ValueError("The panel must cover every clean training source")
    panel.sort(key=lambda row: (row["src"], row["group"], row["canonical_sha256"]))
    data = b"".join(map(json_bytes, panel))
    sources = dict(Counter(row["src"] for row in panel))
    manifest = {"schema": "mltok.stage4_panel.v1", "panel_sha256": sha(data), "documents": len(panel),
                "sources": sources, "scorer": SCORER, "scorer_sha256": scorer_sha(),
                "clean": clean_binding, "duplicate_groups_sha256": sha(duplicate_groups.read_bytes()),
                "exclusions": {"flores": sha(flores.read_bytes()), "unique_hashes": len(excluded),
                               "previous": [sha(p.read_bytes()) for p in (*excludes, *hash_files)],
                               "sealed": [sha(p.read_bytes()) for p in sealed_files]}}
    out.mkdir(parents=True, exist_ok=True)
    panel_path = out / "panel.jsonl"
    if panel_path.exists():  # recover a completed panel write interrupted before manifest publication
        if panel_path.read_bytes() != data:
            raise ValueError("An incompatible panel is already present")
    else:
        write_new(panel_path, data)
    write_new(out / "panel_manifest.json", json_bytes(manifest))
    return manifest


def scorer_sha():
    return sha(Path(akshara_offsets_v2.__file__).read_bytes().replace(b"\r\n", b"\n"))


def load_panel(path):
    manifest = read_json(path)
    data = path.with_name("panel.jsonl").read_bytes()
    if (manifest.get("schema") != "mltok.stage4_panel.v1" or manifest.get("scorer") != SCORER
            or manifest.get("scorer_sha256") != scorer_sha() or manifest.get("panel_sha256") != sha(data)):
        raise ValueError("Frozen panel or scorer identity differs")
    panel = [json.loads(line) for line in data.split(b"\n") if line]
    if (not panel or len(panel) != manifest["documents"]
            or dict(Counter(row["src"] for row in panel)) != manifest["sources"]
            or len({row["canonical_sha256"] for row in panel}) != len(panel)
            or any(canonical_sha(row["text"]) != row["canonical_sha256"]
                   or len(NORMALIZE(row["text"]).split()) != row["words"] for row in panel)):
        raise ValueError("Frozen panel document inventory differs")
    return manifest, panel


def score_doc(backend, reloaded, text, survivors):
    encoded = backend.encode_offsets(text)
    canonical = NORMALIZE(text)
    decoded = backend.decode(encoded.ids)
    cut_positions = {start for start, end in encoded.offsets if start < end}
    sites = legacy_sites = legacy_cuts = cuts = pos = 0
    for unit in UNITIZERS["akshara"](canonical):
        if contains_malayalam(unit):
            inner = range(pos + 1, pos + len(unit))
            count = sum(i in cut_positions for i in inner)
            sites += len(inner)
            cuts += count
            if is_legacy_zwj(unit):
                legacy_sites += len(inner)
                legacy_cuts += count
        pos += len(unit)
    allowed = all(0 <= token < len(backend._pieces) for token in encoded.ids)
    literal_only = set(encoded.ids).isdisjoint(backend.special_ids.values())
    return {"ids": len(encoded.ids), "sites": sites, "cuts": cuts, "legacy_sites": legacy_sites,
            "legacy_cuts": legacy_cuts,
            "canonical_ok": decoded == canonical and encoded.text == canonical and allowed and literal_only,
            "original_equal": decoded == text, "reload_ok": encoded.ids == reloaded.encode_offsets(text).ids,
            "usage": dict(Counter(token for token in encoded.tokens if token in survivors))}


def bootstrap(documents, *, draws=DRAWS):
    grouped = {}
    total_by_source = {}
    for row in documents:
        a, b = row["baseline"], row["candidate"]
        if a["sites"] != b["sites"]:
            raise ValueError("Paired akshara denominators differ")
        values = np.array([a["sites"], b["cuts"] - a["cuts"], a["ids"], b["ids"]], dtype=np.int64)
        key = row["group"]
        source, counts = grouped.setdefault(key, (row["src"], np.zeros(4, dtype=np.int64)))
        if source != row["src"]:
            raise ValueError("Duplicate group crosses bootstrap source strata")
        counts += values
    strata = {}
    for source, values in grouped.values():
        strata.setdefault(source, []).append(values)
    for source, values in strata.items():
        if len(values) < 2:
            raise ValueError("Need at least two independent groups per source")
        total_by_source[source] = np.array(values).sum(axis=0)
    total = sum(total_by_source.values())
    if total[0] == 0 or any(values[2] == 0 for values in total_by_source.values()):
        raise ValueError("Evaluation requires positive orthographic and token denominators")
    rng = np.random.default_rng(SEED)
    samples = np.zeros((draws, 4), dtype=np.int64)
    for source in sorted(strata):
        matrix = np.array(strata[source])
        size = len(matrix)
        # Bound temporary arrays for large panels.
        batch = max(1, min(128, 200_000 // size))
        for start in range(0, draws, batch):
            end = min(draws, start + batch)
            choices = rng.integers(size, size=(end - start, size))
            samples[start:end] += matrix[choices].sum(axis=1)
    if np.any(samples[:, 0] == 0) or np.any(samples[:, 2] == 0):
        raise ValueError("Bootstrap has undefined ratios. Expand independent panel coverage.")
    return {"cut_delta_per_1000": float(1000 * total[1] / total[0]),
            "cut_delta_ci95": np.quantile(1000 * samples[:, 1] / samples[:, 0], [.025, .975]).tolist(),
            "id_ratio": float(total[3] / total[2]),
            "id_ratio_ci95": np.quantile(samples[:, 3] / samples[:, 2], [.025, .975]).tolist(),
            "source_id_ratios": {source: float(v[3] / v[2]) for source, v in total_by_source.items()},
            "bootstrap_draws": draws, "bootstrap_seed": SEED, "independent_groups": len(grouped)}


def gates(estimates, correctness, identity):
    return {"orthography": estimates["cut_delta_per_1000"] <= -.20 and estimates["cut_delta_ci95"][1] < 0,
            "compression_fertility": estimates["id_ratio_ci95"][1] <= 1.002
            and all(value <= 1.01 for value in estimates["source_id_ratios"].values()),
            "hard_correctness": correctness, "experimental_identity": identity}


def evaluate(panel_manifest, baseline_artifact, candidate_artifact, fidelity_fixtures):
    from scripts.run_stage4_ablation import verify_fit

    panel_identity, panel = load_panel(panel_manifest)
    try:
        fit = verify_fit(candidate_artifact, baseline_artifact, panel_manifest, panel_identity)
    except (ValueError, KeyError, TypeError, OSError) as error:
        return {"schema": "mltok.stage4_gate.v1", "panel_sha256": panel_identity["panel_sha256"],
                "gate_results": {"orthography": None, "compression_fertility": None,
                                 "hard_correctness": None, "experimental_identity": False},
                "overall_pass": False, "identity_error": str(error)}
    baseline, candidate = map(load_mingram_backend, (baseline_artifact, candidate_artifact))
    baseline_reload, candidate_reload = map(load_mingram_backend, (baseline_artifact, candidate_artifact))
    augmentation = read_json(candidate_artifact / RECEIPT)
    selected = [row["unit"] for row in augmentation["selected_units"]]
    survivors = set(selected) & set(candidate.artifact["scores"])
    identity_ok = (fit["seed_limit"] == augmentation["limit"] == 64
                   and augmentation["selected_units_sha256"] == selected_digest(augmentation["selected_units"])
                   and len(set(selected)) == len(selected) == augmentation["injected_count"] <= 64
                   and augmentation["surviving_units"] == [unit for unit in selected if unit in survivors]
                   and augmentation["surviving_final_vocab_count"] == len(survivors))
    documents = [{**{key: row[key] for key in ("canonical_sha256", "src", "words", "group")},
                  "baseline": score_doc(baseline, baseline_reload, row["text"], ()),
                  "candidate": score_doc(candidate, candidate_reload, row["text"], survivors)} for row in panel]
    fixture_bytes = fidelity_fixtures.read_bytes()
    if sha(fixture_bytes.replace(b"\r\n", b"\n")) != "515f9c0730591f45d02930ab77cab693dedc9c13bcb229b73c121f1499227229":
        raise ValueError("Fidelity fixtures do not match the pinned baseline audit cases")
    fixtures = json.loads(fixture_bytes)["cases"]
    if not fixtures:
        raise ValueError("Fidelity fixtures are empty")
    fixture_scores = [{"index": index, "baseline": score_doc(baseline, baseline_reload, row["text"], ()),
                       "candidate": score_doc(candidate, candidate_reload, row["text"], ())}
                      for index, row in enumerate(fixtures)]
    both = documents + fixture_scores
    checks = {"occupancy": all(be.vocab_size == len(be._pieces) == 48000 for be in (baseline, candidate)),
              "reserved_and_fallback": (baseline.special_ids == candidate.special_ids == fit["special_ids"]
                                         and baseline.fallback_ids == candidate.fallback_ids
                                         and baseline._uniform_prefix == candidate._uniform_prefix),
              "canonical_reconstruction": all(row[arm]["canonical_ok"] for row in both for arm in ("baseline", "candidate")),
              "reload_parity": all(row[arm]["reload_ok"] for row in both for arm in ("baseline", "candidate"))}
    estimates = bootstrap(documents)
    results = gates(estimates, all(checks.values()), identity_ok)
    words = sum(row["words"] for row in documents)
    summary = {}
    for arm in ("baseline", "candidate"):
        totals = {key: sum(row[arm][key] for row in documents)
                  for key in ("ids", "sites", "cuts", "legacy_sites", "legacy_cuts", "canonical_ok", "original_equal")}
        summary[arm] = {**totals, "words": words, "pooled_fertility": totals["ids"] / words,
                        "cuts_per_1000": 1000 * totals["cuts"] / totals["sites"]}
    usage = Counter()
    for row in documents:
        usage.update(row["candidate"]["usage"])
    return {"schema": "mltok.stage4_gate.v1", "panel_sha256": panel_identity["panel_sha256"],
            "fidelity_fixtures_sha256": sha(fixture_bytes), "gate_results": results,
            "overall_pass": all(results.values()), "correctness": checks, "estimates": estimates,
            "summary": summary, "injected_units": len(selected), "surviving_units": len(survivors),
            "injected_units_used": len(usage), "surviving_units_used": len(usage),
            "surviving_unit_token_occurrences": dict(usage), "documents": documents, "fixtures": fixture_scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-panel")
    for name in ("clean", "flores", "duplicate-groups", "out"):
        freeze.add_argument("--" + name, type=Path, required=True)
    for name in ("exclude-jsonl", "exclude-hashes", "sealed-hashes"):
        freeze.add_argument("--" + name, type=Path, action="append", default=[])
    score = commands.add_parser("evaluate")
    for name in ("panel-manifest", "baseline-artifact", "candidate-artifact", "fidelity-fixtures", "out"):
        score.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze-panel":
        result = freeze_panel(args.clean, args.flores, args.exclude_jsonl, args.exclude_hashes,
                              args.sealed_hashes, args.duplicate_groups, args.out)
        print(f"Frozen {result['documents']} documents, SHA-256 {result['panel_sha256']}")
    else:
        result = evaluate(args.panel_manifest, args.baseline_artifact, args.candidate_artifact, args.fidelity_fixtures)
        write_new(args.out, json_bytes(result))
        print(json.dumps({"overall_pass": result["overall_pass"], **result["gate_results"]}))
        return 0 if result["overall_pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
