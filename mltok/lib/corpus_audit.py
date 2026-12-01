"""Content identities and realized canonical-byte checks for clean generations."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from .io import open_text


def decontamination_content(filters):
    """Hash each required source and record absence of configured optional sources."""
    records = []
    for spec in filters:
        if not isinstance(spec, dict) or spec.get("type") != "decontaminate":
            continue
        for kind in ("paths", "optional_paths"):
            paths = spec.get(kind) or []
            if isinstance(paths, str):
                paths = [paths]
            for value in paths:
                path = Path(value)
                try:
                    with path.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                except FileNotFoundError:
                    if kind != "optional_paths":
                        raise
                    digest = None
                records.append({"path": str(path), "optional": kind == "optional_paths", "sha256": digest})
    return records


def canonical_train_rows(paths, normalize):
    for path in paths:
        with open_text(path) as stream:
            for line in stream:
                row = json.loads(line)
                if (not isinstance(row, dict) or not isinstance(row.get("src"), str)
                        or not row["src"] or not isinstance(row.get("text"), str) or not row["text"]):
                    raise ValueError(f"Invalid cleaned document in {path}")
                yield normalize(row["text"]).encode("utf-8"), row["src"]


def canonical_source_bytes(paths, normalize):
    totals = Counter()
    for canonical, source in canonical_train_rows(paths, normalize):
        totals[source] += len(canonical)
    return dict(totals)


def validate_realized_quotas(totals, cap, weights, minimum_fill):
    """Use absolute target bytes for both the whole corpus and each source."""
    if (type(minimum_fill) not in (int, float) or not 0 < minimum_fill <= 1
            or cap <= 0 or not weights
            or any(type(weight) not in (int, float) or not 0 < weight < math.inf for weight in weights.values())):
        raise ValueError("Realized quotas require a positive byte cap, source weights, and min_train_fill in (0, 1]")
    total = sum(totals.values())
    if not math.ceil(cap * minimum_fill) <= total <= cap:
        raise ValueError(f"Realized canonical training bytes {total} violate target {cap} at fill {minimum_fill}")
    if set(totals) != set(weights):
        raise ValueError("Realized training sources differ from configured byte quotas")
    weight_sum = sum(weights.values())
    for source, weight in weights.items():
        quota = int(weight / weight_sum * cap)
        if not math.ceil(quota * minimum_fill) <= totals[source] <= quota:
            raise ValueError(f"Realized canonical byte quota for {source}: {totals[source]} versus target {quota}")
