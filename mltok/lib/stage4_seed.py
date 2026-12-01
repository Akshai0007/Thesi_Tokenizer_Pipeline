"""Training-only bare akshara augmentation for the MinGram seed."""
import hashlib
import json
from collections import Counter

from .orthographic_units import UNITIZERS
from .unicode_ml import VIRAMA, ZWJ
from .uniform_prefix import SP

RECEIPT = "stage4_seed_augmentation.json"
LEGACY = frozenset(base + VIRAMA + ZWJ for base in "ണനരലളക")


def is_legacy_zwj(unit):
    return any(sequence in unit for sequence in LEGACY)


def contains_malayalam(unit):
    return any("\u0d00" <= ch <= "\u0d7f" for ch in unit)


def selected_digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_augmented_state(stage, payload, *, seed_budget, forced, limit):
    from .mingram_checkpoint import validate_mingram_state

    if stage in ("unigram_em_init", "unigram_prune_round", "unigram_final"):
        augmentation = payload["stage4_seed"]
        rows = augmentation["selected_units"]
        units = [row["unit"] for row in rows]
        seed = payload["seed_vocabulary"]
        if (augmentation["limit"] != limit or len(units) > limit or len(seed) > seed_budget
                or set(seed).intersection(units) or augmentation["injected_count"] != len(units)
                or augmentation["selected_units_sha256"] != selected_digest(rows)):
            raise ValueError("Invalid Stage 4 seed augmentation state")
        payload = {**payload, "seed_vocabulary": seed + units}
        seed_budget += limit
    validate_mingram_state(stage, payload, seed_budget=seed_budget, forced=forced)


def select_bare_aksharas(counts, seed_vocabulary, limit):
    seeded = set(seed_vocabulary)
    total, medial, types = Counter(), Counter(), Counter()
    for domain, frequency in counts.items():
        if not contains_malayalam(domain):
            continue
        previous_malayalam = False
        seen = set()
        for unit in UNITIZERS["akshara"](domain):
            malayalam = contains_malayalam(unit)
            if malayalam and len(unit) > 1 and not unit.startswith(SP) and unit not in seeded:
                total[unit] += frequency
                if previous_malayalam:
                    medial[unit] += frequency
                seen.add(unit)
            previous_malayalam = malayalam
        types.update(seen)
    eligible = [unit for unit in types if types[unit] >= 2]
    units = sorted(eligible, key=lambda unit: (-medial[unit], -total[unit], unit.encode()))[:limit]
    rows = [{"unit": unit, "codepoints": [f"U+{ord(ch):04X}" for ch in unit],
             "non_initial_intra_domain_occ": medial[unit], "total_occ": total[unit],
             "distinct_types": types[unit], "is_legacy_zwj": is_legacy_zwj(unit)}
            for unit in units]
    return {"limit": limit, "eligible_count": len(eligible), "injected_count": len(rows),
            "selected_units_sha256": selected_digest(rows), "selected_units": rows}
