"""Versioned akshara boundary audit using the native orthographic unitizer."""
from mltok.contracts import Metric
from mltok.lib.orthographic_units import UNITIZERS
from mltok.registry import register


def orthographic_starts(text):
    pos = 0
    starts = {0}
    for unit in UNITIZERS["akshara"](text):
        pos += len(unit)
        starts.add(pos)
    if pos != len(text):
        raise ValueError("Orthographic unitizer did not cover the input")
    return starts


@register("metric", "akshara_offsets_v2")
class AksharaOffsetsV2(Metric):
    """Count distinct token cuts inside reference units containing Malayalam."""

    def compute(self, backend, docs):
        if not callable(getattr(backend, "encode_offsets", None)):
            return {"akshara_v2_available": False}
        documents = sites = cuts = 0
        for text, _source in docs:
            encoded = backend.encode_offsets(text)
            surface = encoded.text
            starts = sorted(orthographic_starts(surface))
            internal = set()
            for left, right in zip(starts, starts[1:]):
                if any("\u0d00" <= ch <= "\u0d7f" for ch in surface[left:right]):
                    internal.update(range(left + 1, right))
            token_starts = {start for start, end in encoded.offsets if start < end}
            documents += 1
            sites += len(internal)
            cuts += len(token_starts & internal)
        return {"akshara_v2_available": True, "akshara_v2_documents": documents,
                "akshara_v2_internal_sites": sites, "akshara_v2_distinct_cuts": cuts,
                "akshara_v2_cuts_per_1000_internal_sites": 1000 * cuts / sites if sites else 0.0}
