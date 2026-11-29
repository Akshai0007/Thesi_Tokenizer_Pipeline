"""Strict held-out text loading shared by cleaning and evaluation."""
import gzip
import hashlib
import json
from pathlib import Path

FLORES_RECEIPT = Path(__file__).resolve().parents[2] / "experiments/mom_bpe/flores200_heldout_receipt_v1.json"


def iter_heldout_texts(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    is_jsonl = path.name.endswith((".jsonl", ".jsonl.gz"))
    with opener(path, "rb") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.decode("utf-8", errors="strict").strip()
            if not line:
                continue
            if is_jsonl:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in held-out file {path} line {line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Held-out JSONL row {line_no} in {path} must be a JSON object")
                if "text" not in obj or not isinstance(obj["text"], str):
                    raise ValueError(f"Held-out JSONL row {line_no} in {path} must contain string field 'text'")
                text = obj["text"]
                if not text.strip():
                    raise ValueError(f"Held-out JSONL row {line_no} in {path} has empty 'text'")
            else:
                text = line
            yield text


def receipt_identity(receipt_path, paths, receipt):
    digest = hashlib.sha256(Path(receipt_path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    raw = {receipt[key] for key in ("file_lf_sha256", "file_crlf_sha256") if key in receipt}
    if raw:
        if len(paths) != 1 or hashlib.sha256(Path(paths[0]).read_bytes()).hexdigest() not in raw:
            raise ValueError("Held-out file does not match the pinned exact SHA-256")
    return {
        "receipt_sha256": digest,
        "canonical_sha256": receipt["expected_canonical_sha256"],
        "canonical_bytes": receipt["expected_canonical_bytes"],
        "documents": receipt["expected_docs"],
    }
