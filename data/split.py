"""Stable train/validation split by hash of the document id."""
import hashlib

VAL_BUCKETS = 100
BUCKETS = 10_000  # 100 / 10_000 = 1%


def bucket(doc_id: str) -> int:
    digest = hashlib.sha256(doc_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % BUCKETS


def is_val(doc_id: str) -> bool:
    return bucket(doc_id) < VAL_BUCKETS
