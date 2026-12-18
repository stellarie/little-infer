"""Verify the token slice. Exit 0 on pass, 1 on any failure.

Run: uv run --project data python data/check.py
"""
import hashlib
import json
import sys

import numpy as np

from common import TOKENIZER_JSON, TOKENS, VOCAB_SIZE, timed
from split import is_val

MIN_TRAIN_TOKENS = 600_000_000
EOS = 1
CHUNK = 1 << 26  # tokens per scan chunk (128 MiB of uint16)


def scan_bin(path, failures: list[str], name: str) -> tuple[int, int]:
    """Return (token count, eos count). Fail if any id is >= VOCAB_SIZE."""
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    top = 0
    eos = 0
    for start in range(0, len(arr), CHUNK):
        chunk = arr[start : start + CHUNK]
        top = max(top, int(chunk.max()))
        eos += int(np.count_nonzero(chunk == EOS))
    if len(arr) and top >= VOCAB_SIZE:
        failures.append(f"{name}: max id {top} >= vocab {VOCAB_SIZE}")
    print(f"{name}: tokens={len(arr)} max_id={top} eos={eos}")
    return len(arr), eos


def read_ids(path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def run() -> list[str]:
    failures: list[str] = []
    need = ["train.bin", "val.bin", "meta.json", "train_ids.txt", "val_ids.txt"]
    for n in need:
        if not (TOKENS / n).is_file():
            failures.append(f"missing file: data/tokens/{n}")
    if not TOKENIZER_JSON.is_file():
        failures.append(f"missing file: {TOKENIZER_JSON}")
    if failures:
        return failures

    meta = json.loads((TOKENS / "meta.json").read_text())

    sha = hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest()
    if sha != meta["tokenizer_sha256"]:
        failures.append("tokenizer.json sha256 differs from meta.json")

    for side in ("train", "val"):
        size = (TOKENS / f"{side}.bin").stat().st_size
        if size != meta[f"{side}_bin_bytes"]:
            failures.append(f"{side}.bin size {size} != meta {meta[f'{side}_bin_bytes']}")
        if size != 2 * meta[f"{side}_tokens"]:
            failures.append(f"{side}.bin size {size} != 2 * meta tokens {meta[f'{side}_tokens']}")

    counts = {}
    eos_counts = {}
    stray = meta.get("stray_special_tokens_in_text", 0)
    for side in ("train", "val"):
        n_tok, n_eos = scan_bin(TOKENS / f"{side}.bin", failures, side)
        counts[side] = n_tok
        eos_counts[side] = n_eos
        if n_tok != meta[f"{side}_tokens"]:
            failures.append(f"{side}: token count {n_tok} != meta {meta[f'{side}_tokens']}")
        docs = meta[f"{side}_docs"]
        if not (docs <= n_eos <= docs + stray):
            failures.append(f"{side}: eos count {n_eos} outside [{docs}, {docs + stray}]")
    total_docs = meta["train_docs"] + meta["val_docs"]
    total_eos = eos_counts["train"] + eos_counts["val"]
    if not (total_docs <= total_eos <= total_docs + stray):
        failures.append(
            f"total eos count {total_eos} outside [{total_docs}, {total_docs + stray}]"
        )

    train_ids = read_ids(TOKENS / "train_ids.txt")
    val_ids = read_ids(TOKENS / "val_ids.txt")
    if len(train_ids) != meta["train_docs"] or len(val_ids) != meta["val_docs"]:
        failures.append("id list length differs from meta doc counts")
    train_set, val_set = set(train_ids), set(val_ids)
    overlap = train_set & val_set
    if overlap:
        failures.append(f"{len(overlap)} ids appear in both train and val")
    wrong_train = sum(1 for i in train_set if is_val(i))
    wrong_val = sum(1 for i in val_set if not is_val(i))
    if wrong_train or wrong_val:
        failures.append(f"split rule violated: {wrong_train} train ids, {wrong_val} val ids")
    dup = (len(train_ids) - len(train_set)) + (len(val_ids) - len(val_set))
    print(
        f"ids: train={len(train_ids)} val={len(val_ids)} overlap={len(overlap)} "
        f"duplicate_ids={dup} val_share={len(val_ids) / (len(train_ids) + len(val_ids)):.4%}"
    )

    if counts["train"] < MIN_TRAIN_TOKENS:
        short = MIN_TRAIN_TOKENS - counts["train"]
        failures.append(f"train tokens {counts['train']} < {MIN_TRAIN_TOKENS} (short by {short})")
    return failures


def main() -> int:
    with timed("check"):
        failures = run()
    if failures:
        print("FAIL")
        for f in failures:
            print(" -", f)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
