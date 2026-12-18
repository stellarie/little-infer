"""Download the four chat datasets and write the chat token files.

Rows are 512 tokens wide, little-endian uint16 ids, with a uint8 loss mask on
the assistant spans:

    data/tokens/chat/train_ids.bin  train_mask.bin  val_ids.bin  val_mask.bin
    data/tokens/chat/meta.json

Under ``LITTLE_CORPUS=name`` the files go to ``data/tokens/name/chat/`` and the
chat tokenizer is ``tokenizer/name/tokenizer-chat.json``.

Sources are smol-smoltalk, everyday-conversations-llama3.1-2k, no_robots, and
databricks-dolly-15k. All four are ungated. The data stays local. The trainer
permutes rows itself, so each dataset lands in the chat set in proportion to the
conversations it keeps and no file-order mix is needed.

    uv run --project data python data/chat_prep.py --download-only
    uv run --project data python data/chat_prep.py
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import numpy as np  # noqa: E402

import chatformat as fmt  # noqa: E402

DATA = Path(__file__).resolve().parent


def _data_common():
    """data/common.py by path, because ``common`` here is train/common.py."""
    spec = importlib.util.spec_from_file_location("data_common", DATA / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RAW = DATA / "raw" / "chat"
OUT = _data_common().TOKENS / "chat"
CTX = 512
BUDGET = 480
WRITE_BUFFER_ROWS = 4096
SEED = 20261021
DOLLY_VAL_FRAC = 0.02

DATASETS = {
    "smoltalk": {"repo": "HuggingFaceTB/smol-smoltalk",
                 "patterns": ["data/train-*", "data/test-*"]},
    "everyday": {"repo": "HuggingFaceTB/everyday-conversations-llama3.1-2k",
                 "patterns": ["data/train_sft-*", "data/test_sft-*"]},
    "no_robots": {"repo": "HuggingFaceH4/no_robots",
                  "patterns": ["data/train_sft-*", "data/test_sft-*"]},
    "dolly": {"repo": "databricks/databricks-dolly-15k",
              "patterns": ["databricks-dolly-15k.jsonl"]},
}
ORDER = ("smoltalk", "everyday", "no_robots", "dolly")
COUNTERS = ("raw_rows", "no_conversation", "not_alternating", "empty_turn",
            "kept_after_convert", "truncated", "first_pair_too_long",
            "kept_after_token_filter", "duplicate_first_user", "kept", "pairs",
            "template_tokens", "assistant_tokens")


def download(name: str) -> Path:
    from huggingface_hub import snapshot_download
    spec = DATASETS[name]
    dst = RAW / name
    dst.mkdir(parents=True, exist_ok=True)
    snapshot_download(spec["repo"], repo_type="dataset", local_dir=dst,
                      allow_patterns=spec["patterns"])
    return dst


def files(directory: Path, split: str) -> list:
    """Data files of one split in name order. Dolly has no split in its names."""
    found = sorted(p for p in directory.rglob("*")
                   if p.is_file() and p.suffix in (".parquet", ".jsonl"))
    if split == "all":
        return found
    token = "train" if split == "train" else "test"
    return [p for p in found if token in p.name]


def dolly_messages(row: dict) -> list:
    """Dolly has no messages column: context joins the instruction and the reply."""
    instruction = (row.get("instruction") or "").strip()
    context = (row.get("context") or "").strip()
    user = f"{context}\n\n{instruction}" if context else instruction
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": row.get("response") or ""}]


def iter_messages(name: str, split: str):
    """Yield one raw message list per row of one split.

    Dolly has no split, so its split is decided by a stable hash of the row.
    """
    directory = RAW / name
    if name == "dolly":
        for path in files(directory, "all"):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                messages = dolly_messages(row)
                in_val = stable_frac(json.dumps(messages, ensure_ascii=False)) < DOLLY_VAL_FRAC
                if in_val == (split == "val"):
                    yield messages
        return
    import pyarrow.parquet as pq
    for path in files(directory, split):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
            for row in batch.to_pylist():
                yield row["messages"] or []


def to_turns(messages):
    """Turn a message list into (user, assistant) pairs, or a reason string.

    System rows are dropped. The remaining rows must alternate and start with a
    user row. A trailing user row with no reply carries no target and is dropped.
    """
    msg = [m for m in messages if (m.get("role") or "") in ("user", "assistant")]
    if not msg:
        return None, "no_conversation"
    for i, m in enumerate(msg):
        if m["role"] != ("user" if i % 2 == 0 else "assistant"):
            return None, "not_alternating"
    if len(msg) % 2:
        msg = msg[:-1]
    turns = []
    for user, assistant in zip(msg[0::2], msg[1::2]):
        u = fmt.message_text(user)
        a = fmt.message_text(assistant)
        if not u or not a:
            return None, "empty_turn"
        turns.append((u, a))
    return (turns, None) if turns else (None, "no_conversation")


def stable_frac(text: str) -> float:
    """A stable fraction in [0, 1) for one row, so the dolly split never moves."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def fit_conversation(tok, turns, budget: int):
    """Encode turns once, keeping the longest prefix that fits in ``budget`` tokens."""
    ids, mask = [], []
    kept_pairs = 0
    for user, assistant in turns:
        if assistant is None:
            continue
        u, a = fmt.encode(tok, user), fmt.encode(tok, assistant)
        cost = len(u) + len(a) + 4
        if len(ids) + cost > budget:
            break
        ids += [fmt.USER_ID, *u, fmt.END_ID, fmt.ASSISTANT_ID, *a, fmt.END_ID]
        mask += [0] * (len(u) + 3) + [1] * (len(a) + 1)
        kept_pairs += 1
    return ids, mask, kept_pairs


def prep_split(tok, split: str, seen_first_user: set, counts: dict, ids_file, mask_file,
               buffer_rows: int = WRITE_BUFFER_ROWS):
    """Filter one split and stream padded rows to the two output files."""
    written = 0
    ids_buf, mask_buf = [], []

    def flush():
        if not ids_buf:
            return
        ids_file.write(np.asarray(ids_buf, dtype="<u2").tobytes())
        mask_file.write(np.asarray(mask_buf, dtype="u1").tobytes())
        ids_buf.clear()
        mask_buf.clear()

    for name in ORDER:
        c = counts.setdefault(name, {k: 0 for k in COUNTERS})
        for messages in iter_messages(name, split):
            c["raw_rows"] += 1
            turns, reason = to_turns(messages)
            if reason:
                c[reason] += 1
                continue
            c["kept_after_convert"] += 1
            conv_ids, conv_mask, kept_pairs = fit_conversation(tok, turns, BUDGET)
            if kept_pairs < len(turns):
                c["truncated"] += 1
            if kept_pairs == 0:
                c["first_pair_too_long"] += 1
                continue
            c["kept_after_token_filter"] += 1
            first = turns[0][0]
            if first in seen_first_user:
                c["duplicate_first_user"] += 1
                continue
            seen_first_user.add(first)
            ids, mask = fmt.pad(conv_ids, conv_mask, CTX)
            ids_buf.append(ids)
            mask_buf.append(mask)
            if len(ids_buf) >= buffer_rows:
                flush()
            c["kept"] += 1
            c["pairs"] += kept_pairs
            c["template_tokens"] += len(conv_ids)
            c["assistant_tokens"] += sum(conv_mask)
            written += 1
    flush()
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()
    for name in ORDER:
        dst = download(name)
        print(name, "->", dst, "files", [p.name for p in files(dst, "all")], flush=True)
    if args.download_only:
        return

    tok = fmt.load_tokenizer(True)
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = {"train": {}, "val": {}}
    written = {}
    handles = {}
    try:
        for split in ("train", "val"):
            for key in ("ids", "mask"):
                handles[split, key] = open(OUT / f"{split}_{key}.bin", "wb")
        for split in ("train", "val"):
            written[split] = prep_split(tok, split, seen, counts[split],
                                        handles[split, "ids"], handles[split, "mask"])
    finally:
        for f in handles.values():
            f.close()

    def total(split, key):
        return sum(c.get(key, 0) for c in counts[split].values())

    meta = {
        "datasets": list(ORDER),
        "repos": {n: DATASETS[n]["repo"] for n in ORDER},
        "filter_order": [
            "drop rows with no user and assistant turns",
            "drop rows whose turns do not alternate from a user turn",
            "drop rows with an empty turn",
            f"truncate to the most whole turn pairs that fit {BUDGET} template tokens",
            f"drop rows whose first turn pair exceeds {BUDGET} tokens",
            "drop an exact-duplicate first user turn, keeping the first",
        ],
        "counters": list(COUNTERS),
        "train_counts": counts["train"],
        "val_counts": counts["val"],
        "train_rows": written["train"],
        "val_rows": written["val"],
        "train_template_tokens": total("train", "template_tokens"),
        "train_assistant_tokens": total("train", "assistant_tokens"),
        "train_pairs": total("train", "pairs"),
        "val_template_tokens": total("val", "template_tokens"),
        "val_assistant_tokens": total("val", "assistant_tokens"),
        "row_width": CTX,
        "token_budget": BUDGET,
        "dolly_val_fraction": DOLLY_VAL_FRAC,
        "seed": SEED,
        "tokenizer": str(fmt.TOKENIZER_CHAT_JSON),
        "tokenizer_sha256": hashlib.sha256(fmt.TOKENIZER_CHAT_JSON.read_bytes()).hexdigest(),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    keys = ("train_rows", "val_rows", "train_template_tokens", "train_assistant_tokens",
            "train_pairs", "val_template_tokens")
    print(json.dumps({k: meta[k] for k in keys}, indent=2), flush=True)
    for split in ("train", "val"):
        for name in ORDER:
            print(split, name, json.dumps(counts[split][name]), flush=True)


if __name__ == "__main__":
    main()
