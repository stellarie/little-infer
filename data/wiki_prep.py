"""Download Simple Wikipedia, clean it, and write uint16 token files.

Out:
    data/tokens/wiki/train.bin  val.bin  meta.json

Rows are flat uint16 ids with eos (1) after each article, so the trainer packs
articles back to back and no mask crosses an article. The dataset `data/`
config already removes the four trailing sections (References, Related pages,
Other websites, Further reading). Table and link markup stays in some articles,
so the cleaner drops markup lines and records how many it dropped.

    uv run --project data python data/wiki_prep.py --download-only
    uv run --project data python data/wiki_prep.py
    uv run --project data python data/wiki_prep.py --limit 500
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from common import TOKENS, TOKENIZER_JSON, VOCAB_SIZE
from tokenize_shards import EOS, encode_docs

REPO = "pszemraj/simple_wikipedia_LM"
RAW = Path(__file__).resolve().parent / "raw" / "wiki"
OUT = TOKENS / "wiki"
SPLITS = {"train": "train", "val": "validation"}
MIN_WORDS = 50
CHUNK = 2048
COUNTERS = ("rows", "markup_lines", "refs", "comments", "links", "empty",
            "under_50_words", "duplicate", "kept", "tokens")

# A line that starts like this is wiki markup, not prose.
LINE_PREFIXES = ("|", "!", "{{", "}}", "{", "}", "[[", "]]", "==", "*", "#",
                 "Category:", "<ref", "<gallery", "<table", "<div", "<span",
                 "<!--")
REF_RE = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
LINK_RE = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]")
SPACE_RE = re.compile(r"[ \t\u00a0]+")


def download() -> Path:
    from huggingface_hub import snapshot_download
    RAW.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, repo_type="dataset", local_dir=RAW,
                      allow_patterns=["data/*.parquet"])
    return RAW


def data_files(split: str) -> list:
    pattern = SPLITS[split]
    return sorted(p for p in (RAW / "data").glob(f"{pattern}-*.parquet") if p.is_file())


def clean_article(text: str) -> tuple:
    """Return the cleaned article and per-tag counts of what was removed."""
    counts = {"markup_lines": 0, "refs": 0, "comments": 0, "links": 0}
    body = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    body, counts["comments"] = COMMENT_RE.subn(" ", body)
    body, counts["refs"] = REF_RE.subn(" ", body)
    body, counts["links"] = LINK_RE.subn(r"\1", body)
    kept = []
    for line in body.split("\n"):
        line = SPACE_RE.sub(" ", line).strip()
        if not line:
            continue
        if line.startswith(LINE_PREFIXES):
            counts["markup_lines"] += 1
            continue
        kept.append(line)
    return "\n".join(kept), counts


def text_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def keep(cleaned: str, seen: set, counts: dict) -> bool:
    """Apply the word filter and the exact-duplicate filter, counting each drop."""
    words = len(cleaned.split())
    if not words:
        counts["empty"] += 1
        return False
    if words < MIN_WORDS:
        counts["under_50_words"] += 1
        return False
    digest = text_hash(cleaned)
    if digest in seen:
        counts["duplicate"] += 1
        return False
    seen.add(digest)
    counts["kept"] += 1
    return True


def append_docs(tok: Tokenizer, texts: list, f) -> int:
    """Write texts as uint16 ids with eos after each. Returns the token count."""
    arr = encode_docs(tok, texts)
    f.write(arr.tobytes())
    return len(arr)


def write_split(tok: Tokenizer, split: str, seen: set, limit: int = 0) -> dict:
    """Clean and tokenize one split into <split>.bin and return its counts."""
    counts = {k: 0 for k in COUNTERS}
    path = data_files(split)
    if not path:
        raise SystemExit(f"no parquet files for split {split} under {RAW}")
    tmp = OUT / f"{split}.tmp"
    buf = []
    t0 = time.perf_counter()
    with open(tmp, "wb") as f:
        def flush() -> None:
            if not buf:
                return
            counts["tokens"] += append_docs(tok, buf, f)
            buf.clear()

        for p in path:
            for batch in pq.ParquetFile(p).iter_batches(batch_size=8192, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    counts["rows"] += 1
                    cleaned, c = clean_article(text)
                    for k, v in c.items():
                        counts[k] += v
                    if keep(cleaned, seen, counts):
                        buf.append(cleaned)
                        if len(buf) >= CHUNK:
                            flush()
                    if limit and counts["rows"] >= limit:
                        break
                if limit and counts["rows"] >= limit:
                    break
            if limit and counts["rows"] >= limit:
                break
        flush()
    tmp.replace(OUT / f"{split}.bin")
    counts["seconds"] = round(time.perf_counter() - t0, 1)
    print(split, json.dumps(counts), flush=True)
    return counts


def dataset_revision(repo: str = REPO) -> str:
    """Return the Hub commit sha for ``repo``, or ``'unknown'`` when offline."""
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(repo).sha
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many rows per split, for a smoke run")
    args = ap.parse_args()
    if not data_files("train"):
        download()
    if args.download_only:
        print("downloaded", RAW, [p.name for p in data_files("train")], flush=True)
        return

    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    assert tok.get_vocab_size() == VOCAB_SIZE
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = {split: write_split(tok, split, seen, args.limit) for split in SPLITS}

    meta = {
        "dataset": REPO,
        "config": "data (cleaned)",
        "revision": dataset_revision(REPO),
        "dtype": "uint16",
        "vocab_size": VOCAB_SIZE,
        "special_ids": {"bos": 0, "eos": 1, "pad": 2},
        "doc_separator": "eos after each article",
        "filters": [
            f"drop articles under {MIN_WORDS} words after cleaning",
            "drop exact-duplicate cleaned articles across both splits",
            "drop lines that start with wiki markup (tables, links, headings)",
            "remove inline <ref> tags and comments, unwrap [[link|label]]",
        ],
        "test_split": "not used",
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest(),
        "limit": args.limit,
        "splits": counts,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: {"rows": v["rows"], "kept": v["kept"], "tokens": v["tokens"]}
                      for k, v in counts.items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
