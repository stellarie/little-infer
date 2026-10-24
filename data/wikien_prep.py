"""Download English Wikipedia, train a tokenizer, and write uint16 token files.

Source: simple-pretraining/wikipedia_chunked at a pinned revision. Each row is
one paragraph chunk (id, chunk_id, text). The script rebuilds each article by
sorting its rows on chunk_id and joining them with a newline.

Out (under LITTLE_CORPUS=wikien):
    tokenizer/wikien/tokenizer.json
    data/tokens/wikien/train.bin  val.bin  meta.json

The script refuses to run for any other corpus, so legacy files stay safe.
It assumes the rows of one article are adjacent, as in the source shards.
A shard boundary inside an article is joined when the next file starts with
the same id. Non-adjacent shards leave at most one fragment at each edge.

    LITTLE_CORPUS=wikien uv run --project data python data/wikien_prep.py --download-only --shards 2
    LITTLE_CORPUS=wikien uv run --project data python data/wikien_prep.py --train-tokenizer
    LITTLE_CORPUS=wikien uv run --project data python data/wikien_prep.py
    LITTLE_CORPUS=wikien uv run --project data python data/wikien_prep.py --limit 20000
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from common import CORPUS, RAW, ROOT, SPECIALS, TOKENIZER_JSON, TOKENS, VOCAB_SIZE
from split import BUCKETS, VAL_BUCKETS, is_val
from tokenize_shards import CHUNK, encode_docs
from wiki_prep import MIN_WORDS, clean_article

REPO = "simple-pretraining/wikipedia_chunked"
REVISION = "b409d5b1d662a2d68ba6191378a0f4be02424b8c"
N_SHARDS = 43
SHARD_ORDER = [(11 * i) % N_SHARDS for i in range(N_SHARDS)]
DEFAULT_BUDGET = 300_000_000
TOKENIZER_SHARDS = 2
TOKENIZER_CAP_MB = 400
BATCH_ROWS = 8192
COUNTERS = ("articles", "markup_lines", "refs", "comments", "links", "empty",
            "under_50_words", "duplicate", "kept", "tokens")


def shard_file(raw_dir: Path, index: int):
    """Return the local file of shard `index`, or None when it is absent."""
    found = sorted((raw_dir / "data").glob(f"train-{index:05d}-of-{N_SHARDS:05d}-*.parquet"))
    if len(found) > 1:
        raise RuntimeError(f"several files for shard {index}: {found}")
    return found[0] if found else None


def download_shard(raw_dir: Path, index: int) -> Path:
    """Fetch one shard at the pinned revision unless it is already present."""
    path = shard_file(raw_dir, index)
    if path is not None:
        return path
    from huggingface_hub import snapshot_download
    raw_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        REPO, repo_type="dataset", revision=REVISION, local_dir=raw_dir,
        allow_patterns=[f"data/train-{index:05d}-of-{N_SHARDS:05d}-*.parquet"])
    path = shard_file(raw_dir, index)
    if path is None:
        raise RuntimeError(f"shard {index} missing after download")
    return path


def shard_stream(raw_dir: Path, indices, no_download: bool = False):
    """Yield shard files in order, fetching each one only when it is reached."""
    for index in indices:
        path = shard_file(raw_dir, index)
        if path is None:
            if no_download:
                continue
            path = download_shard(raw_dir, index)
        yield path


def rebuild_articles(files, limit: int = 0, stats: dict = None):
    """Yield (id, text) for each article, paragraphs in chunk_id order.

    The open article carries across files. `limit` stops the read after that
    many rows, and `stats["rows"]` receives the rows read.
    """
    rows = 0
    stats = stats if stats is not None else {}
    cur_id, parts = None, []
    done = False
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["id", "chunk_id", "text"]):
            ids = batch.column("id").to_pylist()
            chunks = batch.column("chunk_id").to_pylist()
            texts = batch.column("text").to_pylist()
            for art_id, chunk_id, text in zip(ids, chunks, texts):
                if art_id != cur_id:
                    if cur_id is not None:
                        yield cur_id, join_parts(parts)
                    cur_id, parts = art_id, []
                parts.append((chunk_id, text or ""))
                rows += 1
                stats["rows"] = rows
                if limit and rows >= limit:
                    done = True
                    break
            if done:
                break
        if done:
            break
    if cur_id is not None:
        yield cur_id, join_parts(parts)


def join_parts(parts: list) -> str:
    parts.sort(key=lambda p: p[0])
    return "\n".join(text for _, text in parts)


def text_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def keep(cleaned: str, seen: set, counts: dict) -> bool:
    """Apply the word filter and the duplicate filter, counting each drop."""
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


def new_counts() -> dict:
    return {k: 0 for k in COUNTERS}


def cleaned_train_articles(files, cap_bytes: int):
    """Yield cleaned, filtered train-split articles until cap_bytes of text."""
    seen, counts, total = set(), new_counts(), 0
    for art_id, text in rebuild_articles(files):
        if is_val(art_id):
            continue
        cleaned, _ = clean_article(text)
        if not keep(cleaned, seen, counts):
            continue
        yield cleaned
        total += len(cleaned.encode("utf-8"))
        if total >= cap_bytes:
            return


def load_tokenizer_builder():
    """Load build() from tokenizer/train.py without a module name clash."""
    path = ROOT / "tokenizer" / "train.py"
    spec = importlib.util.spec_from_file_location("tokenizer_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def train_tokenizer(texts, out: Path, vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    """Train a byte-level BPE on `texts` and save it to `out`."""
    tok, trainer = load_tokenizer_builder()(vocab_size)
    tok.train_from_iterator(texts, trainer=trainer)
    for i, special in enumerate(SPECIALS):
        assert tok.token_to_id(special) == i, (special, tok.token_to_id(special))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    return tok


def write_tokens(files, tokenizer, out_dir: Path, budget: int, limit: int = 0,
                 chunk: int = CHUNK) -> dict:
    """Write train.bin, val.bin, and meta.json. Return the meta dict.

    The train split stops at the first flush that reaches `budget` tokens, so
    the count can pass the budget by less than `chunk` articles.
    """
    tokenizer = Path(tokenizer)
    tok = Tokenizer.from_file(str(tokenizer))
    vocab_size = tok.get_vocab_size()
    assert vocab_size <= 65536, vocab_size
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    used, stats = [], {}

    def tracked():
        for path in files:
            used.append(Path(path).name)
            yield path

    sides = ("train", "val")
    counts = {s: new_counts() for s in sides}
    bufs = {s: [] for s in sides}
    val_bytes = {"bytes": 0, "tokens_no_eos": 0}
    stray = {s: 0 for s in sides}
    tmp = {s: out_dir / f"{s}.tmp" for s in sides}
    seen = set()
    t0 = time.perf_counter()
    with open(tmp["train"], "wb") as f_train, open(tmp["val"], "wb") as f_val:
        handles = {"train": f_train, "val": f_val}

        def flush(side: str) -> None:
            texts = bufs[side]
            if not texts:
                return
            arr = encode_docs(tok, texts)
            assert int(arr.max()) < vocab_size
            stray[side] += int(np.count_nonzero(arr < len(SPECIALS))) - len(texts)
            handles[side].write(arr.tobytes())
            counts[side]["tokens"] += len(arr)
            if side == "val":
                val_bytes["bytes"] += sum(len(t.encode("utf-8")) for t in texts)
                val_bytes["tokens_no_eos"] += len(arr) - len(texts)
            texts.clear()

        for art_id, text in rebuild_articles(tracked(), limit, stats):
            side = "val" if is_val(art_id) else "train"
            c = counts[side]
            c["articles"] += 1
            cleaned, removed = clean_article(text)
            for k, v in removed.items():
                c[k] += v
            if not keep(cleaned, seen, c):
                continue
            bufs[side].append(cleaned)
            if len(bufs[side]) >= chunk:
                flush(side)
                if side == "train" and counts["train"]["tokens"] >= budget:
                    break
        for side in sides:
            flush(side)
    seconds = round(time.perf_counter() - t0, 1)
    if not val_bytes["tokens_no_eos"]:
        for side in sides:
            tmp[side].unlink()
        raise SystemExit("no validation tokens; bytes_per_token is undefined")
    for side in sides:
        tmp[side].replace(out_dir / f"{side}.bin")

    meta = {
        "dataset": REPO,
        "revision": REVISION,
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "special_ids": {"bos": 0, "eos": 1, "pad": 2},
        "doc_separator": "eos after each article",
        "filters": [
            f"drop articles under {MIN_WORDS} words after cleaning",
            "drop exact-duplicate cleaned articles across both splits",
            "drop lines that start with wiki markup (tables, links, headings)",
            "remove inline <ref> tags and comments, unwrap [[link|label]]",
        ],
        "article_rebuild": "rows grouped by id, sorted by chunk_id, joined with newline",
        "split": "sha256(id)[:8] big-endian mod 10000 < 100 -> val",
        "val_fraction": VAL_BUCKETS / BUCKETS,
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "limit": limit,
        "budget": budget,
        "budget_met": counts["train"]["tokens"] >= budget,
        "shards_used": used,
        "rows_read": stats.get("rows", 0),
        "train_tokens": counts["train"]["tokens"],
        "val_tokens": counts["val"]["tokens"],
        "train_docs": counts["train"]["kept"],
        "val_docs": counts["val"]["kept"],
        "val_text_bytes": val_bytes["bytes"],
        "bytes_per_token": val_bytes["bytes"] / val_bytes["tokens_no_eos"],
        "stray_special_tokens_in_text": stray,
        "seconds": seconds,
        "splits": counts,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download-only", action="store_true",
                    help="fetch the first --shards shards of SHARD_ORDER and stop")
    ap.add_argument("--shards", type=int, default=TOKENIZER_SHARDS,
                    help="shard count for --download-only")
    ap.add_argument("--train-tokenizer", action="store_true",
                    help="train the BPE on the first --tokenizer-shards shards")
    ap.add_argument("--tokenizer-shards", type=int, default=TOKENIZER_SHARDS)
    ap.add_argument("--tokenizer-cap-mb", type=float, default=TOKENIZER_CAP_MB)
    ap.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET,
                    help="train tokens at which the train split stops")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many rows, for a smoke run")
    ap.add_argument("--chunk", type=int, default=CHUNK,
                    help="articles per encode batch; the budget check runs per batch")
    ap.add_argument("--no-download", action="store_true",
                    help="skip shards that are not already in --raw-dir")
    ap.add_argument("--raw-dir", type=Path, default=RAW / "wikien")
    ap.add_argument("--out-dir", type=Path, default=TOKENS)
    ap.add_argument("--tokenizer-out", type=Path, default=TOKENIZER_JSON)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if CORPUS != "wikien":
        raise SystemExit(
            f"refusing to run: LITTLE_CORPUS is {CORPUS!r}, it must be 'wikien'")
    if not 0 < args.shards <= N_SHARDS or not 0 < args.tokenizer_shards <= N_SHARDS:
        raise SystemExit(f"shard counts must be in 1..{N_SHARDS}")

    if args.download_only:
        files = list(shard_stream(args.raw_dir, SHARD_ORDER[:args.shards], args.no_download))
        print("downloaded", args.raw_dir, [p.name for p in files], flush=True)
        return

    if args.train_tokenizer:
        files = shard_stream(args.raw_dir, SHARD_ORDER[:args.tokenizer_shards],
                             args.no_download)
        cap = int(args.tokenizer_cap_mb * 1_000_000)
        t0 = time.perf_counter()
        tok = train_tokenizer(cleaned_train_articles(files, cap), args.tokenizer_out,
                              args.vocab_size)
        assert tok.get_vocab_size() == args.vocab_size, tok.get_vocab_size()
        sha = hashlib.sha256(args.tokenizer_out.read_bytes()).hexdigest()
        print(f"saved {args.tokenizer_out} sha256 {sha} "
              f"in {time.perf_counter() - t0:.0f}s", flush=True)
        return

    if args.budget <= 0:
        raise SystemExit("--budget must be positive")
    if not args.tokenizer_out.is_file():
        raise SystemExit(f"tokenizer not found: {args.tokenizer_out}; "
                         "run with --train-tokenizer first")
    tok = Tokenizer.from_file(str(args.tokenizer_out))
    if tok.get_vocab_size() != args.vocab_size:
        raise SystemExit(f"tokenizer vocab {tok.get_vocab_size()} != {args.vocab_size}")
    files = shard_stream(args.raw_dir, SHARD_ORDER, args.no_download)
    meta = write_tokens(files, args.tokenizer_out, args.out_dir, int(args.budget),
                        args.limit, args.chunk)
    print(json.dumps({k: meta[k] for k in (
        "train_tokens", "val_tokens", "train_docs", "val_docs", "bytes_per_token",
        "budget", "budget_met", "shards_used", "rows_read")}, indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
