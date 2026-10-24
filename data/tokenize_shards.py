"""Tokenize shards into flat uint16 train.bin and val.bin, streaming.

Docs end with <|eos|>. Split is by hash of id (see split.py).
Run: uv run --project data python data/tokenize_shards.py 0 1 2 ...
"""
import hashlib
import json
import sys
import time
from itertools import chain

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from common import RAW, TOKENIZER_JSON, TOKENS, VOCAB_SIZE, shard_name, timed
from split import is_val

EOS = 1
CHUNK = 2048


def sha256_file(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_docs(tok: Tokenizer, texts: list[str]) -> np.ndarray:
    """Encode docs into one flat uint16 array, eos after each doc."""
    lists = [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    total = sum(len(x) for x in lists) + len(lists)
    seq = chain.from_iterable(chain(x, (EOS,)) for x in lists)
    return np.fromiter(seq, dtype=np.uint16, count=total)


def main(indices: list[int]) -> None:
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    assert tok.get_vocab_size() == VOCAB_SIZE
    TOKENS.mkdir(parents=True, exist_ok=True)
    tmp = {n: TOKENS / f"{n}.tmp" for n in ("train.bin", "val.bin", "train_ids.txt", "val_ids.txt")}
    files = {n: open(p, "wb") for n, p in tmp.items()}
    stats = {"train": {"docs": 0, "tokens": 0}, "val": {"docs": 0, "tokens": 0}}
    stray_specials = 0
    per_shard = []
    t0 = time.perf_counter()
    with timed(f"tokenize {len(indices)} shards"):
        for i in indices:
            shard = {"shard": shard_name(i), "docs": 0, "text_bytes": 0, "train_tokens": 0, "val_tokens": 0}
            pf = pq.ParquetFile(RAW / shard_name(i))
            buf = {"train": ([], []), "val": ([], [])}

            def flush(side: str) -> None:
                nonlocal stray_specials
                ids, texts = buf[side]
                if not ids:
                    return
                arr = encode_docs(tok, texts)
                stray_specials += int(np.count_nonzero(arr < 3)) - len(ids)
                shard[f"{side}_tokens"] += len(arr)
                stats[side]["tokens"] += len(arr)
                arr.tofile(files[f"{side}.bin"])
                stats[side]["docs"] += len(ids)
                files[f"{side}_ids.txt"].write(("\n".join(ids) + "\n").encode("utf-8"))
                ids.clear()
                texts.clear()

            for batch in pf.iter_batches(batch_size=CHUNK, columns=["id", "text"]):
                for doc_id, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                    side = "val" if is_val(doc_id) else "train"
                    buf[side][0].append(doc_id)
                    buf[side][1].append(text)
                    shard["docs"] += 1
                    shard["text_bytes"] += len(text.encode("utf-8"))
                for side in buf:
                    flush(side)
            per_shard.append(shard)
            print(
                f"{shard['shard']} docs={shard['docs']} train_tok={shard['train_tokens']} "
                f"val_tok={shard['val_tokens']} elapsed={time.perf_counter() - t0:.0f}s",
                flush=True,
            )
    for f in files.values():
        f.close()
    for n, p in tmp.items():
        p.replace(TOKENS / n)

    meta = {
        "dataset": "littlelearner/LittleCurriculum",
        "license": "ODC-By 1.0",
        "dtype": "uint16",
        "vocab_size": VOCAB_SIZE,
        "special_ids": {"bos": 0, "eos": 1, "pad": 2},
        "doc_separator": "eos after each document",
        "split": "sha256(id)[:8] big-endian mod 10000 < 100 -> val (1%)",
        "tokenizer_sha256": sha256_file(TOKENIZER_JSON),
        "shards_used": [shard_name(i) for i in indices],
        "train_tokens": stats["train"]["tokens"],
        "val_tokens": stats["val"]["tokens"],
        "train_docs": stats["train"]["docs"],
        "val_docs": stats["val"]["docs"],
        "train_bin_bytes": (TOKENS / "train.bin").stat().st_size,
        "val_bin_bytes": (TOKENS / "val.bin").stat().st_size,
        "stray_special_tokens_in_text": stray_specials,
        "per_shard": per_shard,
    }
    (TOKENS / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "per_shard"}, indent=1))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
