"""Train a byte-level BPE (vocab 8192) on one shard; report compression on another.

Run: uv run --project data python tokenizer/train.py --train-shard 0 --eval-shard 1
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

import pyarrow.parquet as pq  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from common import RAW, SPECIALS, TOKENIZER_JSON, VOCAB_SIZE, shard_name, timed  # noqa: E402


def texts(shard: int, batch_size: int = 4096):
    pf = pq.ParquetFile(RAW / shard_name(shard))
    for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
        yield from batch.column(0).to_pylist()


def build(vocab_size: int = VOCAB_SIZE) -> tuple[Tokenizer, trainers.BpeTrainer]:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    return tok, trainer


def bytes_per_token(tok: Tokenizer, shard: int, chunk: int = 2048) -> dict:
    n_bytes = n_tokens = n_docs = 0
    buf: list[str] = []

    def flush() -> None:
        nonlocal n_bytes, n_tokens, n_docs
        for t, e in zip(buf, tok.encode_batch(buf, add_special_tokens=False)):
            n_bytes += len(t.encode("utf-8"))
            n_tokens += len(e.ids)
            n_docs += 1
        buf.clear()

    for t in texts(shard):
        buf.append(t)
        if len(buf) >= chunk:
            flush()
    flush()
    return {
        "shard": shard_name(shard),
        "docs": n_docs,
        "text_bytes": n_bytes,
        "tokens_no_eos": n_tokens,
        "tokens_with_eos": n_tokens + n_docs,
        "bytes_per_token": n_bytes / n_tokens,
        "bytes_per_token_with_eos": n_bytes / (n_tokens + n_docs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shard", type=int, default=0)
    ap.add_argument("--eval-shard", type=int, default=1)
    args = ap.parse_args()

    tok, trainer = build()
    with timed(f"train bpe on {shard_name(args.train_shard)}"):
        tok.train_from_iterator(texts(args.train_shard), trainer=trainer)
    assert tok.get_vocab_size() == VOCAB_SIZE, tok.get_vocab_size()
    for i, s in enumerate(SPECIALS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    TOKENIZER_JSON.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(TOKENIZER_JSON))
    print("saved", TOKENIZER_JSON, "sha256", hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest())

    with timed(f"eval on {shard_name(args.eval_shard)}"):
        print(bytes_per_token(tok, args.eval_shard))
    with timed(f"eval on train {shard_name(args.train_shard)}"):
        print(bytes_per_token(tok, args.train_shard))


if __name__ == "__main__":
    main()
