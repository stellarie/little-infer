"""Pick the chat rows that carry no code request, for the DISTILL chat slice.

The plan for phase C says the chat slice uses no_robots and dolly first, then
smoltalk rows without code. The token files carry no dataset column, so the
prompt text is read back from the tokens: the ids before the first supervised
position are the prompt, and the code test is the one `distill_prompts.py` uses
when it builds the prompt pool. One test, one definition, two callers.

The output is a list of row ids that `train/sft.py` takes with `--chat-keep`, so
no token is re-encoded and the rows keep their exact bytes.

    uv run --project data python data/distill_chat_filter.py --limit 2000
    uv run --project data python data/distill_chat_filter.py

Under ``LITTLE_CORPUS=name`` the chat set, the output, and the tokenizer move to
``data/tokens/name/`` and ``tokenizer/name/``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA))

import distill_prompts as dp  # noqa: E402
from common import TOKENIZER_CHAT_JSON, TOKENS  # noqa: E402

CHAT = TOKENS / "chat"
OUT = TOKENS / "distill" / "chat_keep.npy"
TOKENIZER_CHAT = TOKENIZER_CHAT_JSON
CTX = 512


def load_tokenizer() -> Tokenizer:
    """The chat tokenizer, without importing train/chatformat.py.

    train/chatformat.py imports ``common``, and in the data environment that name
    is data/common.py, whose ``REPO`` is a string. Importing it here would make
    this module depend on the order of ``sys.path``, so the five lines above are
    copied instead.
    """
    return Tokenizer.from_file(str(TOKENIZER_CHAT))


def first_supervised(mask_row) -> int:
    """Index of the first supervised token, or the row length when none is."""
    hits = np.flatnonzero(mask_row)
    return int(hits[0]) if hits.size else int(mask_row.size)


def prompt_of(tok, ids_row, mask_row) -> str:
    """The prompt text of one row, decoded from the ids before the answer."""
    cut = first_supervised(mask_row)
    if cut <= 0:
        return ""
    return tok.decode([int(v) for v in ids_row[:cut]])


def source_spans(meta, split="train") -> dict:
    """Row-id span of each dataset, in the order the token files were written."""
    spans, start = {}, 0
    for name in meta["datasets"]:
        n = int(meta[f"{split}_counts"][name]["kept"])
        spans[name] = (start, start + n)
        start += n
    return spans


def keep_rows_excluding(tok, ids, mask, skip=(), limit=None, log=None, batch=2048):
    """Scan the rows and return (kept, code drops, skipped, scanned).

    A row in ``skip`` is dropped before the code test, so a dropped source is
    counted once and the code count stays comparable with the full pool.
    """
    n = ids.shape[0] if limit is None else min(ids.shape[0], limit)
    kept, dropped, skipped = [], 0, 0
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        rows_to_check, slices = [], []
        for row in range(start, stop):
            if any(a <= row < b for a, b in skip):
                skipped += 1
                continue
            cut = first_supervised(mask[row])
            rows_to_check.append(row)
            slices.append(ids[row, :cut].tolist() if cut > 0 else [])
        if slices:
            texts = tok.decode_batch(slices)
            for row, text in zip(rows_to_check, texts):
                if dp.is_code_request(text):
                    dropped += 1
                else:
                    kept.append(row)
        if log and (stop == n or (start // batch) % 20 == 0):
            log(f"{stop}/{n} scanned, {len(kept)} kept, {dropped} code, {skipped} skipped")
    return kept, dropped, skipped, n


def keep_rows(tok, ids, mask, limit=None, log=None, batch=2048):
    """Scan the rows and return (kept row ids, dropped count, scanned count)."""
    kept, dropped, _skipped, n = keep_rows_excluding(tok, ids, mask, (), limit, log, batch)
    return kept, dropped, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat-dir", type=Path, default=CHAT)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="scan only this many rows")
    ap.add_argument("--drop-source", action="append", default=[],
                    help="drop a whole dataset by name; repeat to drop more")
    ap.add_argument("--meta", type=Path, default=CHAT / "meta.json")
    args = ap.parse_args()

    ids = np.memmap(args.chat_dir / f"{args.split}_ids.bin", dtype=np.uint16, mode="r")
    mask = np.memmap(args.chat_dir / f"{args.split}_mask.bin", dtype=np.uint8, mode="r")
    if len(ids) != len(mask) or len(ids) % CTX:
        sys.exit(f"{args.split}: {len(ids)} ids and {len(mask)} mask bytes "
                 f"do not form rows of {CTX}")
    ids = ids.reshape(-1, CTX)
    mask = mask.reshape(-1, CTX)

    tok = load_tokenizer()
    meta_all = json.loads(args.meta.read_text(encoding="utf-8"))
    spans = source_spans(meta_all, args.split)
    unknown = [n for n in args.drop_source if n not in spans]
    if unknown:
        sys.exit(f"unknown source {unknown}; the meta file has {sorted(spans)}")
    skip = [spans[n] for n in args.drop_source]
    kept, dropped, skipped, scanned = keep_rows_excluding(
        tok, ids, mask, skip, args.limit or None, log=lambda s: print(s, flush=True))
    if not kept:
        sys.exit("no row passed the code test; refusing to write an empty list")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, np.asarray(kept, dtype=np.uint32))
    by_source = {name: sum(1 for r in kept if a <= r < b) for name, (a, b) in spans.items()}
    meta = {"split": args.split, "scanned": scanned, "kept": len(kept),
            "dropped_code": dropped,
            "dropped_source": {n: spans[n][1] - spans[n][0] for n in args.drop_source},
            "kept_by_source": by_source, "out": str(args.out),
            "rule": "drop the --drop-source spans, then distill_prompts.is_code_request"}
    (args.out.parent / f"{args.out.stem}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
