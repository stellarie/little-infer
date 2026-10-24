"""Write the distill token files that the trainer reads.

One kept answer is one training row, rendered by ``train/chatformat.py`` exactly
as the chat rows are:

    <|user|>{prompt}<|end|><|assistant|>{answer}<|end|>

Rows are 512 tokens wide, little-endian uint16 ids, with a uint8 loss mask over
the assistant text and its ``<|end|>``:

    data/tokens/distill/train_ids.bin  train_mask.bin  val_ids.bin  val_mask.bin
    data/tokens/distill/meta.json

Under ``LITTLE_CORPUS=name`` the files go to ``data/tokens/name/distill/`` and the
chat tokenizer is ``tokenizer/name/tokenizer-chat.json``.

The validation split is 2 percent of the rows, chosen by a stable hash of the
prompt id, so a rerun after more prompts are answered keeps every old row in the
same split.

The prompt and answer are at most 64 and 96 tokens, so a row always fits. A row
that does not fit is dropped and counted, never truncated.

    uv run --project data python data/distill_tokens.py
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent
TRAIN = DATA.parent / "train"

import numpy as np  # noqa: E402

from common import TOKENIZER_CHAT_JSON, TOKENS  # noqa: E402
from distill_gen import MAX_NON_ASCII, MAX_WORDS, SYSTEM, strip_web_claim  # noqa: E402
from distill_prompts import load_tokenizer  # noqa: E402

PROMPTS = DATA / "raw" / "distill" / "prompts.jsonl"
ANSWERS = DATA / "raw" / "distill" / "answers.jsonl"
OUT = TOKENS / "distill"
CTX = 512
VAL_FRAC = 0.02
FILTERS = ["drop an empty answer", f"drop an answer over {MAX_WORDS} words",
           "drop an answer with a backtick, #, a list marker at a line start, or a URL",
           "drop an answer with a think block that never closes",
           "drop an answer that starts with a refusal",
           "drop an answer that names Momo, an imouto, Onii-chan, or a persona",
           "drop an answer with a kaomoji, a decorative symbol, or a tilde",
           f"drop an answer with more than {MAX_NON_ASCII:.0%} non-ASCII characters"]


def load_format():
    """``train/chatformat.py``, the module that owns the chat row layout."""
    sys.path.insert(0, str(TRAIN))
    import chatformat
    return chatformat


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def val_fraction(prompt_id: str) -> float:
    digest = hashlib.sha256(prompt_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def is_val(prompt_id: str, frac: float = VAL_FRAC) -> bool:
    return val_fraction(prompt_id) < frac


def kept_pairs(prompts, answers) -> tuple:
    """Join answered prompts by id, in prompt-pool order, kept answers only.

    A leading sentence that announces a web search is removed before the row is
    written. The raw answer stays in the answers file, so the change is visible
    and reversible. Returns (pairs, clean counts).
    """
    kept = {}
    for rec in answers:
        if rec.get("kept") is True and rec.get("id") and rec.get("answer"):
            kept.setdefault(rec["id"], rec)
    pairs = []
    clean = {"stripped_web_claim": 0, "dropped_web_claim": 0}
    for p in prompts:
        rec = kept.get(p.get("id"))
        if rec is None:
            continue
        text, changed, dropped = strip_web_claim(rec["answer"])
        if dropped:
            clean["dropped_web_claim"] += 1
            continue
        if changed:
            clean["stripped_web_claim"] += 1
        pairs.append({"id": p["id"], "source": p.get("source"),
                      "prompt": p["prompt"], "answer": text})
    return pairs, clean


def reject_counts(answers) -> dict:
    counts = {}
    for rec in answers:
        if rec.get("kept") is True:
            continue
        reason = rec.get("reason") or "unknown"
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def write_split(pairs, fmt, tok, ids_path: Path, mask_path: Path, ctx: int = CTX) -> dict:
    """Stream padded rows of one split to two files."""
    rows = template_tokens = assistant_tokens = too_long = 0
    with open(ids_path, "wb") as ids_file, open(mask_path, "wb") as mask_file:
        for p in pairs:
            ids, mask = fmt.example(tok, p["prompt"], p["answer"])
            if len(ids) > ctx:
                too_long += 1
                continue
            template_tokens += len(ids)
            assistant_tokens += int(sum(mask))
            ids, mask = fmt.pad(ids, mask, ctx)
            ids_file.write(np.array(ids, dtype="<u2").tobytes())
            mask_file.write(np.array(mask, dtype="u1").tobytes())
            rows += 1
    return {"rows": rows, "template_tokens": template_tokens,
            "assistant_tokens": assistant_tokens, "too_long": too_long}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, default=PROMPTS)
    ap.add_argument("--answers", type=Path, default=ANSWERS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--val-fraction", type=float, default=VAL_FRAC)
    args = ap.parse_args()

    prompts = read_jsonl(args.prompts)
    answers = read_jsonl(args.answers)
    if not prompts:
        sys.exit(f"no prompts at {args.prompts}; run data/distill_prompts.py first")
    if not answers:
        sys.exit(f"no answers at {args.answers}; run data/distill_gen.py first")
    pairs, clean = kept_pairs(prompts, answers)
    if not pairs:
        sys.exit("no kept answers; check the answer filter counts")

    train = [p for p in pairs if not is_val(p["id"], args.val_fraction)]
    val = [p for p in pairs if is_val(p["id"], args.val_fraction)]

    fmt = load_format()
    tok = load_tokenizer()
    args.out.mkdir(parents=True, exist_ok=True)
    train_counts = write_split(train, fmt, tok, args.out / "train_ids.bin",
                               args.out / "train_mask.bin")
    val_counts = write_split(val, fmt, tok, args.out / "val_ids.bin",
                             args.out / "val_mask.bin")

    meta = {
        "prompts": str(args.prompts), "answers": str(args.answers),
        "prompt_rows": len(prompts), "answer_rows": len(answers),
        "kept_answers": sum(1 for r in answers if r.get("kept") is True),
        "pairs": len(pairs),
        "reject_counts": reject_counts(answers),"cleaned": clean,
        "teacher_models": sorted({r.get("teacher") for r in answers if r.get("teacher")}),
        "system": SYSTEM,
        "filters": FILTERS,
        "train_rows": train_counts["rows"], "val_rows": val_counts["rows"],
        "train_template_tokens": train_counts["template_tokens"],
        "train_assistant_tokens": train_counts["assistant_tokens"],
        "val_template_tokens": val_counts["template_tokens"],
        "val_assistant_tokens": val_counts["assistant_tokens"],
        "too_long": train_counts["too_long"] + val_counts["too_long"],
        "row_width": CTX,
        "val_fraction": args.val_fraction,
        "val_rule": "sha256(prompt id), first 8 bytes as a big-endian integer, "
                    "divided by 2**64, less than val_fraction",
        "tokenizer": str(TOKENIZER_CHAT_JSON),
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_CHAT_JSON.read_bytes()).hexdigest(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in
                      ("pairs", "train_rows", "val_rows", "train_template_tokens",
                       "train_assistant_tokens", "too_long")}, indent=2), flush=True)
    print(json.dumps(meta["reject_counts"], indent=2), flush=True)
    print(f"wrote {meta['train_rows']} train rows and {meta['val_rows']} val rows "
          f"to {args.out}", flush=True)


if __name__ == "__main__":
    main()
