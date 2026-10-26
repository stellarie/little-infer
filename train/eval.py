"""Validation loss and greedy samples for a finished run.

    uv run --project train python train/eval.py --run F
    uv run --project train python train/eval.py --run T --samples

Prints nats per token and bits per byte over the full validation file
(12,227 chunks of 512 tokens). --subset uses the fixed 2M-token subset that
train.py evaluates every 2,000 steps.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (CTX, TOKENIZER_JSON, bits_per_byte, bytes_per_token,  # noqa: E402
                    check_run_corpus, run_dir)
from data import chunk_count, open_tokens, val_subset  # noqa: E402
from engine import evaluate, get_device, greedy  # noqa: E402
from model import Config, Decoder  # noqa: E402

PROMPTS = [
    "Once upon a time, there was a little",
    "The sun was bright and the children",
    "Tom wanted to know why the sky is blue. His teacher said",
]


def load_run(path: Path, device):
    check_run_corpus(path)
    ck = torch.load(path, map_location="cpu")
    model = Decoder(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def sample_texts(model, device, n_new: int):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    out = []
    for prompt in PROMPTS:
        ids = tok.encode(prompt, add_special_tokens=False).ids
        full = greedy(model, ids, n_new, device)
        out.append({"prompt": prompt, "text": tok.decode(full),
                    "new_tokens": len(full) - len(ids)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["F", "T"])
    ap.add_argument("--model", default=None, help="default runs/<run>/model.pt")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--subset", action="store_true")
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--n-new", type=int, default=60)
    ap.add_argument("--max-chunks", type=int, default=0, help="debug: cap the chunks")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    path = Path(args.model) if args.model else run_dir(args.run) / "model.pt"
    device = get_device(args.device)
    model, ck = load_run(path, device)
    val = open_tokens("val")
    n_chunks = chunk_count(len(val))
    ids = val_subset(n_chunks) if args.subset else list(range(n_chunks))
    if args.max_chunks:
        ids = ids[:args.max_chunks]
    t0 = time.perf_counter()
    nats = evaluate(model, val, ids, device, batch=args.batch, ctx=CTX)
    dt = time.perf_counter() - t0
    n_tok = len(ids) * CTX
    split = "val_subset" if args.subset else "val_full"
    if args.max_chunks:
        split += f"_first{args.max_chunks}"
    res = {"run": args.run, "model": str(path), "step": ck.get("step"),
           "device": args.device, "split": split, "tokens": n_tok,
           "nats_per_token": nats, "bits_per_byte": bits_per_byte(nats),
           "bytes_per_token": bytes_per_token(), "eval_seconds": round(dt, 1)}
    print(f"run={args.run} split={split} device={args.device} step={ck.get('step')} "
          f"tokens={n_tok}")
    print(f"validation loss: {nats:.4f} nats per token, "
          f"{bits_per_byte(nats):.4f} bits per byte "
          f"(at {bytes_per_token()} bytes per token), {dt:.0f} s")
    if args.samples:
        res["samples"] = sample_texts(model, device, args.n_new)
        for s in res["samples"]:
            print(f"--- {s['prompt']!r}\n{s['text']}")
    if not args.no_save:
        out = path.parent / f"eval_{split}_{args.device}.json"
        out.write_text(json.dumps(res, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
