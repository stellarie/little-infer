"""Tokens per second for the torch backend and the little_gemm backends.

Prompt of 64 ids, reply of 120 greedy steps, one process, one thread count at a
time. The gemm rows also report the share of the forward pass spent inside the
GEMM calls, so the numpy parts are visible next to the kernels.

Usage:
    uv run --project train python train/bench_backend.py --run SFT --threads 1 --threads 4
    uv run --project train python train/bench_backend.py --write
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TRAIN = Path(__file__).resolve().parent
ROOT = TRAIN.parent
for p in (str(TRAIN), str(ROOT / "gemm" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import backend as backend_mod


def prompt_ids(n, vocab=8200):
    """A deterministic 64-token prompt with a spread of ids."""
    return [(7 * i + 11) % (vocab - 2) + 2 for i in range(n)]


def bench_one(run, kind, threads, prompt_len, reply_len):
    """Prefill throughput, decode throughput, and the GEMM share for one row."""
    b = backend_mod.load(run, kind, threads)
    ids = prompt_ids(prompt_len, b.model.cfg.vocab_size if hasattr(b, "model") else 8200)
    if hasattr(b, "reset_timers"):
        b.reset_timers()
    t0 = time.perf_counter()
    logits = b.prefill(ids)
    t_prefill = time.perf_counter() - t0
    nxt = int(np.argmax(logits))
    t0 = time.perf_counter()
    for _ in range(reply_len - 1):
        nxt = int(np.argmax(b.step(nxt)))
    t_decode = time.perf_counter() - t0
    row = {
        "run": run,
        "backend": kind,
        "threads": threads,
        "prefill_tok_s": round(prompt_len / t_prefill, 1),
        "decode_tok_s": round((reply_len - 1) / t_decode, 2),
        "total_s": round(t_prefill + t_decode, 3),
    }
    if hasattr(b, "cost_split"):
        split = b.cost_split()
        row["gemm_share"] = round(split["gemm_share"], 3)
        row["gemm_s"] = round(split["gemm_s"], 3)
        row["numpy_s"] = round(split["numpy_s"], 3)
    return row


def as_markdown(rows):
    head = ("| backend | threads | prefill tok/s | decode tok/s | total s | "
            "GEMM share |")
    sep = "|---|---:|---:|---:|---:|---:|"
    lines = [head, sep]
    for r in rows:
        share = f"{100 * r['gemm_share']:.0f}%" if "gemm_share" in r else "torch"
        lines.append(f"| {r['backend']} | {r['threads']} | {r['prefill_tok_s']} | "
                     f"{r['decode_tok_s']} | {r['total_s']} | {share} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="SFT")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--reply-len", type=int, default=120)
    ap.add_argument("--threads", type=int, action="append", default=None)
    ap.add_argument("--kinds", default="torch,f32,q8")
    ap.add_argument("--write", action="store_true", help="append the table to BACKENDS.md")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    threads = a.threads or [1, 4]
    rows = []
    for kind in [k.strip() for k in a.kinds.split(",") if k.strip()]:
        for n in threads:
            row = bench_one(a.run, kind, n, a.prompt_len, a.reply_len)
            rows.append(row)
            print(json.dumps(row), flush=True)
    table = as_markdown(rows)
    print(table)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if a.write:
        doc = TRAIN / "BACKENDS.md"
        stamp = time.strftime("%Y-%m-%d %H:%M")
        block = (f"\n### {a.run}, prompt {a.prompt_len}, reply {a.reply_len}, "
                 f"{stamp}\n\n{table}\n")
        doc.write_text(doc.read_text(encoding="utf-8") + block if doc.exists()
                       else "# Backend throughput\n" + block, encoding="utf-8")
        print(f"appended to {doc}")


if __name__ == "__main__":
    main()
