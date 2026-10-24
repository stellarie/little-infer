"""Time one training step per backend on the DISTILL3 recipe.

The recipe comes from the config event of ``train/runs/DISTILL3/log.jsonl``:
batch 40, micro 4, 8 distill plus 12 chat plus 12 pretraining rows, lr 5e-05.
The script builds one mixed batch, then runs ``--steps`` optimizer steps per
configuration and prints a table plus the raw numbers.

    uv run --project train python train/bench_train_backend.py --steps 50
    uv run --project train python train/bench_train_backend.py --only gemm-cpu-1 --steps 3

A step is exactly the ``sft.py`` step: four micro-batch forwards and backwards,
gradient clip, and one optimizer update. Warm-up steps are not timed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat  # noqa: E402
import gemm_autograd  # noqa: E402
from common import CTX, RUNS, TOKENS  # noqa: E402
from engine import get_device  # noqa: E402
from model import Config, Decoder, set_matmul  # noqa: E402
from optim import ManualAdamW  # noqa: E402
from sft import ChatSet, EpochOrder, masked_loss, mixed_batch3  # noqa: E402

BATCH, MICRO = 40, 4
N_DIS, N_CHAT, N_PRE, N_PRE_EXTRA = 8, 12, 12, 8
BEST = RUNS / "DISTILL3" / "best.pt"
ROWS = [("gemm", "cpu", 1), ("gemm", "cpu", 4),
        ("torch", "cpu", 1), ("torch", "cpu", 4), ("torch", "dml", 2)]


def one_batch():
    """The first DISTILL3 mixed batch: same order functions, same seed."""
    train_dir = TOKENS / "chat"
    distill_dir = TOKENS / "distill"
    chat_train = ChatSet(train_dir, "train")
    distill = ChatSet(distill_dir, "train")
    keep = np.load(distill_dir / "chat_keep_nosmoltalk.npy").astype(np.int64)
    tokens = np.memmap(TOKENS / "train.bin", dtype=np.uint16, mode="r")
    tokens2 = np.memmap(TOKENS / "wiki" / "train.bin", dtype=np.uint16, mode="r")
    chat_order = EpochOrder(int(keep.size), 1234)
    dis_order = EpochOrder(distill.n, 1236)
    pre_order = EpochOrder((len(tokens) - 1) // CTX, 1235)
    pre2_order = EpochOrder((len(tokens2) - 1) // CTX, 1237)
    return mixed_batch3(distill, dis_order.take(N_DIS), chat_train,
                        keep[chat_order.take(N_CHAT)], tokens, pre_order.take(N_PRE),
                        tokens2=tokens2, pre_rows2=pre2_order.take(N_PRE_EXTRA))


def run_row(matmul, device_name, threads, x, y, m, steps, warmup):
    torch.set_num_threads(threads)
    gemm_autograd.set_threads(threads)
    set_matmul(matmul)
    device = get_device(device_name)
    ck = torch.load(BEST, map_location="cpu")
    model = Decoder(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model = model.to(device)
    params = list(model.parameters())
    opt = ManualAdamW(model.param_groups(0.1), 5e-05, betas=(0.9, 0.95))
    xd, yd, md = x.to(device), y.to(device), m.to(device)
    accum = xd.shape[0] // MICRO
    model.train()

    def one_step():
        opt.zero_grad()
        for i in range(0, xd.shape[0], MICRO):
            logits = model(xd[i:i + MICRO])
            chat.mask_logits(logits, -1e9)
            loss = masked_loss(logits, yd[i:i + MICRO], md[i:i + MICRO]) / accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        return float(loss.detach())

    loss = None
    for _ in range(warmup):
        loss = one_step()
    gemm_autograd.reset_timers()
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = one_step()
    wall = time.perf_counter() - t0
    tm = gemm_autograd.timers()
    del model
    return {"matmul": matmul, "device": device_name, "threads": threads,
            "steps": steps, "wall_s": wall, "step_s": wall / steps,
            "tok_s": steps * BATCH * CTX / wall, "loss": loss,
            "pack_s": tm["pack_s"], "gemm_s": tm["gemm_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--only", default=None, help="comma list, for example gemm-cpu-1")
    args = ap.parse_args()
    want = None if args.only is None else {s.strip() for s in args.only.split(",")}

    x, y, m = one_batch()
    print(f"batch {BATCH} micro {MICRO} rows {N_DIS}/{N_CHAT}/{N_PRE}+{N_PRE_EXTRA} "
          f"tokens/step {BATCH * CTX}", flush=True)
    rows = []
    for matmul, device_name, threads in ROWS:
        name = f"{matmul}-{device_name}-{threads}"
        if want is not None and name not in want:
            continue
        if matmul == "gemm" and device_name != "cpu":
            raise SystemExit("gemm runs on the CPU only")
        r = run_row(matmul, device_name, threads, x, y, m, args.steps, args.warmup)
        rows.append(r)
        print(f"done {name} {r['step_s']:.3f} s/step {r['tok_s']:.1f} tok/s", flush=True)

    print("\n| config | step s | tok/s | pack share | GEMM share | rest share |",
          flush=True)
    print("|---|---:|---:|---:|---:|---:|", flush=True)
    for r in rows:
        name = f"{r['matmul']} {r['device']} {r['threads']}t"
        if r["matmul"] == "gemm":
            pack = 100 * r["pack_s"] / r["wall_s"]
            gemm = 100 * r["gemm_s"] / r["wall_s"]
            rest = 100 - pack - gemm
            share = f"{pack:.0f} percent | {gemm:.0f} percent | {rest:.0f} percent"
        else:
            share = "- | - | 100 percent"
        print(f"| {name} | {r['step_s']:.3f} | {r['tok_s']:.1f} | {share} |", flush=True)
    print("\nraw rows", flush=True)
    for r in rows:
        print("  " + " ".join(f"{k}={v}" for k, v in r.items()
                              if k not in ("matmul", "device", "threads")), flush=True)


if __name__ == "__main__":
    main()
