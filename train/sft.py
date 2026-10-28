"""Fine-tune run F into run SFT on chat pairs, with a pretraining mix.

Each batch is 80 percent chat sequences and 20 percent pretraining sequences,
which limits forgetting. Loss covers the assistant text and its ``<|end|>``
only. The chat rows carry a stored loss mask, so user tokens are never targets.

    uv run --project train python train/sft.py
    uv run --project train python train/sft.py --smoke 20
    uv run --project train python train/sft.py --resume

The defaults are ``--device cpu --matmul gemm``. A GPU run needs
``--device gpu --matmul torch``. ``--resume`` continues a crashed run from its
``ckpt.pt`` and reaches the result of an uninterrupted run.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
# vk_autograd preloads the system libdrm, which must happen before torch loads.
import vk_autograd  # noqa: F401  # isort: skip
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat  # noqa: E402
import chatformat as fmt  # noqa: E402
import gemm_autograd  # noqa: E402
from breaks import Breaks  # noqa: E402
from common import CTX, RUNS, TOKENS, bits_per_byte, run_dir  # noqa: E402
from data import chunk_count, gather, val_subset  # noqa: E402
from engine import evaluate, get_device  # noqa: E402
from model import Config, Decoder, count_params, set_matmul  # noqa: E402
from monitor import GpuSampler, Window, rss_mb  # noqa: E402
from optim import ManualAdamW  # noqa: E402

EXIT_DIVERGED = 3


def cosine_lr(step: int, total: int, peak: float, floor: float, warmup: int) -> float:
    """Linear warmup to ``peak``, then cosine decay to ``floor``."""
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * p))


def mix_counts(batch: int, distill_frac: float, chat_frac: float):
    """Rows per batch for distill, chat, and pretraining; exits on a bad share.

    A share is accepted only when it divides the batch exactly, because a
    rounded share silently changes the mix that the log and the report state.
    """
    n_dis = round(batch * distill_frac)
    n_chat = round(batch * chat_frac)
    n_pre = batch - n_dis - n_chat
    for name, frac, count in (("distill", distill_frac, n_dis), ("chat", chat_frac, n_chat)):
        if abs(batch * frac - count) > 1e-6:
            raise SystemExit(
                f"--{name}-frac {frac} does not divide batch {batch} exactly; "
                f"use {count}/{batch} = {count / batch:.6f}, or change --batch")
    if n_chat < 1 or n_pre < 1 or (distill_frac > 0 and n_dis < 1):
        raise SystemExit(f"batch {batch} leaves {n_dis} distill, {n_chat} chat, and "
                         f"{n_pre} pretraining rows; every share needs at least one")
    return n_dis, n_chat, n_pre


class ChatSet:
    """Fixed-width chat sequences with a loss mask, as two flat little-endian files."""

    def __init__(self, directory: Path, split: str, ctx: int = CTX):
        directory = Path(directory)
        ids = np.memmap(directory / f"{split}_ids.bin", dtype=np.uint16, mode="r")
        mask = np.memmap(directory / f"{split}_mask.bin", dtype=np.uint8, mode="r")
        if len(ids) != len(mask) or len(ids) % ctx:
            raise SystemExit(f"{split}: {len(ids)} ids and {len(mask)} mask bytes "
                             f"do not form rows of {ctx}")
        self.ids = ids.reshape(-1, ctx)
        self.mask = mask.reshape(-1, ctx)
        self.ctx = ctx
        self.n = self.ids.shape[0]

    def get(self, rows):
        idx = np.asarray(rows, dtype=np.int64)
        return (torch.from_numpy(self.ids[idx].astype(np.int64)),
                torch.from_numpy(self.mask[idx].astype(np.int64)))


class EpochOrder:
    """Chat rows in a seeded permutation, reshuffled at every epoch boundary."""

    def __init__(self, n: int, seed: int):
        self.n, self.rng, self.order, self.i = n, np.random.default_rng(seed), None, 0

    def take(self, k: int) -> list:
        out = []
        while len(out) < k:
            if self.order is None or self.i >= self.n:
                self.order, self.i = self.rng.permutation(self.n), 0
            take = min(k - len(out), self.n - self.i)
            out.extend(self.order[self.i:self.i + take].tolist())
            self.i += take
        return out

    def state_dict(self) -> dict:
        order = None if self.order is None else torch.from_numpy(self.order)
        return {"order": order, "i": self.i, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, sd: dict):
        order = sd["order"]
        self.order = None if order is None else order.numpy()
        self.i = sd["i"]
        self.rng.bit_generator.state = sd["rng"]


class DistillTrack:
    """Distill validation history: best loss, previous loss, and count of rises."""

    def __init__(self):
        self.best, self.best_step, self.prev, self.rises = None, None, None, 0

    def update(self, nats: float, step: int, gate_open: bool) -> bool:
        """Record one validation; true when it is a new best inside the forgetting gate."""
        improved = gate_open and (self.best is None or nats < self.best)
        if improved:
            self.best, self.best_step = nats, step
        if self.prev is not None and nats > self.prev:
            self.rises += 1
        self.prev = nats
        return improved

    def state_dict(self) -> dict:
        return dict(best=self.best, best_step=self.best_step, prev=self.prev,
                    rises=self.rises)

    def load_state_dict(self, sd: dict):
        self.best, self.best_step = sd["best"], sd["best_step"]
        self.prev, self.rises = sd["prev"], sd["rises"]


def mixed_batch(chat_set: ChatSet, chat_rows, tokens, pre_rows, ctx: int = CTX):
    """One batch: chat rows first, then pretraining rows.

    Returns inputs and targets of width ``ctx - 1`` and the loss mask over the
    targets. Chat positions outside the assistant span carry mask 0.
    """
    chat_ids, chat_mask = chat_set.get(chat_rows)
    pre = gather(tokens, pre_rows, ctx)[:, :ctx]
    x = torch.cat([chat_ids[:, :-1], pre[:, :-1]])
    y = torch.cat([chat_ids[:, 1:], pre[:, 1:]])
    m = torch.cat([chat_mask[:, 1:], torch.ones(pre.shape[0], ctx - 1, dtype=torch.int64)])
    return x, y, m


def mixed_batch3(distill_set: ChatSet, dis_rows, chat_set: ChatSet, chat_rows,
                 tokens, pre_rows, ctx: int = CTX,
                 tokens2=None, pre_rows2=None):
    """One batch: distill rows, chat rows, pretraining rows, second pretraining.

    The second pretraining source is appended when ``tokens2`` and ``pre_rows2``
    are both given. Row order in the batch does not matter; the mask follows the
    rows.
    """
    d_ids, d_mask = distill_set.get(dis_rows)
    c_ids, c_mask = chat_set.get(chat_rows)
    pre = gather(tokens, pre_rows, ctx)[:, :ctx]
    xs = [d_ids[:, :-1], c_ids[:, :-1], pre[:, :-1]]
    ys = [d_ids[:, 1:], c_ids[:, 1:], pre[:, 1:]]
    ms = [d_mask[:, 1:], c_mask[:, 1:],
          torch.ones(pre.shape[0], ctx - 1, dtype=torch.int64)]
    if tokens2 is not None and pre_rows2 is not None:
        pre2 = gather(tokens2, pre_rows2, ctx)[:, :ctx]
        xs.append(pre2[:, :-1])
        ys.append(pre2[:, 1:])
        ms.append(torch.ones(pre2.shape[0], ctx - 1, dtype=torch.int64))
    return torch.cat(xs), torch.cat(ys), torch.cat(ms)


def masked_nll(logits, targets, mask):
    """Sum of the masked negative log likelihoods, and the masked position count.

    DirectML returns zero gradients for ``reduction="none"`` and cannot
    backpropagate ``gather``, so the likelihood is built from a one-hot,
    a multiply, and two sums.
    """
    onehot = (targets.unsqueeze(-1) == torch.arange(logits.shape[-1], device=logits.device))
    nll = torch.logsumexp(logits, -1) - (logits * onehot.to(logits.dtype)).sum(-1)
    w = mask.to(nll.dtype)
    return (nll * w).sum(), w.sum()


def masked_loss(logits, targets, mask):
    """Cross entropy over the masked target positions only."""
    total, count = masked_nll(logits, targets, mask)
    return total / count.clamp(min=1.0)


def micro_loss(model, x, y, mask, accum):
    """Loss of one micro-batch, scaled to a share of the step.

    An MoE model adds its balance term, weighted by ``moe_aux``, to the
    cross entropy. A dense model returns the cross entropy alone.
    """
    # The gemm head returns a view made inside a custom Function.
    # Autograd forbids an in-place edit of it, so edit a copy.
    logits = chat.mask_logits(model(x), -1e9)
    loss = masked_loss(logits, y, mask) / accum
    if model.cfg.moe_experts > 0:
        loss = loss + model.aux_loss * model.cfg.moe_aux / accum
    return loss


@torch.no_grad()
def chat_val_loss(model, chat_set: ChatSet, device, batch: int = 16):
    """Mean chat loss on the assistant tokens of the validation split."""
    if chat_set.n == 0:
        return None
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for i in range(0, chat_set.n, batch):
        rows = list(range(i, min(i + batch, chat_set.n)))
        ids, mask = chat_set.get(rows)
        logits = model(ids[:, :-1].to(device))
        chat.mask_logits(logits, -1e9)
        nll, n = masked_nll(logits, ids[:, 1:].to(device), mask[:, 1:].to(device))
        total += float(nll.cpu())
        count += int(n.cpu())
    model.train(was_training)
    return total / max(1, count)


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="SFT")
    ap.add_argument("--init", default=None, help="default runs/F/model.pt")
    ap.add_argument("--chat-dir", default=str(TOKENS / "chat"))
    ap.add_argument("--pretrain", default=str(TOKENS / "train.bin"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimizer step")
    ap.add_argument("--micro", type=int, default=8, help="sequences per forward pass")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=0,
                    help="override the step count; the schedule runs over it")
    ap.add_argument("--pretrain-frac", type=float, default=0.2)
    ap.add_argument("--pretrain-extra", default=None,
                    help="second pretraining token file; needs --pretrain-extra-frac")
    ap.add_argument("--pretrain-extra-frac", type=float, default=0.0,
                    help="share of the pretraining rows that come from --pretrain-extra")
    ap.add_argument("--distill-dir", default=None,
                    help="pair set for the distill slice; needs --distill-frac")
    ap.add_argument("--distill-frac", type=float, default=0.0)
    ap.add_argument("--chat-frac", type=float, default=None,
                    help="default 1 - pretrain-frac - distill-frac")
    ap.add_argument("--chat-keep", default=None,
                    help="npy of chat row ids to sample from; skips the rest")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--data-seed", type=int, default=1234)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--val-subset-tokens", type=int, default=2_000_000)
    ap.add_argument("--forget-limit", type=float, default=0.10)
    ap.add_argument("--stop-on-distill-rise", type=int, default=0,
                    help="stop after this many rises of the distill validation loss; 0 disables")
    ap.add_argument("--device", default="cpu", choices=["gpu", "cpu"],
                    help="default cpu; gpu needs --matmul torch")
    ap.add_argument("--matmul", default="gemm", choices=["torch", "gemm", "vk"],
                    help="linear layers on the little_gemm f32 kernel (CPU only, default), "
                         "or on torch")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch CPU threads, and kernel threads for --matmul gemm; "
                         "default 2, or one per physical core for gemm")
    ap.add_argument("--pause-every-min", type=float, default=0.0,
                    help="rest after this many minutes of training; 0 disables")
    ap.add_argument("--pause-min", type=float, default=5.0, help="rest length")
    ap.add_argument("--smoke", type=int, default=0,
                    help="run this many steps into runs/smoke_<run>")
    ap.add_argument("--resume", action="store_true",
                    help="continue from ckpt.pt in the run dir; "
                         "the other flags must match the first launch")
    return ap


def main():
    args = build_parser().parse_args()

    if args.device == "cpu":
        # The first backward would otherwise start the ROCm runtime, about 6 s.
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    if args.threads is None:
        args.threads = gemm_autograd.default_threads(args.matmul)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.batch % args.micro:
        sys.exit("--batch must be a multiple of --micro")
    accum = args.batch // args.micro
    if args.pretrain_extra and not args.distill_frac:
        sys.exit("--pretrain-extra belongs to the three-way mix; add --distill-frac")
    if args.matmul in ("gemm", "vk") and args.device != "cpu":
        sys.exit(f"--matmul {args.matmul} needs --device cpu, not --device {args.device}; "
                 f"the kernels keep torch tensors on the host")

    init = Path(args.init) if args.init else RUNS / "F" / "model.pt"
    out = Path(args.out) if args.out else run_dir(args.run, bool(args.smoke))
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"
    resuming = args.resume and ckpt_path.exists()
    if args.resume and not resuming and (out / "log.jsonl").exists():
        sys.exit(f"{out}/log.jsonl exists but {ckpt_path} does not; "
                 f"nothing to resume, remove the run dir for a fresh run")
    if not args.resume and (ckpt_path.exists() or (out / "log.jsonl").exists()):
        sys.exit(f"{out} holds a run; pass --resume or remove the run dir")
    device = get_device(args.device)
    breaks = Breaks(args.pause_every_min * 60, args.pause_min * 60)

    ck = torch.load(init, map_location="cpu")
    model = Decoder(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    resume_ck = torch.load(ckpt_path, map_location="cpu") if resuming else None
    try:
        set_matmul(args.matmul, model)
    except ValueError as exc:
        sys.exit(str(exc))
    gemm_autograd.set_threads(args.threads)
    if args.matmul == "gemm":
        gemm_autograd.keep_memory()
    chat.resize_embedding(model)
    if resume_ck is not None:
        model.load_state_dict(resume_ck["state_dict"])
    model = model.to(device)
    params = list(model.parameters())
    opt = ManualAdamW(model.param_groups(args.wd), args.lr, betas=(0.9, 0.95))

    chat_train = ChatSet(args.chat_dir, "train")
    chat_val = ChatSet(args.chat_dir, "val")
    tokens = np.memmap(args.pretrain, dtype=np.uint16, mode="r")
    tokens_extra = None
    distill_train = distill_val = None
    if args.distill_frac:
        if not args.distill_dir:
            sys.exit("--distill-frac needs --distill-dir")
        chat_frac = (args.chat_frac if args.chat_frac is not None
                     else 1.0 - args.pretrain_frac - args.distill_frac)
        if chat_frac <= 0 or chat_frac + args.distill_frac >= 1:
            sys.exit(f"distill {args.distill_frac} and chat {chat_frac} must leave "
                     f"pretraining rows")
        n_dis, n_chat, n_pre = mix_counts(args.batch, args.distill_frac, chat_frac)
        distill_train = ChatSet(args.distill_dir, "train")
        distill_val = ChatSet(args.distill_dir, "val")
        if n_dis > distill_train.n:
            sys.exit(f"--batch {args.batch} takes {n_dis} distill rows, "
                     f"only {distill_train.n} exist")
    else:
        chat_frac = 1.0 - args.pretrain_frac
        n_dis = 0
        n_pre = max(1, round(args.batch * args.pretrain_frac))
        n_chat = args.batch - n_pre
    chat_keep = np.load(args.chat_keep).astype(np.int64) if args.chat_keep else None
    if chat_keep is not None and (chat_keep.size == 0 or int(chat_keep.max()) >= chat_train.n):
        sys.exit(f"{args.chat_keep} must hold row ids below {chat_train.n}")
    chat_pool = int(chat_keep.size) if chat_keep is not None else chat_train.n
    if n_chat > chat_pool:
        sys.exit(f"--batch {args.batch} takes {n_chat} chat rows, only {chat_pool} exist")
    n_pre_chunks = chunk_count(len(tokens))
    n_pre_extra = 0
    if args.pretrain_extra:
        if not 0.0 < args.pretrain_extra_frac < 1.0:
            sys.exit("--pretrain-extra needs --pretrain-extra-frac between 0 and 1")
        want = n_pre * args.pretrain_extra_frac
        n_pre_extra = int(round(want))
        if abs(want - n_pre_extra) > 1e-6:
            sys.exit(f"{n_pre} pretraining rows cannot give "
                     f"{args.pretrain_extra_frac} rows from the extra file")
        n_pre -= n_pre_extra
        tokens_extra = np.memmap(args.pretrain_extra, dtype=np.uint16, mode="r")
        if n_pre_extra > chunk_count(len(tokens_extra)):
            sys.exit(f"{n_pre_extra} extra rows exceed {args.pretrain_extra}")
    if n_pre > n_pre_chunks:
        sys.exit(f"{n_pre} pretraining rows per step exceed {n_pre_chunks} chunks")
    pre_order = EpochOrder(n_pre_chunks, args.data_seed + 1)
    pre_order2 = (EpochOrder(chunk_count(len(tokens_extra)), args.data_seed + 3)
                  if n_pre_extra else None)
    dis_order = (EpochOrder(distill_train.n, args.data_seed + 2)
                 if distill_train is not None else None)

    val_ids = val_subset(n_pre_chunks, args.val_subset_tokens)
    order = EpochOrder(chat_pool, args.data_seed)
    total = args.smoke or args.steps or max(1, math.ceil(args.epochs * chat_pool / n_chat))

    def pretrain_val(counts=None) -> float:
        return evaluate(model, tokens, val_ids, device, batch=args.eval_batch, ctx=CTX,
                        moe_counts=counts)

    t0 = time.perf_counter()
    start = 0
    target_tokens = 0
    lr_peak = args.lr
    lr_reduced = False
    track = DistillTrack()
    stopped_at = None
    if resume_ck is None:
        pre_base = pretrain_val()
        chat_base = chat_val_loss(model, chat_val, device, args.eval_batch)
        dis_base = (chat_val_loss(model, distill_val, device, args.eval_batch)
                    if distill_val is not None else None)
    else:
        start = resume_ck["step"]
        if resume_ck.get("total_steps", total) != total or start > total:
            sys.exit(f"{ckpt_path} is at step {start} of {resume_ck.get('total_steps')}; "
                     f"this launch runs {total} steps; the schedule must match")
        opt.load_state_dict(resume_ck["opt"])
        lr_peak, lr_reduced = resume_ck["lr_peak"], resume_ck["lr_reduced"]
        # The baselines belong to the first launch; the model has moved since.
        pre_base = resume_ck["pretrain_val_base"]
        chat_base = resume_ck.get("chat_val_base")
        dis_base = resume_ck.get("distill_val_base")
        target_tokens = resume_ck.get("target_tokens", 0)
        if "track" in resume_ck:
            track.load_state_dict(resume_ck["track"])
        orders = {"chat": order, "pre": pre_order, "pre_extra": pre_order2,
                  "distill": dis_order}
        saved = resume_ck.get("orders")
        if saved is not None:
            for name, o in orders.items():
                if o is not None:
                    o.load_state_dict(saved[name])
        else:
            # A checkpoint from before --resume: replay the draws it consumed.
            for _ in range(start):
                order.take(n_chat)
                pre_order.take(n_pre)
                if pre_order2 is not None:
                    pre_order2.take(n_pre_extra)
                if dis_order is not None:
                    dis_order.take(n_dis)
        print(f"resumed {ckpt_path} at step {start}", flush=True)

    def emit(rec):
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log_f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    log_f = open(out / "log.jsonl", "a", buffering=1)
    emit({"event": "config", "run": args.run, "init": str(init), "model": model.cfg.dict(),
          "params": count_params(model), "chat_train": chat_pool, "chat_val": chat_val.n,
          "chat_keep": args.chat_keep,
          "distill_train": None if distill_train is None else distill_train.n,
          "distill_val": None if distill_val is None else distill_val.n,
          "distill_frac": args.distill_frac, "chat_frac": round(chat_frac, 6),
          "pause_every_s": round(args.pause_every_min * 60, 1),
          "pause_s": round(args.pause_min * 60, 1),
          "pretrain_tokens": int(len(tokens)), "batch": args.batch, "micro": args.micro,
          "chat_rows": n_chat, "distill_rows": n_dis, "pretrain_rows": n_pre, "epochs": args.epochs,
          "pretrain_extra": args.pretrain_extra, "pretrain_extra_rows": n_pre_extra,
          "total_steps": total, "start_step": start, "epochs_run": round(total * n_chat / chat_pool, 4), "lr": lr_peak, "lr_floor": args.lr_floor,
          "warmup": args.warmup, "wd": args.wd, "clip": args.clip,
          "betas": [0.9, 0.95], "data_seed": args.data_seed,
          "val_subset_tokens": int(len(val_ids) * CTX), "device": args.device,
          "matmul": args.matmul,
          "gemm_threads": args.threads if args.matmul == "gemm" else None,
          "torch": torch.__version__, "threads": torch.get_num_threads(),
          "pretrain_val_base": round(pre_base, 4),
          "chat_val_base": None if chat_base is None else round(chat_base, 4),
          "distill_val_base": None if dis_base is None else round(dis_base, 4)})
    print(f"baseline pretraining loss {pre_base:.4f} nats, chat loss "
          f"{'n/a' if chat_base is None else f'{chat_base:.4f}'}", flush=True)

    gpu = GpuSampler()
    win = Window()
    losses, gnorms, cpu_acc, gpu_acc = [], [], [], []
    peak_rss = 0.0
    t_train = 0.0
    model.train()
    gemm_seen = gemm_autograd.timers()

    def resume_state(done):
        return {"step": done, "config": model.cfg.dict(), "state_dict": cpu_state(model),
                "opt": opt.state_dict(), "lr_peak": lr_peak, "lr_reduced": lr_reduced,
                "pretrain_val_base": pre_base, "chat_val_base": chat_base,
                "distill_val_base": dis_base, "total_steps": total,
                "target_tokens": target_tokens, "track": track.state_dict(),
                "orders": {"chat": order.state_dict(), "pre": pre_order.state_dict(),
                           "pre_extra": None if pre_order2 is None else pre_order2.state_dict(),
                           "distill": None if dis_order is None else dis_order.state_dict()}}

    for step in range(start, total):
        opt.lr = cosine_lr(step, total, lr_peak, args.lr_floor, args.warmup)
        chat_rows = order.take(n_chat)
        if chat_keep is not None:
            chat_rows = chat_keep[chat_rows]
        pre_rows = pre_order.take(n_pre)
        if distill_train is not None:
            x, y, m = mixed_batch3(distill_train, dis_order.take(n_dis), chat_train,
                                   chat_rows, tokens, pre_rows,
                                   tokens2=tokens_extra,
                                   pre_rows2=(pre_order2.take(n_pre_extra)
                                              if pre_order2 is not None else None))
        else:
            x, y, m = mixed_batch(chat_train, chat_rows, tokens, pre_rows)
        target_tokens += int(m.sum())
        opt.zero_grad()
        step_loss = None
        for i in range(0, args.batch, args.micro):
            loss = micro_loss(model, x[i:i + args.micro].to(device),
                              y[i:i + args.micro].to(device),
                              m[i:i + args.micro].to(device), accum)
            loss.backward()
            step_loss = loss.detach() if step_loss is None else step_loss + loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        losses.append(step_loss)
        gnorms.append(gn.detach())
        step_loss.cpu()

        done = step + 1
        if done == max(20, start + 1) and not gpu.running:
            gpu.start()
        if done % args.log_every == 0 or done == total:
            lv = torch.stack(losses).float().cpu().numpy()
            gv = torch.stack(gnorms).float().cpu().numpy()
            wall, cores, sys_pct = win.read()
            t_train += wall
            gpu_pct, gpu_mb = gpu.window()
            peak_rss = max(peak_rss, rss_mb())
            rec = {"event": "train", "step": done, "tokens": done * args.batch * CTX,
                   "loss": round(float(lv.mean()), 4),
                   "loss_last": round(float(lv[-1]), 4),
                   "gnorm": round(float(gv.mean()), 3), "lr": opt.lr,
                   "tok_s": round(len(lv) * args.batch * CTX / wall, 1),
                   "cpu_cores": cores, "sys_cpu_pct": sys_pct, "gpu_pct": gpu_pct,
                   "gpu_mb": gpu_mb, "rss_mb": rss_mb()}
            if args.matmul == "gemm":
                now_t = gemm_autograd.timers()
                rec["gemm_pack_s"] = round(now_t["pack_s"] - gemm_seen["pack_s"], 2)
                rec["gemm_s"] = round(now_t["gemm_s"] - gemm_seen["gemm_s"], 2)
                gemm_seen = now_t
            emit(rec)
            if not np.isfinite(lv).all() or lv.max() > 20.0:
                emit({"event": "diverged", "step": done})
                sys.exit(EXIT_DIVERGED)
            if done > 50:
                cpu_acc.append(cores)
                if gpu_pct is not None:
                    gpu_acc.append(gpu_pct)
            losses, gnorms = [], []
            win.mark()

        if done % args.val_every == 0 or done == total:
            counts = []
            pre_now = pretrain_val(counts)
            chat_now = chat_val_loss(model, chat_val, device, args.eval_batch)
            dis_now = (chat_val_loss(model, distill_val, device, args.eval_batch)
                       if distill_val is not None else None)
            rec = {"event": "val", "step": done, "pretrain_nats": round(pre_now, 4),
                   "pretrain_delta": round(pre_now - pre_base, 4),
                   "pretrain_bpb": round(bits_per_byte(pre_now), 4),
                   "chat_nats": None if chat_now is None else round(chat_now, 4),
                   "distill_nats": None if dis_now is None else round(dis_now, 4)}
            if counts:
                rec["moe_imbalance"] = [round(float(c.max() * len(c) / c.sum()), 3)
                                        for c in counts]
            emit(rec)
            if pre_now - pre_base > args.forget_limit and not lr_reduced:
                lr_peak, lr_reduced = 1e-4, True
                emit({"event": "lr_reduced", "step": done, "pretrain_delta": round(pre_now - pre_base, 4),
                      "reason": f"pretraining loss rose more than {args.forget_limit} nats",
                      "new_lr_peak": lr_peak})
            if dis_now is not None:
                gate_open = pre_now - pre_base <= args.forget_limit
                if track.update(dis_now, done, gate_open):
                    save_atomic({"step": done, "config": model.cfg.dict(),
                                 "state_dict": cpu_state(model), "distill_val_nats": dis_now,
                                 "pretrain_delta": pre_now - pre_base}, out / "best.pt")
                    emit({"event": "best", "step": done, "distill_nats": round(dis_now, 4),
                          "pretrain_delta": round(pre_now - pre_base, 4)})
                if args.stop_on_distill_rise and track.rises >= args.stop_on_distill_rise:
                    emit({"event": "early_stop", "step": done, "distill_nats": round(dis_now, 4),
                          "rises": track.rises, "best_step": track.best_step})
                    stopped_at = done
                    break
            win.mark()

        if done % args.ckpt_every == 0 or done == total:
            save_atomic(resume_state(done), ckpt_path)
            win.mark()

        if breaks.due():
            wall, _, _ = win.read()
            t_train += wall
            save_atomic(resume_state(done), ckpt_path)
            emit({"event": "pause", "step": done, "train_s": round(t_train, 1),
                  "break_s": breaks.for_s})
            breaks.take()
            gpu.window()  # discard the rest so the next GPU window is training only
            win.mark()

    gpu.stop()
    final_pre = pretrain_val()
    final_chat = chat_val_loss(model, chat_val, device, args.eval_batch)
    final_dis = (chat_val_loss(model, distill_val, device, args.eval_batch)
                 if distill_val is not None else None)
    save_atomic({"step": total, "config": model.cfg.dict(), "state_dict": cpu_state(model),
                 "chat_val_nats": final_chat, "distill_val_nats": final_dis,
                 "pretrain_nats_subset": final_pre,
                 "lr_peak": lr_peak}, out / "model.pt")
    wall_total = time.perf_counter() - t0
    summary = {"run": args.run, "steps": total, "tokens": total * args.batch * CTX,
               "chat_target_tokens": target_tokens, "init": str(init),
               "chat_pairs": chat_train.n, "chat_val_pairs": chat_val.n,
               "distill_pairs": None if distill_train is None else distill_train.n,
               "distill_val_pairs": None if distill_val is None else distill_val.n,
               "rows_per_batch": {"distill": n_dis, "chat": n_chat, "pretrain": n_pre},
               "breaks": {"every_s": breaks.every_s, "for_s": breaks.for_s,
                          "taken": breaks.taken},
               "wall_s": round(wall_total, 1), "train_s": round(t_train, 1),
               "tok_s_mean": (round((total - start) * args.batch * CTX / t_train, 1)
                              if t_train else None),
               "cpu_cores_mean": round(float(np.mean(cpu_acc)), 2) if cpu_acc else None,
               "gpu_pct_mean": round(float(np.mean(gpu_acc)), 1) if gpu_acc else None,
               "peak_rss_mb": peak_rss,
               "pretrain_val_base": round(pre_base, 4),
               "pretrain_val_final": round(final_pre, 4),
               "pretrain_delta": round(final_pre - pre_base, 4),
               "chat_val_base": None if chat_base is None else round(chat_base, 4),
               "chat_val_final": None if final_chat is None else round(final_chat, 4),
               "distill_val_base": None if dis_base is None else round(dis_base, 4),
               "distill_val_final": None if final_dis is None else round(final_dis, 4),
               "lr_peak": lr_peak, "lr_reduced": lr_reduced,
               "stopped_at": stopped_at, "best_step": track.best_step,
               "best_distill_nats": None if track.best is None else round(track.best, 4)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    emit({"event": "summary", **summary})


if __name__ == "__main__":
    main()
