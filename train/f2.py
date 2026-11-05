"""Continue pretraining run F on LittleCurriculum plus Simple Wikipedia.

Run F2 starts from train/runs/F/model.pt. Every batch of 20 chunks holds 12
from LittleCurriculum and 8 from Simple Wikipedia, so the mix is per batch and
not per epoch: 60 percent curriculum, 40 percent wiki. The schedule is 200
linear warmup steps, constant LR, then linear decay over the last 20 percent.
Both val sets are measured, so the wiki does not hide a regression on
LittleCurriculum.

The run stops at one pass over the wiki stream, or at the wall-time cap when
that is shorter. The cap is planned from the observed rate, so the LR schedule
is fixed before the first step and no mid-run stop breaks it.

A duty cycle (`--pause-every-min 55 --pause-min 5`) saves a checkpoint, rests
the GPU, and continues. The LR schedule depends on the absolute step, so a rest
does not move it.

    uv run --project train python train/f2.py --steps 50
    uv run --project train python train/f2.py --max-hours 5 --pause-every-min 55
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from breaks import Breaks  # noqa: E402
from common import CTX, RUNS, TOKENS, bits_per_byte  # noqa: E402
from data import chunk_count, gather, open_tokens, val_subset  # noqa: E402
from engine import evaluate, get_device  # noqa: E402
from model import Config, Decoder, count_params  # noqa: E402
from monitor import Window, make_gpu_sampler, rss_mb  # noqa: E402
from optim import ManualAdamW  # noqa: E402

CUR_STREAMS = 12
WIKI_STREAMS = 8
BATCH = CUR_STREAMS + WIKI_STREAMS
TOKENS_PER_STEP = BATCH * CTX
WARMUP = 200
DECAY_FRAC = 0.2
WIKI_DIR = TOKENS / "wiki"


def wiki_tokens(split: str) -> np.memmap:
    return np.memmap(WIKI_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


def steps_for_pass(wiki_chunks: int, cur_chunks: int) -> int:
    """Steps in one pass over the wiki stream, bounded by the curriculum stream."""
    return min(wiki_chunks // WIKI_STREAMS, cur_chunks // CUR_STREAMS)


def steps_for_hours(max_hours: float, tok_s: float) -> int:
    return int(max_hours * 3600 * tok_s // TOKENS_PER_STEP)


def lr_at(step: int, total: int, peak: float) -> float:
    """200-step warmup, constant peak, linear decay over the last 20 percent."""
    if step < WARMUP:
        return peak * (step + 1) / WARMUP
    start = int(total * (1 - DECAY_FRAC))
    if step >= start:
        return peak * max(0.0, (total - step) / max(1, total - start))
    return peak


class MixSampler:
    """Step s takes 12 curriculum chunks then 8 wiki chunks, both pre-shuffled.

    The wiki permutation is consumed exactly once, so the run is one pass.
    """

    def __init__(self, cur_chunks: int, wiki_chunks: int, seed: int = 7):
        self.cur = np.random.default_rng(seed).permutation(cur_chunks)
        self.wiki = np.random.default_rng(seed + 1).permutation(wiki_chunks)
        self.steps = steps_for_pass(len(self.wiki), len(self.cur))

    def indexes(self, step: int):
        if step >= self.steps:
            raise IndexError(f"step {step} is past one pass ({self.steps})")
        return (self.cur[step * CUR_STREAMS:(step + 1) * CUR_STREAMS],
                self.wiki[step * WIKI_STREAMS:(step + 1) * WIKI_STREAMS])


def load_init(model, path: Path) -> int:
    """Copy the weights of an earlier run into model. Returns that run's step."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt.get("config") or {}
    if cfg and {**Config().dict(), **cfg} != Config().dict():
        raise SystemExit(f"{path} has config {cfg}, expected {Config().dict()}")
    model.load_state_dict(ckpt["state_dict"])
    return int(ckpt.get("step", 0))


def micro_batches(cur_tok, wiki_tok, cur_ids, wiki_ids, micro: int):
    """Yield (token file, chunk ids) groups of `micro` rows, curriculum first."""
    for tok, ids in ((cur_tok, cur_ids), (wiki_tok, wiki_ids)):
        for i in range(0, len(ids), micro):
            yield tok, ids[i:i + micro]


def plan(wiki_chunks: int, cur_chunks: int, max_hours: float, tok_s: float, steps: int) -> dict:
    """Pick the step count: one wiki pass, or the wall-time cap when shorter."""
    by_pass = steps_for_pass(wiki_chunks, cur_chunks)
    by_hours = steps_for_hours(max_hours, tok_s)
    total = steps or min(by_pass, by_hours)
    if total > by_pass:
        raise SystemExit(f"{total} steps exceed one wiki pass ({by_pass})")
    return {"steps": total, "steps_by_pass": by_pass, "steps_by_hours": by_hours,
            "tokens": total * TOKENS_PER_STEP,
            "wiki_tokens": total * WIKI_STREAMS * CTX,
            "curriculum_tokens": total * CUR_STREAMS * CTX,
            "planned_hours_at_rate": round(total * TOKENS_PER_STEP / tok_s / 3600, 2)}


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=str(RUNS / "F" / "model.pt"))
    ap.add_argument("--out", default=str(RUNS / "F2"))
    ap.add_argument("--steps", type=int, default=0, help="0 plans from the wiki pass and the cap")
    ap.add_argument("--max-hours", type=float, default=5.0)
    ap.add_argument("--tok-s", type=float, default=11222.0,
                    help="measured tokens per second, used to plan the step cap")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--data-seed", type=int, default=7)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pause-every-min", type=float, default=0.0,
                    help="rest after this many minutes of training; 0 disables")
    ap.add_argument("--pause-min", type=float, default=5.0, help="rest length")
    args = ap.parse_args()
    if BATCH % args.micro:
        sys.exit(f"--micro must divide {BATCH}")

    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    breaks = Breaks(args.pause_every_min * 60, args.pause_min * 60)

    cur_tr = open_tokens("train")
    cur_va = open_tokens("val")
    wiki_tr = wiki_tokens("train")
    wiki_va = wiki_tokens("val")
    sampler = MixSampler(chunk_count(len(cur_tr)), chunk_count(len(wiki_tr)), args.data_seed)
    plan_ = plan(chunk_count(len(wiki_tr)), chunk_count(len(cur_tr)),
                 args.max_hours, args.tok_s, args.steps)
    total = plan_["steps"]

    cfg = Config()
    model = Decoder(cfg).to(device)
    init_step = load_init(model, Path(args.init))
    opt = ManualAdamW(model.param_groups(args.wd), args.lr, betas=(0.9, 0.95))

    cur_val_ids = val_subset(chunk_count(len(cur_va)))
    wiki_val_ids = val_subset(chunk_count(len(wiki_va)))
    ckpt_path = out / "ckpt.pt"
    start = 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        print(f"resumed {ckpt_path} at step {start}", flush=True)
    elif (out / "log.jsonl").exists():
        sys.exit(f"{out}/log.jsonl exists; pass --resume or remove the run dir")

    run_cfg = {"run": "F2", "model": cfg.dict(), "params": count_params(model),
               "init": args.init, "init_step": init_step, "mix": [CUR_STREAMS, WIKI_STREAMS],
               "batch": BATCH, "micro": args.micro, "ctx": CTX,
               "tokens_per_step": TOKENS_PER_STEP, "plan": plan_,
               "total_steps": total, "lr": args.lr, "warmup": WARMUP,
               "decay_frac": DECAY_FRAC, "wd": args.wd, "clip": args.clip,
               "data_seed": args.data_seed, "device": args.device,
               "pause_every_s": round(args.pause_every_min * 60, 1),
               "pause_s": round(args.pause_min * 60, 1),
               "torch": torch.__version__, "threads": torch.get_num_threads(),
               "curriculum_tokens": len(cur_tr), "wiki_tokens": len(wiki_tr),
               "start_step": start}
    log_f = open(out / "log.jsonl", "a", buffering=1)

    def emit(rec: dict) -> None:
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log_f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    emit({"event": "config", **run_cfg})
    gpu = make_gpu_sampler()
    win = Window()
    losses, gnorms = [], []
    t_train = 0.0
    peak_rss = 0.0
    t_wall0 = time.perf_counter()
    t_mark = time.perf_counter()
    model.train()

    for step in range(start, total):
        opt.lr = lr_at(step, total, args.lr)
        cur_ids, wiki_ids = sampler.indexes(step)
        opt.zero_grad()
        groups = list(micro_batches(cur_tr, wiki_tr, cur_ids, wiki_ids, args.micro))
        step_loss = None
        for tok, ids in groups:
            b = gather(tok, ids).to(device)
            logits = model(b[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size),
                                   b[:, 1:].reshape(-1)) / len(groups)
            loss.backward()
            step_loss = loss.detach() if step_loss is None else step_loss + loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()), args.clip)
        opt.step()
        losses.append(step_loss)
        gnorms.append(gn.detach())
        step_loss.cpu()

        done = step + 1
        if done == 20 and not gpu.running:
            gpu.start()
        if done % args.log_every == 0 or done == total:
            lv = torch.stack(losses).float().cpu().numpy()
            gv = torch.stack(gnorms).float().cpu().numpy()
            wall, cores, sys_pct = win.read()
            dt = time.perf_counter() - t_mark
            t_train += dt
            gpu_pct, gpu_mb = gpu.window()
            peak_rss = max(peak_rss, rss_mb())
            emit({"event": "train", "step": done, "tokens": done * TOKENS_PER_STEP,
                  "loss": round(float(lv.mean()), 4), "loss_last": round(float(lv[-1]), 4),
                  "gnorm": round(float(gv.mean()), 3), "lr": opt.lr,
                  "tok_s": round(len(lv) * TOKENS_PER_STEP / dt, 1),
                  "cpu_cores": cores, "sys_cpu_pct": sys_pct,
                  "gpu_pct": gpu_pct, "gpu_mb": gpu_mb, "rss_mb": rss_mb()})
            if not np.isfinite(lv).all() or lv.max() > 20.0:
                emit({"event": "diverged", "step": done})
                save_atomic({"step": done, "config": cfg.dict(),
                             "state_dict": cpu_state(model), "opt": opt.state_dict()},
                            ckpt_path)
                sys.exit(3)
            losses, gnorms = [], []
            win.mark()
            t_mark = time.perf_counter()

        if done % args.val_every == 0 or done == total:
            t0 = time.perf_counter()
            cur_nats = evaluate(model, cur_va, cur_val_ids, device, batch=args.eval_batch, ctx=CTX)
            wiki_nats = evaluate(model, wiki_va, wiki_val_ids, device, batch=args.eval_batch, ctx=CTX)
            emit({"event": "val", "step": done, "tokens": done * TOKENS_PER_STEP,
                  "cur_val_nats": round(cur_nats, 4), "cur_val_bpb": round(bits_per_byte(cur_nats), 4),
                  "wiki_val_nats": round(wiki_nats, 4), "wiki_val_bpb": round(bits_per_byte(wiki_nats), 4),
                  "val_seconds": round(time.perf_counter() - t0, 1)})
            t_mark = time.perf_counter()
            win.mark()
        if done % args.ckpt_every == 0 or done == total:
            save_atomic({"step": done, "config": cfg.dict(), "state_dict": cpu_state(model),
                         "opt": opt.state_dict()}, ckpt_path)
            t_mark = time.perf_counter()
            win.mark()

        if breaks.due():
            t_train += time.perf_counter() - t_mark
            save_atomic({"step": done, "config": cfg.dict(), "state_dict": cpu_state(model),
                         "opt": opt.state_dict()}, ckpt_path)
            emit({"event": "pause", "step": done, "tokens": done * TOKENS_PER_STEP,
                  "train_s": round(t_train, 1), "break_s": breaks.for_s})
            breaks.take()
            gpu.window()  # discard the rest so the next GPU window is training only
            win.mark()
            t_mark = time.perf_counter()

    t_train += time.perf_counter() - t_mark
    gpu.stop()
    wall_total = time.perf_counter() - t_wall0
    cur_nats = evaluate(model, cur_va, cur_val_ids, device, batch=args.eval_batch, ctx=CTX)
    wiki_nats = evaluate(model, wiki_va, wiki_val_ids, device, batch=args.eval_batch, ctx=CTX)
    save_atomic({"step": total, "config": cfg.dict(), "state_dict": cpu_state(model),
                 "cur_val_nats": cur_nats, "wiki_val_nats": wiki_nats}, out / "model.pt")
    summary = {"run": "F2", "steps": total, "tokens": total * TOKENS_PER_STEP,
               "wiki_tokens": total * WIKI_STREAMS * CTX,
               "curriculum_tokens": total * CUR_STREAMS * CTX,
               "wall_s": round(wall_total, 1), "train_s": round(t_train, 1),
               "tok_s_mean": round((total - start) * TOKENS_PER_STEP / t_train, 1) if t_train else None,
               "peak_rss_mb": peak_rss, "lr": args.lr, "init": args.init,
               "cur_val_nats": round(cur_nats, 4), "cur_val_bpb": round(bits_per_byte(cur_nats), 4),
               "wiki_val_nats": round(wiki_nats, 4), "wiki_val_bpb": round(bits_per_byte(wiki_nats), 4),
               "breaks": {"every_s": breaks.every_s, "for_s": breaks.for_s,
                          "taken": breaks.taken},
               "plan": plan_}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    emit({"event": "summary", **summary})


if __name__ == "__main__":
    main()
