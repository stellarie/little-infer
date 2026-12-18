"""Train littlest for E1. Run F is fp32. Run T is ternary QAT. Run M is fp32
with a top-2 routed MoE FFN of 8 experts. Run MINI is little-mini: the same
MoE with a shared expert, hidden 384, 8 layers, and 2 KV heads (MINI_CONFIG).

    uv run --project train python train/train.py --run F
    uv run --project train python train/train.py --run T --matmul torch --device gpu
    uv run --project train python train/train.py --run F --smoke 20
    uv run --project train python train/train.py --run F --matmul vkstep --smoke 20
    uv run --project train python train/train.py --run M --smoke 500

The defaults are ``--device cpu --matmul gemm``. Run T is ternary and the gemm
kernel needs a dense model, so run T needs ``--matmul torch``. Runs M and MINI
need ``--matmul gemm`` or ``torch``. Their training loss adds ``moe_aux`` times the
balance term. The logged train loss is the cross-entropy alone.
``--matmul vkstep`` runs the whole step on the Vulkan device (``vk_step.py``). It
is for run F only. It takes ``--micro`` sequences per device pass, defaulting to
the whole ``--batch``, and it adds the passes into one optimizer step. Its
checkpoints hold the device AdamW moments, so ``--resume`` works, but only from
a checkpoint that ``--matmul vkstep`` wrote. The torch, gemm, and vk paths
resume only from their own checkpoints.
Both runs use the same init seed, data seed, batch, schedule, and token budget.
Only --run changes the forward pass.
"""
import argparse
import json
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

from common import CTX, bits_per_byte, cpu_state, run_dir, save_atomic  # noqa: E402
from data import (IndexLog, Sampler, chunk_count, gather, open_tokens,  # noqa: E402
                  val_subset)
from engine import evaluate, get_device  # noqa: E402
import gemm_autograd  # noqa: E402
from model import Config, Decoder, active_params, count_params, set_matmul  # noqa: E402
from monitor import Window, make_gpu_sampler, rss_mb  # noqa: E402
from optim import ManualAdamW  # noqa: E402
from vk_step import VkStepTrainer, check_config  # noqa: E402

EXIT_DIVERGED = 3

MINI_CONFIG = dict(hidden=384, n_layers=8, n_heads=8, n_kv_heads=2, moe_experts=8,
                   moe_topk=2, moe_ffn=256, moe_shared_ffn=256)


def lr_at(step, total, peak, warmup_frac=0.01, decay_frac=0.10):
    """Linear warmup, constant, then linear decay to zero over the last 10%."""
    warm = max(1, int(total * warmup_frac))
    decay_start = int(total * (1 - decay_frac))
    if step < warm:
        return peak * (step + 1) / warm
    if step >= decay_start:
        return peak * max(0.0, (total - step) / max(1, total - decay_start))
    return peak


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["F", "T", "M", "MINI"])
    ap.add_argument("--tokens", type=float, default=150e6)
    ap.add_argument("--batch", type=int, default=8,
                    help="sequences per optimizer step")
    ap.add_argument("--micro", type=int, default=None,
                    help="sequences per forward pass; GPU memory limit; "
                         "default 4, or the whole --batch for vkstep")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=1234)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--smoke", type=int, default=0,
                    help="run this many steps into runs/smoke_<run>")
    ap.add_argument("--resume", action="store_true",
                    help="continue from ckpt.pt; the checkpoint must come from the same kind of "
                         "run: vkstep, or one of the torch, gemm, and vk paths")
    ap.add_argument("--threads", type=int, default=None,
                    help="torch CPU threads, and kernel threads for --matmul gemm; "
                         "default 2, or one per physical core for gemm")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--device", default="cpu", choices=["gpu", "cpu"],
                    help="default cpu; gpu needs --matmul torch")
    ap.add_argument("--matmul", default="gemm", choices=["torch", "gemm", "vk", "vkstep"],
                    help="linear layers on the little_gemm f32 kernel (CPU only, default), "
                         "or on torch; run T needs torch; vkstep runs the whole step, clip and "
                         "AdamW on the Vulkan device (run F only, torch does eval and checkpoints)")
    ap.add_argument("--vkstep-fp16", action="store_true",
                    help="use FP16 mixed precision for --matmul vkstep")
    ap.add_argument("--tag", default="", help="suffix for the run directory")
    ap.add_argument("--loops", type=int, default=1, help="core loop count")
    ap.add_argument("--loops-min", type=int, default=0,
                    help="if > 0, sample core loops uniformly in [loops_min, loops] per step")
    ap.add_argument("--prelude", type=int, default=0, help="non-looped prelude blocks")
    ap.add_argument("--coda", type=int, default=0, help="non-looped coda blocks")
    ap.add_argument("--loop-inject", action="store_true",
                    help="add prelude output before core loops r > 0")
    ap.add_argument("--loop-norm", action="store_true",
                    help="apply RMSNorm before core loops r > 0")
    ap.add_argument("--loop-bptt", type=int, default=0,
                    help="backprop through only the last k core loops (0 = full BPTT)")
    ap.add_argument("--mla-dim", type=int, default=0,
                    help="FlashMLA latent KV dimension (0 = standard GQA)")
    ap.add_argument("--sparse-topk-blocks", type=int, default=0,
                    help="DeepSelect top-k causal key blocks per query (0 = dense attention)")
    ap.add_argument("--sparse-block-size", type=int, default=32,
                    help="DeepSelect key block size in tokens")
    ap.add_argument("--vocab-size", type=int, default=8192)
    return ap


def main():
    args = build_parser().parse_args()

    vkstep = args.matmul == "vkstep"
    if args.matmul in ("gemm", "vk", "vkstep") and args.device != "cpu":
        sys.exit(f"--matmul {args.matmul} needs --device cpu, not --device {args.device}; "
                 f"the kernels keep torch tensors on the host")
    if args.loops_min < 0 or (args.loops_min > 0 and args.loops_min > args.loops):
        sys.exit(f"--loops-min ({args.loops_min}) must be 0 or in 1..--loops ({args.loops})")
    loop_kw = dict(n_loops=args.loops, n_prelude=args.prelude, n_coda=args.coda,
                   loop_inject=args.loop_inject, loop_norm=args.loop_norm,
                   loop_bptt=args.loop_bptt, mla_dim=args.mla_dim,
                   sparse_topk_blocks=args.sparse_topk_blocks,
                   sparse_block_size=args.sparse_block_size)
    if args.run == "M":
        cfg = Config(vocab_size=args.vocab_size, moe_experts=8, moe_topk=2, moe_ffn=512, moe_aux=0.01, **loop_kw)
    elif args.run == "MINI":
        cfg = Config(vocab_size=args.vocab_size, **MINI_CONFIG, **loop_kw)
    else:
        cfg = Config(vocab_size=args.vocab_size, ternary=args.run == "T", **loop_kw)
    if vkstep:
        try:
            check_config(cfg)
        except ValueError as exc:
            sys.exit(str(exc))
    if args.micro is None:
        args.micro = args.batch if vkstep else 4
    if args.micro < 1 or args.batch % args.micro:
        sys.exit("--batch must be a multiple of --micro, and --micro at least 1")

    if args.device == "cpu":
        # The first backward would otherwise start the ROCm runtime, about 6 s.
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    if args.threads is None:
        args.threads = gemm_autograd.default_threads(args.matmul)
    if args.threads:
        torch.set_num_threads(args.threads)
    out = run_dir(args.run, bool(args.smoke))
    if args.tag:
        out = out.with_name(out.name + "_" + args.tag)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)

    accum = args.batch // args.micro
    tokens_per_step = args.batch * CTX
    total = args.smoke or int(args.tokens // tokens_per_step)
    torch.manual_seed(args.init_seed)
    model = Decoder(cfg).to(device)
    if not vkstep:
        try:
            set_matmul(args.matmul, model)
        except ValueError as exc:
            sys.exit(str(exc))
    gemm_autograd.set_threads(args.threads)
    if args.matmul == "gemm":
        gemm_autograd.keep_memory()
    params = list(model.parameters())
    opt = None if vkstep else ManualAdamW(model.param_groups(args.wd), args.lr, betas=(0.9, 0.95))

    train_tok = open_tokens("train")
    val_tok = open_tokens("val")
    sampler = Sampler(chunk_count(len(train_tok)), args.batch, args.data_seed)
    if total > sampler.steps_available():
        sys.exit(f"{total} steps exceed one epoch ({sampler.steps_available()})")
    val_ids = val_subset(chunk_count(len(val_tok)))
    if args.smoke:
        val_ids = val_ids[:64]
    hash_steps = min(1000, total)
    index_log = IndexLog(hash_steps)
    hash_path = out / "data_hash.json"

    start = 0
    ckpt_path = out / "ckpt.pt"
    saved_opt = None
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        saved_opt = ck.get("opt")
        if saved_opt is None:
            sys.exit(f"{ckpt_path} has no optimizer state; --matmul {args.matmul} cannot resume it")
        from_vkstep = isinstance(saved_opt, dict) and saved_opt.get("kind") == "vkstep"
        if vkstep and not from_vkstep:
            sys.exit(f"{ckpt_path} holds the optimizer state of a torch, gemm, or vk run; "
                     f"--matmul vkstep cannot resume it")
        if from_vkstep and not vkstep:
            sys.exit(f"{ckpt_path} holds the optimizer state of a --matmul vkstep run; "
                     f"resume it with --matmul vkstep")
        # The trainer takes its parameters from the model, so the weights go in first.
        model.load_state_dict(ck["state_dict"])
        if not vkstep:
            opt.load_state_dict(saved_opt)
        start = ck["step"]
        print(f"resumed {ckpt_path} at step {start}", flush=True)
    elif (out / "log.jsonl").exists():
        sys.exit(f"{out}/log.jsonl exists; pass --resume or remove the run dir")

    trainer = None
    if vkstep:
        try:
            trainer = VkStepTrainer(model, args.wd, args.batch, CTX, betas=(0.9, 0.95), eps=1e-8,
                                    micro=args.micro, fp16=args.vkstep_fp16)
        except (ValueError, RuntimeError) as exc:
            sys.exit(str(exc))
        if saved_opt is not None:
            try:
                trainer.load_opt_state(saved_opt)
            except ValueError as exc:
                trainer.close()
                sys.exit(f"{ckpt_path}: {exc}")

    run_cfg = {"run": args.run, "model": cfg.dict(), "params": count_params(model),
               "params_total": count_params(model), "params_active": active_params(model),
               "batch": args.batch, "micro": args.micro, "ctx": CTX, "tokens_per_step": tokens_per_step,
               "total_steps": total, "total_tokens": total * tokens_per_step,
               "lr": args.lr, "wd": args.wd, "clip": args.clip, "betas": [0.9, 0.95],
               "warmup_frac": 0.01, "decay_frac": 0.10, "init_seed": args.init_seed,
               "data_seed": args.data_seed, "val_subset_tokens": len(val_ids) * CTX,
               "device": args.device, "matmul": args.matmul,
               "gemm_threads": args.threads if args.matmul == "gemm" else None,
               "torch": torch.__version__,
               "threads": torch.get_num_threads(), "start_step": start}
    if trainer is not None:
        run_cfg.update(vkstep_attn=trainer.step.attn)
    log_f = open(out / "log.jsonl", "a", buffering=1)

    def emit(rec):
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log_f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    emit({"event": "config", **run_cfg})
    gpu = make_gpu_sampler()
    win = Window()
    losses, gnorms, auxes = [], [], []
    t_train, t_other = 0.0, 0.0
    cores_acc, gpu_acc, sys_acc = [], [], []
    peak_rss = 0.0
    last_val = None
    t_wall0 = time.perf_counter()
    t_mark = time.perf_counter()
    loop_rng = np.random.default_rng(args.data_seed)
    model.train()

    for step in range(start, total):
        lr = lr_at(step, total, args.lr)
        if opt is not None:
            opt.lr = lr
        ids = sampler.indexes(step)
        if step < hash_steps and start == 0:
            index_log.add(ids)
        step_loops = (int(loop_rng.integers(args.loops_min, args.loops + 1))
                      if args.loops_min > 0 else None)
        step_aux = torch.zeros(())
        if trainer is not None:
            try:
                loss_f, gn_f = trainer.train_step(gather(train_tok, ids).numpy(), lr, args.clip)
            except FloatingPointError:
                emit({"event": "diverged", "step": step + 1})
                sys.exit(EXIT_DIVERGED)
            step_loss, gn = torch.tensor(loss_f), torch.tensor(gn_f)
        else:
            opt.zero_grad()
            step_loss = None
            for i in range(accum):
                b = gather(train_tok, ids[i * args.micro:(i + 1) * args.micro]).to(device)
                logits = model(b[:, :-1], n_loops=step_loops) if args.loops_min > 0 else model(b[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size),
                                       b[:, 1:].reshape(-1)) / accum
                ce = loss.detach()
                if cfg.moe_experts:
                    loss = loss + cfg.moe_aux * model.aux_loss / accum
                    step_aux = step_aux + model.aux_loss.detach() / accum
                loss.backward()
                step_loss = ce if step_loss is None else step_loss + ce
            gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step()
        losses.append(step_loss)
        gnorms.append(gn.detach())
        auxes.append(step_aux)
        # One host sync per step bounds the GPU work in flight, and with it GPU memory.
        step_loss.cpu()

        done = step + 1
        if done == 20 and not gpu.running:
            gpu.start()
        if done == hash_steps and start == 0:
            hash_path.write_text(json.dumps(
                {"sha256_first_1000_batch_indexes": index_log.hexdigest(),
                 "steps": hash_steps, "batch": args.batch,
                 "data_seed": args.data_seed}))
        if done % args.log_every == 0 or done == total:
            lv = torch.stack(losses).float().cpu().numpy()
            gv = torch.stack(gnorms).float().cpu().numpy()
            now = time.perf_counter()
            wall, cores, sys_pct = win.read()
            dt = now - t_mark
            t_train += dt
            n_tok = len(lv) * tokens_per_step
            gpu_pct, gpu_mb = gpu.window()
            peak_rss = max(peak_rss, rss_mb())
            rec = {"event": "train", "step": done, "tokens": done * tokens_per_step,
                   "loss": round(float(lv.mean()), 4),
                   "loss_last": round(float(lv[-1]), 4),
                   "gnorm": round(float(gv.mean()), 3),
                   "lr": lr, "tok_s": round(n_tok / dt, 1),
                   "cpu_cores": cores, "sys_cpu_pct": sys_pct,
                   "gpu_pct": gpu_pct, "gpu_mb": gpu_mb, "rss_mb": rss_mb()}
            if cfg.moe_experts:
                rec["aux"] = round(float(torch.stack(auxes).mean()), 4)
            emit(rec)
            if not np.isfinite(lv).all() or lv.max() > 20.0:
                emit({"event": "diverged", "step": done})
                sys.exit(EXIT_DIVERGED)
            if done > 50:
                cores_acc.append(cores)
                sys_acc.append(sys_pct)
                if gpu_pct is not None:
                    gpu_acc.append(gpu_pct)
            losses, gnorms, auxes = [], [], []
            win.mark()
            t_mark = time.perf_counter()

        if done % args.val_every == 0 or done == total:
            t0 = time.perf_counter()
            counts = []
            if trainer is not None:
                total_loss, count = 0.0, 0
                for i in range(0, len(val_ids), args.eval_batch):
                    b = gather(val_tok, val_ids[i:i + args.eval_batch])
                    nll, n = trainer.eval_nll(b[:, :-1].numpy(), b[:, 1:].numpy())
                    total_loss += nll
                    count += n
                vl = last_val = total_loss / max(1, count)
            else:
                vl = last_val = evaluate(model, val_tok, val_ids, device,
                                         batch=args.eval_batch, ctx=CTX, moe_counts=counts)
            rec = {"event": "val", "step": done, "tokens": done * tokens_per_step,
                   "val_nats": round(vl, 4), "val_bpb": round(bits_per_byte(vl), 4),
                   "val_seconds": round(time.perf_counter() - t0, 1)}
            if counts:
                rec["moe_imbalance"] = [round(float(c.max() * len(c) / c.sum()), 3)
                                        for c in counts]
            emit(rec)
            t_other += time.perf_counter() - t0
            t_mark = time.perf_counter()
            win.mark()
        if done % args.ckpt_every == 0 or done == total:
            t0 = time.perf_counter()
            if trainer is not None:
                trainer.sync_to(model)
            ck = {"step": done, "config": cfg.dict(), "state_dict": cpu_state(model),
                  "opt": opt.state_dict() if trainer is None else trainer.opt_state()}
            save_atomic(ck, ckpt_path)
            t_other += time.perf_counter() - t0
            t_mark = time.perf_counter()
            win.mark()

    gpu.stop()
    wall_total = time.perf_counter() - t_wall0
    if last_val is None:
        if trainer is not None:
            total_loss, count = 0.0, 0
            for i in range(0, len(val_ids), args.eval_batch):
                b = gather(val_tok, val_ids[i:i + args.eval_batch])
                nll, n = trainer.eval_nll(b[:, :-1].numpy(), b[:, 1:].numpy())
                total_loss += nll
                count += n
            last_val = total_loss / max(1, count)
        else:
            last_val = evaluate(model, val_tok, val_ids, device,
                                batch=args.eval_batch, ctx=CTX)
    final_val = last_val
    save_atomic({"step": total, "config": cfg.dict(), "state_dict": cpu_state(model),
                 "val_nats_subset": final_val}, out / "model.pt")
    data_hash = None
    if hash_path.exists():
        data_hash = json.loads(hash_path.read_text())["sha256_first_1000_batch_indexes"]
    summary = {"run": args.run, "steps": total, "tokens": total * tokens_per_step,
               "wall_s": round(wall_total, 1), "train_s": round(t_train, 1),
               "other_s": round(t_other, 1),
               "tok_s_mean": round((total - start) * tokens_per_step / t_train, 1)
               if t_train else None,
               "cpu_cores_mean": round(float(np.mean(cores_acc)), 2) if cores_acc else None,
               "sys_cpu_pct_mean": round(float(np.mean(sys_acc)), 1) if sys_acc else None,
               "gpu_pct_mean": round(float(np.mean(gpu_acc)), 1) if gpu_acc else None,
               "peak_rss_mb": peak_rss, "val_nats_subset": round(final_val, 4),
               "data_hash_first_1000": data_hash, "lr": args.lr}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    emit({"event": "summary", **summary})
    if trainer is not None:
        trainer.close()


if __name__ == "__main__":
    main()
