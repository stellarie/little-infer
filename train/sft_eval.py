"""Chat and pretraining validation loss for runs F and any chat run, plus samples.

Run F sees no chat data. Its chat loss is measured after the same embedding
growth that run SFT starts from: the five new rows are the mean of the old rows
and no chat training happens, so the number is a baseline for a model that was
never taught to answer.

The pretraining number is the full validation file, 12,227 chunks of 512
tokens. Run SFT has 8,200 output rows, so its logits are cut to 8,192 before the
cross entropy. That keeps the two runs on the same 8,192-way distribution.

One checkpoint is on the device at a time. Two chat models plus the one-hot loss
product do not fit in the DirectML budget at batch 16, so each phase loads,
measures, and frees its model, and every number is printed as it lands.

    uv run --project train python train/sft_eval.py --run SFT
    uv run --project train python train/sft_eval.py --run SFT --samples
    uv run --project train python train/sft_eval.py --run SFT_MINI \
        --model train/runs/wikien/SFT_MINI/best.pt --samples --review-prompts
    uv run --project train python train/sft_eval.py --run SFT_MINI2 \
        --model train/runs/wikien/SFT_MINI2/best.pt --samples --prompts-file PROMPTS.txt

Every run for which ``common.is_chat_run`` is true gets the chat template.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat  # noqa: E402
import chatformat as fmt  # noqa: E402
import sft  # noqa: E402
from common import CTX, RUNS, TOKENS, bits_per_byte, is_chat_run, run_dir  # noqa: E402
from data import chunk_count, open_tokens, val_subset  # noqa: E402
from engine import get_device  # noqa: E402

BASE_VOCAB = 8192

PROMPTS = [
    "Hi! What is your name?",
    "What is the capital of France?",
    "Tell me a short story about a cat.",
    "What is 2 plus 3?",
    "Why is the sky blue?",
    "Can you give me three fruit names?",
    "How do I make a paper airplane?",
    "What do you like to do for fun?",
    "Write a sentence with the word \"happy\".",
    "Say goodbye to me.",
]

REVIEW_PROMPTS = [
    "How many legs do 4 dogs have?",
    "What is the capital of France?",
    "Why is the sky blue?",
    "Write a short poem about the moon.",
    "Who was Albert Einstein?",
    "If I have 10 apples and eat 3, how many are left?",
    "What is 3 plus 4?",
]
REVIEW_SEED = 0
REVIEW_REP_PENALTY = 1.1


@torch.no_grad()
def forward_logits(model, impl, ids, device):
    """Logits for ``ids[:, :-1]`` from the torch model or from a kernel backend.

    ``ids`` holds a full sequence of ``ctx + 1`` tokens. The kernel path runs one
    full-sequence forward per row, so its RoPE positions start at 0 like torch.
    """
    if impl is None:
        return model(ids[:, :-1].to(device))
    x = ids[:, :-1].numpy()
    return torch.from_numpy(np.stack([impl.logits(row) for row in x]))


@torch.no_grad()
def evaluate_vocab(model, tokens, chunk_ids, device, batch: int = 16, ctx: int = CTX,
                   vocab: int = BASE_VOCAB, impl=None) -> float:
    """Mean cross-entropy over the first ``vocab`` logits, in nats per token."""
    from data import gather
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(chunk_ids), batch):
        b = gather(tokens, chunk_ids[i:i + batch], ctx)
        logits = forward_logits(model, impl, b, device)
        if logits.shape[-1] > vocab:
            logits = logits[..., :vocab]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1).to(device),
            reduction="sum")
        total += float(loss.cpu())
        count += b[:, 1:].numel()
    model.train(was_training)
    return total / count


@torch.no_grad()
def masked_nll(logits, targets, mask):
    """Sum of the masked negative log likelihoods, and the masked position count.

    The training path builds a one-hot because DirectML cannot backpropagate
    ``reduction="none"``; here there is no backward, so the plain reduction uses
    a third of the memory of the one-hot product.
    """
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                          targets.reshape(-1), reduction="none")
    w = mask.reshape(-1).to(nll.dtype)
    return (nll * w).sum(), w.sum()


@torch.no_grad()
def chat_loss(model, chat_set, rows, device, batch: int = 8, impl=None):
    """Mean chat loss over ``rows`` of a chat set, masked to assistant tokens."""
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        ids, mask = chat_set.get(part)
        logits = forward_logits(model, impl, ids, device)
        chat.mask_logits(logits, -1e9)
        nll, n = masked_nll(logits, ids[:, 1:].to(device), mask[:, 1:].to(device))
        total += float(nll.cpu())
        count += int(n.cpu())
    return total / max(1, count)


def load_sft(device, path: Path):
    """Run SFT as a chat model: 8,200 rows and the chat tokenizer."""
    model, tok, ck = chat.load_chat_model(path, device)
    return model, tok, ck


def load_f_chat_head(device, path: Path):
    """Run F with the grown head the SFT start state has, but no chat training."""
    model, ck = chat.load_checkpoint(path, device)
    chat.resize_embedding(model)
    return model.eval(), ck


def sample_replies(model, tok, run: str, device, prompts, n_new: int, temp: float,
                   top_p: float, seed: int, impl=None, rep_penalty: float = 1.0) -> list:
    """One reply per prompt. Run F continues the raw text; a chat run gets the template."""
    out = []
    model.eval()
    for prompt in prompts:
        gen = torch.Generator().manual_seed(seed)
        if is_chat_run(run):
            ids = fmt.chat_prompt(tok, [{"role": "user", "content": prompt}])
            stop = (fmt.END_ID, fmt.EOS_ID)
        else:
            ids = fmt.encode(tok, prompt)
            stop = (fmt.EOS_ID,)
        if impl is None:
            new = list(chat.generate(model, ids, n_new, temp, top_p, gen, stop,
                                     rep_penalty=rep_penalty))
        else:
            new = list(chat.generate_backend(impl, model.cfg.ctx, ids, n_new, temp,
                                             top_p, gen, stop, rep_penalty=rep_penalty))
        text = tok.decode(new)
        if not is_chat_run(run):
            cut = text.find("\n\n")
            text = text if cut < 0 else text[:cut]
        out.append({"prompt": prompt, "reply": text.strip(), "new_tokens": len(new)})
    return out


def pick_prompts(args):
    """The sample prompts, seed, and repetition penalty for these arguments.

    ``--prompts-file`` reads one prompt per non-empty line. It and
    ``--review-prompts`` both sample at the review seed and penalty.
    """
    if args.prompts_file:
        lines = Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
        prompts = [line.strip() for line in lines if line.strip()]
        if not prompts:
            raise SystemExit(f"{args.prompts_file} holds no prompts")
        return prompts, REVIEW_SEED, REVIEW_REP_PENALTY
    if args.review_prompts:
        return REVIEW_PROMPTS, REVIEW_SEED, REVIEW_REP_PENALTY
    return PROMPTS, args.seed, 1.0


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="SFT",
                    help="run name; --model selects the checkpoint. A chat run name "
                         "(see common.is_chat_run) gets the chat template")
    ap.add_argument("--model", default=None,
                    help="checkpoint to measure; default is train/runs/<run>/model.pt")
    ap.add_argument("--device", default=None, choices=["gpu", "cpu"],
                    help="gpu (default for torch) or cpu; gemm is CPU only")
    ap.add_argument("--backend", default="torch", choices=["torch", "gemm"],
                    help="torch evaluation, or numpy plus little_gemm kernels "
                         "(one row at a time, so cap the rows)")
    ap.add_argument("--quant", default="f32", choices=["f32", "q8"],
                    help="weight format for --backend gemm")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chat-batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--subset", action="store_true", help="the fixed 2M-token subset")
    ap.add_argument("--chat-rows", type=int, default=0,
                    help="cap the chat validation rows at the first N; 0 means all")
    ap.add_argument("--samples", action="store_true", help="sample the 10 report prompts")
    ap.add_argument("--review-prompts", action="store_true",
                    help="with --samples, sample the 7 review prompts at seed 0 "
                         "and repetition penalty 1.1")
    ap.add_argument("--prompts-file", type=Path, default=None,
                    help="with --samples, sample each line of this file instead, "
                         "at the review seed and penalty")
    ap.add_argument("--n-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-save", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()

    device_name = args.device or ("cpu" if args.backend == "gemm" else "gpu")
    if args.backend == "gemm" and device_name == "gpu":
        sys.exit("--backend gemm is CPU only; pass --device cpu or drop --device")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = get_device(device_name)
    sft_path = Path(args.model) if args.model else run_dir(args.run) / "model.pt"
    f_path = RUNS / "F" / "model.pt"

    def impl_for(model):
        """The kernel backend for one model, or None for the torch path."""
        if args.backend != "gemm":
            return None
        import backend as backend_mod
        return backend_mod.load(args.run, args.quant, args.threads or 1, model=model)

    val = open_tokens("val")
    n_chunks = chunk_count(len(val))
    chunks = val_subset(n_chunks) if args.subset else list(range(n_chunks))
    split = "val_subset" if args.subset else "val_full"

    res = {"device": device_name, "split": split, "chunks": len(chunks),
           "tokens": len(chunks) * CTX, "run": args.run, "chat_batch": args.chat_batch,
           "backend": args.backend, "quant": args.quant if args.backend == "gemm" else None}
    print(f"split={split} tokens={res['tokens']} device={device_name} "
          f"backend={args.backend}", flush=True)

    t0 = time.perf_counter()
    f_model, f_ck = chat.load_checkpoint(f_path, device)
    f_pre = evaluate_vocab(f_model, val, chunks, device, args.batch, CTX, BASE_VOCAB,
                           impl=impl_for(f_model))
    res["F"] = {"pretrain_nats": f_pre, "pretrain_bpb": bits_per_byte(f_pre),
                "step": f_ck.get("step")}
    print(f"pretraining loss  F   {f_pre:.4f} nats ({bits_per_byte(f_pre):.4f} bpb, "
          f"step {f_ck.get('step')})", flush=True)
    del f_model
    gc.collect()

    sft_model, sft_tok, sft_ck = load_sft(device, sft_path)
    sft_pre = evaluate_vocab(sft_model, val, chunks, device, args.batch, CTX, BASE_VOCAB,
                             impl=impl_for(sft_model))
    res["SFT"] = {"pretrain_nats": sft_pre, "pretrain_bpb": bits_per_byte(sft_pre),
                  "step": sft_ck.get("step")}
    res["pretrain_delta"] = sft_pre - f_pre
    res["pretrain_seconds"] = round(time.perf_counter() - t0, 1)
    print(f"pretraining loss  {args.run:3s} {sft_pre:.4f} nats ({bits_per_byte(sft_pre):.4f} bpb, "
          f"step {sft_ck.get('step')})", flush=True)
    print(f"pretraining delta {args.run} - F = {sft_pre - f_pre:+.4f} nats (limit +0.10)",
          flush=True)

    chat_val = sft.ChatSet(TOKENS / "chat", "val")
    n_rows = chat_val.n if not args.chat_rows else min(args.chat_rows, chat_val.n)
    rows = list(range(n_rows))
    scope = (f"{n_rows} rows" if n_rows == chat_val.n
             else f"first {n_rows} of {chat_val.n} rows")

    t0 = time.perf_counter()
    sft_chat = chat_loss(sft_model, chat_val, rows, device, args.chat_batch,
                         impl=impl_for(sft_model))
    print(f"chat loss on assistant tokens  {args.run} {sft_chat:.4f} nats over {scope}",
          flush=True)
    del sft_model
    gc.collect()

    f_model, _ = load_f_chat_head(device, f_path)
    f_chat = chat_loss(f_model, chat_val, rows, device, args.chat_batch,
                       impl=impl_for(f_model))
    print(f"chat loss on assistant tokens  F (grown head, untrained) "
          f"{f_chat:.4f} nats over {scope}", flush=True)
    res["chat_val"] = {"F_head_only": f_chat, "SFT": sft_chat, "rows": n_rows,
                       "rows_total": chat_val.n, "seconds": round(time.perf_counter() - t0, 1)}

    if args.samples:
        t0 = time.perf_counter()
        prompts, seed, penalty = pick_prompts(args)
        samples = {"prompts": prompts, "temp": args.temp, "top_p": args.top_p,
                   "seed": seed, "max_new": args.n_new, "rep_penalty": penalty,
                   "F": sample_replies(f_model, fmt.load_tokenizer(False), "F", device,
                                       prompts, args.n_new, args.temp, args.top_p,
                                       seed, impl=impl_for(f_model), rep_penalty=penalty)}
        del f_model
        gc.collect()
        sft_model, sft_tok, _ = load_sft(device, sft_path)
        samples["SFT"] = sample_replies(sft_model, sft_tok, args.run, device,
                                        prompts, args.n_new, args.temp, args.top_p,
                                        seed, impl=impl_for(sft_model),
                                        rep_penalty=penalty)
        del sft_model
        gc.collect()
        samples["seconds"] = round(time.perf_counter() - t0, 1)
        res["samples"] = samples
        for i, prompt in enumerate(prompts):
            print(f"--- [{i + 1}] {prompt}\n  F  : {samples['F'][i]['reply']!r}\n"
                  f"  {args.run}: {samples['SFT'][i]['reply']!r}", flush=True)

    if not args.no_save:
        out = run_dir(args.run) / f"eval_{split}_{device_name}.json"
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out}", flush=True)
        if args.samples:
            review = args.review_prompts or args.prompts_file
            name = "samples_review.json" if review else "samples.json"
            sp = run_dir(args.run) / name
            sp.write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"wrote {sp}", flush=True)


if __name__ == "__main__":
    main()
