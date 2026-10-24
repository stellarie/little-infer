"""Phase D: sample run DISTILL replies and classify their failures.

Mechanical classes are decided by rules, in this order:

    cut off       the reply stopped at the token limit without end of text
    format break  markup: a backtick, #, bold, a list marker, a table, <|
    repetition    a word 4-gram three times, or one long sentence twice

Everything else is marked ``review``. A human labels those correct, on topic but
wrong fact, or off topic, because no local judge can do that honestly.

    uv run --project train python train/distill_failures.py --run DISTILL --n 200
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat  # noqa: E402
import chatformat as fmt  # noqa: E402
from common import CTX, RUNS  # noqa: E402
from engine import get_device  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
PROMPTS = DATA / "raw" / "distill" / "prompts.jsonl"

REPORT_PROMPTS = [
    "Hi! What is your name?",
    "What is the capital of France?",
    "Tell me a short story about a cat.",
    "What is 2 plus 3?",
    "Why is the sky blue?",
    "Can you give me three fruit names?",
    "How do I make a paper airplane?",
    "What do you like to do for fun?",
    'Write a sentence with the word "happy".',
    "Say goodbye to me.",
    "What is the color of the sky?",
]

FORMAT_RE = re.compile(r"`|^[ \t]*#|\*\*|^[ \t]*(?:[-*+\u2022]|\d+[.)])\s|\|.*\||<\|",
                       re.MULTILINE)


def four_grams(words):
    return Counter(tuple(words[i:i + 4]) for i in range(len(words) - 3))


def repeated(answer: str) -> bool:
    """A 4-gram three times, or one sentence of 8 words or more twice."""
    words = answer.lower().split()
    grams = four_grams(words)
    if grams and grams.most_common(1)[0][1] >= 3:
        return True
    sentences = [s.strip().lower() for s in re.split(r"[.!?]+", answer) if len(s.split()) >= 8]
    return any(count >= 2 for count in Counter(sentences).values())


def stopped_early(new, n_new: int) -> bool:
    """True when generation ended before the limit, so it met a stop token."""
    return len(new) < n_new


def classify(answer: str, stopped: bool) -> str:
    if not stopped:
        return "cut off"
    if FORMAT_RE.search(answer):
        return "format break"
    if repeated(answer):
        return "repetition"
    return "review"


def reclassify(rows, max_new: int) -> list:
    """Set ``stopped`` from the token count and ``cls`` from the current rules.

    A saved row keeps the reply and its token count, so a rule fix can be replayed
    without the model and without the GPU.
    """
    out = []
    for row in rows:
        row = dict(row)
        row["stopped"] = int(row.get("new_tokens") or 0) < max_new
        row["cls"] = classify(row["reply"], row["stopped"])
        out.append(row)
    return out


def sample_val(rows, n: int, seed: int, is_val) -> list:
    """`n` prompts from the validation side of the prompts file, in a stable order."""
    val = [r for r in rows if is_val(r["id"])]
    if len(val) <= n:
        return val
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(val), size=n, replace=False)
    return [val[i] for i in sorted(picked)]


def build_prompts(explicit, sample) -> list:
    """Prompts to run: an explicit file, or the report prompts plus a sample."""
    if explicit is not None:
        return [{"prompt": r["prompt"], "source": r.get("kind") or r.get("source") or "eval",
                 "report": False, "reference": r.get("reference"),
                 "accept": list(r.get("accept") or [])}
                for r in explicit]
    return ([{"prompt": p, "source": "report", "report": True} for p in REPORT_PROMPTS]
            + [{"prompt": r["prompt"], "source": r.get("source"), "report": False}
               for r in sample])


def generate_replies(model, tok, device, prompts, n_new, temp, top_p, seed,
                     impl=None) -> list:
    out = []
    model.eval()
    for row in prompts:
        ids = fmt.chat_prompt(tok, [{"role": "user", "content": row["prompt"]}])
        gen = torch.Generator().manual_seed(seed)
        if impl is None:
            new = list(chat.generate(model, ids, n_new, temp, top_p, gen,
                                     (fmt.END_ID, fmt.EOS_ID)))
        else:
            new = list(chat.generate_backend(impl, model.cfg.ctx, ids, n_new, temp,
                                             top_p, gen, (fmt.END_ID, fmt.EOS_ID)))
        stopped = stopped_early(new, n_new)
        saved = {"prompt": row["prompt"], "source": row.get("source"),
                 "report": bool(row.get("report")), "reply": tok.decode(new).strip(),
                 "new_tokens": len(new), "stopped": stopped}
        if row.get("reference") is not None:
            saved["reference"] = row["reference"]
            saved["accept"] = list(row.get("accept") or [])
        out.append(saved)
    return out


def hand_labels(path) -> dict:
    """Map (prompt, reply) to the hand class an earlier failures file recorded."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        label = row.get("cls_semantic")
        if label:
            out[(row.get("prompt"), row.get("reply"))] = label
    return out


def grade_rows(rows, hand=None) -> None:
    """Set ``cls_semantic`` from the answer key, then from an earlier hand label.

    The matcher decides ``correct``. A reply that is byte-identical to one an
    earlier run had already read by hand keeps that label, so only new replies
    and new accepted answers need a human. Everything else stays ``review``.
    """
    if str(DATA) not in sys.path:
        sys.path.append(str(DATA))
    import eval_basic  # noqa: E402  (appended, so it cannot shadow train/common)

    hand = hand or {}
    for row in rows:
        reference = row.get("reference")
        if reference is None:
            continue
        matched = eval_basic.matches(row["reply"], reference, row.get("accept"))
        old = hand.get((row.get("prompt"), row.get("reply")))
        if matched or old == "correct":
            row["cls_semantic"] = "correct"
        elif old in ("wrong fact", "off topic"):
            row["cls_semantic"] = old
        else:
            row["cls_semantic"] = "review"


def summarize(rows) -> dict:
    counts = Counter(r["cls"] for r in rows)
    examples = {}
    for cls in counts:
        examples[cls] = [r["reply"] for r in rows if r["cls"] == cls][:3]
    return {"counts": dict(counts), "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="DISTILL")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=200, help="validation prompts to sample")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default=None, choices=["dml", "cpu"],
                    help="dml (default for torch) or cpu; gemm is CPU only")
    ap.add_argument("--backend", default="torch", choices=["torch", "gemm"],
                    help="torch decoding, or numpy plus little_gemm kernels")
    ap.add_argument("--quant", default="f32", choices=["f32", "q8"],
                    help="weight format for --backend gemm")
    ap.add_argument("--threads", type=int, default=4,
                    help="CPU threads; the light-load rule allows four")
    ap.add_argument("--prompts", default=None,
                    help="JSONL with prompt/reference rows; skips validation sampling")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reclassify", default=None,
                    help="replay a saved failures.jsonl through the current rules; no model, no GPU")
    ap.add_argument("--grade", action="store_true",
                    help="grade replies against reference and accept, and count the classes")
    ap.add_argument("--labels-from", default=None,
                    help="earlier failures.jsonl whose hand labels apply to identical replies")
    args = ap.parse_args()

    device_name = args.device or ("cpu" if args.backend == "gemm" else "dml")
    if args.backend == "gemm" and device_name == "dml":
        sys.exit("--backend gemm is CPU only; pass --device cpu or drop --device")

    model_path = Path(args.model) if args.model else RUNS / args.run / "model.pt"
    out_dir = Path(args.out) if args.out else model_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reclassify:
        saved = [json.loads(line) for line in Path(args.reclassify).read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        saved = reclassify(saved, args.max_new)
        result = summarize(saved)
        result.update({"run": args.run, "model": str(model_path), "reclassify": str(args.reclassify),
                       "rows": len(saved)})
        (out_dir / "failures.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2), flush=True)
        return

    torch.set_num_threads(max(1, args.threads))
    explicit, sample = None, []
    if args.prompts:
        explicit = [json.loads(line) for line in
                    Path(args.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        sys.path.insert(0, str(DATA))
        import distill_tokens  # noqa: E402  (needs data/ on the path, not train/common)

        rows = [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        sample = sample_val(rows, args.n, args.seed + 1, distill_tokens.is_val)
    prompts = build_prompts(explicit, sample)

    device = get_device(device_name)
    model, tok, _ = chat.load_chat_model(model_path, device)
    impl = None
    if args.backend == "gemm":
        import backend as backend_mod
        impl = backend_mod.load(args.run, args.quant, args.threads, model=model)
    t0 = time.perf_counter()
    replies = generate_replies(model, tok, device, prompts, args.max_new,
                               args.temp, args.top_p, args.seed, impl=impl)
    for row in replies:
        row["cls"] = classify(row["reply"], row["stopped"])
    if args.grade:
        grade_rows(replies, hand_labels(args.labels_from) if args.labels_from else None)
    result = summarize(replies)
    result.update({"run": args.run, "model": str(model_path), "sampled_val": len(sample),
                   "report_prompts": len(REPORT_PROMPTS) if explicit is None else 0,
                   "prompts_file": str(args.prompts) if args.prompts else None,
                   "seconds": round(time.perf_counter() - t0, 1),
                   "device": device_name, "backend": args.backend,
                   "quant": args.quant if args.backend == "gemm" else None,
                   "threads": args.threads,
                   "temp": args.temp, "top_p": args.top_p, "max_new": args.max_new})
    if args.grade:
        result["semantic_counts"] = dict(Counter(
            r["cls_semantic"] for r in replies if r.get("cls_semantic")))
    (out_dir / "failures.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in replies) + "\n", encoding="utf-8")
    (out_dir / "failures.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2), flush=True)
    for cls, texts in result["examples"].items():
        print(f"\n{cls}: {len(texts)} examples", flush=True)
        for text in texts:
            print("  -", text.replace("\n", " ")[:200], flush=True)


if __name__ == "__main__":
    main()
