"""Which quantizer costs the loss? Evaluate finished checkpoints with parts switched off.

    uv run --project train python train/diag_ablate.py

No retraining. Each row is the 2M-token validation subset, in nats per token.
Run T rows show how much of its loss comes from the weights and how much from
the activations. Run F rows show post-training ternarization without QAT.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model as model_mod  # noqa: E402
from common import CTX, RUNS, run_dir  # noqa: E402
from data import chunk_count, open_tokens, val_subset  # noqa: E402
from engine import evaluate, get_device  # noqa: E402
from eval import load_run  # noqa: E402
from quant import act_ste, ternary_weight  # noqa: E402


def with_quant(model, weights: bool, acts: bool):
    """Route every attention and FFN matrix through the chosen quantizers."""
    cfg_on = weights or acts
    for _, mod in model.quant_linears():
        mod.ternary = cfg_on
    model_mod.ternary_weight = ternary_weight if weights else (lambda w: w)
    model_mod.act_ste = act_ste if acts else (lambda x: x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    device = get_device(args.device)
    val = open_tokens("val")
    ids = val_subset(chunk_count(len(val)))
    out = {}
    plan = [
        ("T", "T as trained: ternary weights + int8 activations", True, True),
        ("T", "T weights ternary, activations fp32", True, False),
        ("T", "T shadow weights fp32, activations int8", False, True),
        ("T", "T shadow weights fp32, activations fp32", False, False),
        ("F", "F as trained: fp32 weights and activations", False, False),
        ("F", "F post-training ternary weights, activations fp32", True, False),
        ("F", "F post-training ternary weights + int8 activations", True, True),
    ]
    for run, label, w, a in plan:
        model, _ = load_run(run_dir(run) / "model.pt", device)
        with_quant(model, w, a)
        nats = evaluate(model, val, ids, device, batch=args.batch, ctx=CTX)
        out[label] = nats
        print(f"{nats:.4f}  {label}", flush=True)
    (RUNS / "diag_ablate.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
