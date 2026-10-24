"""Pack run T weights into the gemm t2 format and check them against torch.

    uv run --project train python train/export_t2.py --check
    uv run --project train python train/export_t2.py --run T --out train/runs/T/export.npz

--check compares, on real run T weights and real validation activations:
  1. The torch ternary quantizer against little_t2_quantize, bit for bit.
  2. little_t2_gemm on packed weights against the torch ternary forward
     of the same layer, for a prefill batch and for one decode row.
  3. Whole-model logits and loss with every ternary layer routed through
     little_t2_gemm against the torch ternary forward. The logit error must stay
     within 2x the error of torch fp32 against a float64 reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CTX, GEMM_PY, run_dir  # noqa: E402
from data import chunk_count, gather, open_tokens, val_subset  # noqa: E402
from model import Config, Decoder  # noqa: E402
from quant import ternary_quantize  # noqa: E402

REL_TOL = 1e-4  # of the largest reference value, as in gemm/tests


def load_gemm():
    sys.path.insert(0, str(GEMM_PY))
    import little_gemm
    return little_gemm


def load_model(path: Path) -> Decoder:
    ck = torch.load(path, map_location="cpu")
    model = Decoder(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def pack_weight(ig, w: np.ndarray):
    """Quantize with the C quantizer and pack. Returns (tern, packed, scales)."""
    tern, ws = ig.t2_quantize(np.ascontiguousarray(w, dtype=np.float32))
    return tern, ig.t2_pack(tern), ws


def export_arrays(ig, model: Decoder) -> dict:
    """Arrays for the whole model: packed ternary layers plus fp32 tensors."""
    out = {}
    for name, mod in model.quant_linears():
        w = mod.weight.detach().numpy()
        _, packed, ws = pack_weight(ig, w)
        out[name + ".packed"] = np.asarray(packed)
        out[name + ".scales"] = np.asarray(ws)
        out[name + ".shape"] = np.array(w.shape, dtype=np.int64)
    out["embed"] = model.embed.weight.detach().numpy()
    out["norm"] = model.norm.weight.detach().numpy()
    for i, blk in enumerate(model.blocks):
        out[f"blocks.{i}.n1"] = blk.n1.weight.detach().numpy()
        out[f"blocks.{i}.n2"] = blk.n2.weight.detach().numpy()
    return out


def rel_err(got, ref):
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    return float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30))


class CaptureInputs:
    """Record the input of every ternary layer during one torch forward."""

    def __init__(self, model):
        self.inputs, self.hooks = {}, []
        for name, mod in model.quant_linears():
            self.hooks.append(mod.register_forward_pre_hook(
                lambda m, args, name=name: self.inputs.__setitem__(
                    name, args[0].detach().reshape(-1, args[0].shape[-1]).clone())))

    def close(self):
        for h in self.hooks:
            h.remove()


def check(model_path: Path, n_seq: int = 4, threads: int = 1) -> int:
    ig = load_gemm()
    model = load_model(model_path)
    if not model.cfg.ternary:
        print("FAIL: checkpoint is not a ternary model")
        return 1
    val = open_tokens("val")
    ids = val_subset(chunk_count(len(val)))[:: max(1, 3906 // n_seq)][:n_seq]
    batch = gather(val, ids)
    tokens, targets = batch[:, :-1], batch[:, 1:]
    failures = 0

    cap = CaptureInputs(model)
    with torch.no_grad():
        logits_torch = model(tokens)
    cap.close()
    loss_torch = float(torch.nn.functional.cross_entropy(
        logits_torch.reshape(-1, logits_torch.shape[-1]), targets.reshape(-1)))

    print(f"model {model_path}  tokens {tokens.numel()}  threads {threads}")
    print(f"{'layer':22s} {'shape':>12s} {'code!=':>7s} {'scale!=':>8s} "
          f"{'prefill':>10s} {'decode':>10s}")
    for name, mod in model.quant_linears():
        w = mod.weight.detach()
        n, k = w.shape
        codes, d = ternary_quantize(w)
        tern_c, packed, ws = pack_weight(ig, w.numpy())
        code_bad = int((codes.numpy().astype(np.int8) != tern_c).sum())
        scale_bad = int((d.half().view(torch.int16).numpy().view(np.uint16)
                         != ws).sum())
        # Round trip of the packed bytes.
        if not np.array_equal(ig.t2_unpack(packed, k), tern_c):
            print(f"FAIL {name}: pack/unpack round trip")
            failures += 1
        x = cap.inputs[name]
        with torch.no_grad():
            ref = mod(x).numpy()
        got = ig.t2_gemm(x.numpy(), packed, ws, k, threads)
        e_pre = rel_err(got, ref)
        got1 = ig.t2_gemm(x[:1].numpy(), packed, ws, k, threads)
        e_dec = rel_err(got1, ref[:1])
        print(f"{name:22s} {f'{n}x{k}':>12s} {code_bad:7d} {scale_bad:8d} "
              f"{e_pre:10.2e} {e_dec:10.2e}")
        if code_bad or scale_bad or e_pre > REL_TOL or e_dec > REL_TOL:
            failures += 1

    # Whole model with every ternary layer routed through the C kernel.
    packed_cache = {}
    for name, mod in model.quant_linears():
        _, packed, ws = pack_weight(ig, mod.weight.detach().numpy())
        packed_cache[id(mod)] = (packed, ws, mod.weight.shape[1])

    def gemm_forward(mod, x):
        packed, ws, k = packed_cache[id(mod)]
        y = ig.t2_gemm(x.detach().reshape(-1, k).numpy(), packed, ws, k, threads)
        return torch.from_numpy(y).reshape(*x.shape[:-1], -1)

    originals = {}
    for _, mod in model.quant_linears():
        originals[id(mod)] = mod.forward
        mod.forward = lambda x, mod=mod: gemm_forward(mod, x)
    with torch.no_grad():
        logits_gemm = model(tokens)
    for _, mod in model.quant_linears():
        mod.forward = originals[id(mod)]
    loss_gemm = float(torch.nn.functional.cross_entropy(
        logits_gemm.reshape(-1, logits_gemm.shape[-1]), targets.reshape(-1)))
    # A trained ternary model is chaotic: a 1e-7 float difference can flip an
    # int8 rounding decision downstream. So the whole-model logits are judged
    # against exact-accumulation math (float64), with torch fp32 as the noise floor.
    import torch.nn.functional as F
    from quant import act_ste, ternary_weight

    def fwd64(self, x):
        return F.linear(act_ste(x).double(), ternary_weight(self.weight).double()).float()

    for _, mod in model.quant_linears():
        mod.forward = lambda x, mod=mod: fwd64(mod, x)
    with torch.no_grad():
        logits_ref = model(tokens)
    for _, mod in model.quant_linears():
        mod.forward = originals[id(mod)]
    e_floor = rel_err(logits_torch.numpy(), logits_ref.numpy())
    e_gemm = rel_err(logits_gemm.numpy(), logits_ref.numpy())
    agree = float((logits_gemm.argmax(-1) == logits_torch.argmax(-1)).float().mean())
    d_loss = abs(loss_torch - loss_gemm)
    print(f"whole model: loss torch {loss_torch:.6f}  loss gemm {loss_gemm:.6f}  "
          f"|diff| {d_loss:.2e}")
    print(f"  logit rel err vs float64 reference: torch fp32 {e_floor:.2e}  gemm {e_gemm:.2e}  "
          f"argmax agree torch/gemm {agree:.4f}")
    if d_loss > 1e-3 or e_gemm > 2 * max(e_floor, 1e-6) or agree < 0.98:
        print("FAIL: whole-model forward through little_t2_gemm")
        failures += 1

    print("PASS" if failures == 0 else f"FAIL: {failures} problem(s)")
    return 0 if failures == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="T")
    ap.add_argument("--model", default=None, help="checkpoint; default runs/<run>/model.pt")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None, help="write the packed model to this .npz")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    path = Path(args.model) if args.model else run_dir(args.run) / "model.pt"
    if args.out:
        arrays = export_arrays(load_gemm(), load_model(path))
        np.savez(args.out, **arrays)
        print(f"wrote {args.out}: {sum(a.nbytes for a in arrays.values()) / 1e6:.2f} MB")
    if args.check:
        sys.exit(check(path, threads=args.threads))
    if not args.out:
        ap.error("pass --check or --out")


if __name__ == "__main__":
    main()
