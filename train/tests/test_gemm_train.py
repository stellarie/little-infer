"""Gradient parity and the two command guards for ``--matmul gemm``.

The parity test runs one DISTILL3 mixed batch through the full Decoder twice,
once with torch linear layers and once with the f32 kernel, and compares every
parameter gradient. It catches a wrong backward transpose, a wrong shape, and a
non-contiguous input that reaches the kernel.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TRAIN = Path(__file__).resolve().parents[1]
TOKENS = TRAIN.parent / "data" / "tokens"
BEST = TRAIN / "runs" / "DISTILL3" / "best.pt"
CTX = 512

import chat
import model as M
from gemm_autograd import GemmLinear
from sft import ChatSet, EpochOrder, masked_loss, mixed_batch3


@pytest.fixture(autouse=True)
def _torch_matmul():
    yield
    M.set_matmul("torch")


def _model():
    ck = torch.load(BEST, map_location="cpu", weights_only=False)
    model = M.Decoder(M.Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    chat.resize_embedding(model)
    return model


def _batch():
    """The first DISTILL3 mixed batch: 8 distill, 12 chat, 12 plus 8 pretraining."""
    chat_train = ChatSet(TOKENS / "chat", "train")
    distill = ChatSet(TOKENS / "distill", "train")
    keep = np.load(TOKENS / "distill" / "chat_keep_nosmoltalk.npy").astype(np.int64)
    tokens = np.memmap(TOKENS / "train.bin", dtype=np.uint16, mode="r")
    tokens2 = np.memmap(TOKENS / "wiki" / "train.bin", dtype=np.uint16, mode="r")
    dis_rows = EpochOrder(distill.n, 1236).take(8)
    chat_rows = keep[EpochOrder(int(keep.size), 1234).take(12)]
    pre_rows = EpochOrder((len(tokens) - 1) // CTX, 1235).take(12)
    pre2_rows = EpochOrder((len(tokens2) - 1) // CTX, 1237).take(8)
    return mixed_batch3(distill, dis_rows, chat_train, chat_rows, tokens, pre_rows,
                        tokens2=tokens2, pre_rows2=pre2_rows)


def _grads(model, x, y, m):
    model.zero_grad(set_to_none=True)
    logits = model(x)
    chat.mask_logits(logits, -1e9)
    loss = masked_loss(logits, y, m)
    loss.backward()
    return float(loss.detach()), {n: p.grad.detach().clone()
                                  for n, p in model.named_parameters()}


def test_gemm_linear_forward_and_backward_match_torch():
    torch.manual_seed(0)
    x0, w0 = torch.randn(2, 3, 256), torch.randn(384, 256)
    xa, wa = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ya = torch.nn.functional.linear(xa, wa)
    ga = torch.autograd.grad(ya.pow(2).sum(), (xa, wa))
    xb, wb = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yb = GemmLinear.apply(xb, wb)
    gb = torch.autograd.grad(yb.pow(2).sum(), (xb, wb))
    assert torch.allclose(ya, yb, rtol=1e-5, atol=1e-5)
    for want, got in zip(ga, gb):
        assert (want - got).norm() / want.norm() < 1e-5


def test_gemm_linear_rejects_non_cpu_and_wrong_dtype():
    with pytest.raises(ValueError):
        GemmLinear.apply(torch.zeros(2, 4, dtype=torch.float64), torch.zeros(3, 4))
    with pytest.raises(ValueError):
        GemmLinear.apply(torch.zeros(2, 5), torch.zeros(3, 4))


@pytest.mark.skipif(not (BEST.exists() and (TOKENS / "train.bin").exists()),
                    reason="runs/DISTILL3/best.pt or data/tokens is not in the tree")
def test_grad_parity():
    """Acceptance item 2: every parameter gradient within relative error 1e-4."""
    x, y, m = _batch()
    torch.set_num_threads(4)
    loss_t, g_t = _grads(_model(), x, y, m)
    model = _model()
    M.set_matmul("gemm", model)
    loss_g, g_g = _grads(model, x, y, m)
    assert abs(loss_g - loss_t) < 1e-3, f"loss torch {loss_t} gemm {loss_g}"
    worst_name, worst = "", 0.0
    for name, want in g_t.items():
        rel = (g_g[name] - want).norm().item() / max(want.norm().item(), 1e-30)
        if rel > worst:
            worst_name, worst = name, rel
    assert worst < 1e-4, f"worst relative error {worst:.3e} at {worst_name}"


def _tokens_batch(vocab, rows, length, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (rows, length + 1), generator=g)


def _rel_errors(want, got):
    return {name: (got[name] - w).norm().item() / max(w.norm().item(), 1e-30)
            for name, w in want.items()}


def test_f_config_grad_parity():
    """Acceptance item 2: run F config, every parameter gradient within 1e-4.

    Catches a wrong transpose, a stale pack, and a wrong tied-head gradient.
    The embedding gradient sums the lookup path and the head path.
    """
    b = _tokens_batch(M.Config().vocab_size, 4, 511, 7)
    grads = {}
    for kind in ("torch", "gemm"):
        torch.manual_seed(0)
        model = M.Decoder(M.Config())
        M.set_matmul(kind, model)
        loss = torch.nn.functional.cross_entropy(
            model(b[:, :-1]).reshape(-1, model.cfg.vocab_size), b[:, 1:].reshape(-1))
        loss.backward()
        grads[kind] = (float(loss.detach()), {n: p.grad.clone() for n, p in model.named_parameters()})
    assert abs(grads["gemm"][0] - grads["torch"][0]) < 1e-4
    errs = _rel_errors(grads["torch"][1], grads["gemm"][1])
    worst = max(errs, key=errs.get)
    assert errs[worst] < 1e-4, f"worst relative error {errs[worst]:.3e} at {worst}"


def test_loss_tracks_torch_across_optimizer_steps():
    """Catches a packed weight that survives an optimizer step.

    A stale pack leaves the forward on the old weights, so the loss path splits
    from torch after the first update.
    """
    from optim import ManualAdamW
    cfg = M.Config(vocab_size=512, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1,
                   ffn=128, ctx=64)
    b = _tokens_batch(cfg.vocab_size, 4, 63, 3)
    losses = {}
    for kind in ("torch", "gemm"):
        torch.manual_seed(0)
        model = M.Decoder(cfg)
        M.set_matmul(kind, model)
        opt = ManualAdamW(model.param_groups(0.1), 3e-2)
        run = []
        for _ in range(6):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                model(b[:, :-1]).reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
            run.append(float(loss.detach()))
        losses[kind] = run
    assert losses["torch"][-1] < losses["torch"][0] - 0.2
    np.testing.assert_allclose(losses["gemm"], losses["torch"], rtol=1e-4)


def _run(*args):
    return subprocess.run([sys.executable, str(TRAIN / "sft.py"), *args],
                          cwd=TRAIN.parent, capture_output=True, text=True)


def test_device_guard():
    """Acceptance item 4: gemm with the GPU exits and names --device cpu."""
    r = _run("--matmul", "gemm", "--device", "gpu")
    assert r.returncode != 0
    assert "--device cpu" in r.stdout + r.stderr


def test_ternary_guard(tmp_path):
    """Acceptance item 5: a ternary checkpoint cannot train through gemm."""
    cfg = M.Config(vocab_size=64, hidden=32, n_layers=1, n_heads=2, n_kv_heads=1,
                   ffn=64, ctx=64, ternary=True)
    path = tmp_path / "ternary.pt"
    torch.save({"config": cfg.dict(), "state_dict": M.Decoder(cfg).state_dict()}, path)
    r = _run("--init", str(path), "--out", str(tmp_path / "run"),
             "--device", "cpu", "--matmul", "gemm", "--steps", "1")
    assert r.returncode != 0
    assert "ternary training stays on torch" in r.stdout + r.stderr
