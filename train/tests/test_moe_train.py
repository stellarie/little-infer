"""MoE FFN: the torch module, the grouped gemm bridge, and dense checkpoints.

``test_moe_torch_matches_loop_reference`` checks the torch math against a
per-token fp64 loop. ``test_moe_gemm_grad_parity`` runs the same model through
torch and through the grouped kernel and compares every parameter gradient,
the router included. ``test_dense_checkpoint_loads`` checks that run F still
loads and gives the logits of the revision before the MoE fields existed.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import f2
import model as M

TRAIN = Path(__file__).resolve().parents[1]
RUN_F = TRAIN / "runs" / "wikien" / "F" / "model.pt"
GOLDEN = Path(__file__).with_name("data") / "f_logits_base.json"

SMALL = dict(vocab_size=128, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1, ffn=128,
             ctx=32, moe_experts=8, moe_topk=2, moe_ffn=48, moe_aux=1.0)
RUN_M = dict(vocab_size=512, hidden=256, n_layers=1, n_heads=8, n_kv_heads=1, ffn=1024,
             ctx=64, moe_experts=8, moe_topk=2, moe_ffn=512, moe_aux=0.01)


@pytest.fixture(autouse=True)
def _torch_matmul():
    yield
    M.set_matmul("torch")


def _loop_reference(mlp, x):
    """Per token: softmax, top-k, renormalize, then each expert on its own."""
    h = x.shape[-1]
    flat = x.reshape(-1, h).double()
    router, gate, up, down = (p.detach().double() for p in (mlp.router, mlp.gate, mlp.up, mlp.down))
    probs = (flat @ router.t()).softmax(-1)
    y = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        top = probs[t].topk(mlp.topk)
        weights = top.values / top.values.sum()
        for w, e in zip(weights, top.indices):
            hid = F.silu(gate[e] @ flat[t]) * (up[e] @ flat[t])
            y[t] += w * (down[e] @ hid)
    aux = mlp.experts * sum(
        (torch.bincount(probs.topk(mlp.topk).indices.reshape(-1), minlength=mlp.experts)[e]
         / (flat.shape[0] * mlp.topk)) * probs[:, e].mean()
        for e in range(mlp.experts))
    return y.reshape(x.shape), aux


def test_moe_torch_matches_loop_reference():
    """Acceptance item 3: the run M config builds MoE blocks that match a dense loop."""
    cfg = M.Config(moe_experts=8, moe_topk=2, moe_ffn=512)
    torch.manual_seed(0)
    model = M.Decoder(cfg)
    assert all(isinstance(b.mlp, M.MoE) for b in model.blocks)
    mlp = model.blocks[0].mlp
    assert mlp.router.shape == (8, 256) and mlp.gate.shape == (8, 512, 256)
    assert mlp.up.shape == (8, 512, 256) and mlp.down.shape == (8, 256, 512)
    x = torch.randn(3, 7, 256)
    with torch.no_grad():
        got = mlp(x)
    want, want_aux = _loop_reference(mlp, x)
    torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-6)
    assert float(mlp.aux) == pytest.approx(float(want_aux), rel=1e-5)
    assert int(mlp.counts.sum()) == 3 * 7 * cfg.moe_topk


def test_dense_config_keeps_swiglu_and_aux_zero():
    model = M.Decoder(M.Config(vocab_size=64, hidden=32, n_layers=1, n_heads=2, n_kv_heads=1,
                               ffn=64, ctx=16))
    model(torch.zeros(1, 4, dtype=torch.long))
    assert isinstance(model.blocks[0].mlp, M.SwiGLU)
    assert float(model.aux_loss) == 0.0 and model.moe_counts == []


def test_config_rejects_unsupported_moe():
    with pytest.raises(ValueError):
        M.Config(moe_experts=4, ternary=True, moe_ffn=64)
    with pytest.raises(ValueError):
        M.Config(moe_experts=4, moe_topk=5, moe_ffn=64)
    with pytest.raises(ValueError):
        M.Config(moe_experts=4)


def test_vk_rejects_moe(monkeypatch):
    """The vk path has no MoE kernel, and the error must come before any GPU use."""
    model = M.Decoder(M.Config(**SMALL))
    with pytest.raises(ValueError, match="no MoE"):
        M.set_matmul("vk", model)
    monkeypatch.setattr(M, "MATMUL", "vk")
    with pytest.raises(ValueError, match="no MoE"):
        model.blocks[0].mlp(torch.zeros(1, 2, 64))


def _tokens(vocab, rows, length, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (rows, length + 1), generator=g)


def _grads(cfg_kwargs, kind, b):
    cfg = M.Config(**cfg_kwargs)
    torch.manual_seed(0)
    model = M.Decoder(cfg)
    M.set_matmul(kind, model)
    logits = model(b[:, :-1])
    ce = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1))
    loss = ce + cfg.moe_aux * model.aux_loss
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    return float(loss.detach()), float(model.aux_loss.detach()), grads, model


def _topk_route(mlp, flat):
    """The route before the one-hot rewrite: topk values straight from the autograd graph."""
    probs = F.linear(flat, mlp.router).softmax(-1)
    top_p, top_i = probs.topk(mlp.topk, dim=-1)
    counts = torch.bincount(top_i.reshape(-1), minlength=mlp.experts)
    frac = counts.to(probs.dtype) / top_i.numel()
    aux = mlp.experts * (frac * probs.mean(0)).sum()
    return top_p / top_p.sum(-1, keepdim=True), top_i, aux


def _route_outputs(route, mlp, flat):
    flat = flat.clone().requires_grad_(True)
    mlp.router.grad = None
    out = route(flat)
    gate_w, top_i = out[0], out[1]
    aux = out[2] if len(out) == 3 else mlp.aux
    weights = torch.arange(1, gate_w.numel() + 1, dtype=gate_w.dtype).reshape(gate_w.shape)
    (gate_w * weights).sum().add(3.0 * aux).backward()
    return gate_w.detach(), top_i, aux.detach(), mlp.router.grad.clone(), flat.grad.clone()


@pytest.mark.parametrize("case", ["random", "tied"])
def test_route_matches_topk_reference_bitwise(case):
    """The one-hot route gives the numerics of the topk route, ties included."""
    torch.manual_seed(0)
    mlp = M.MoE(M.Config(**SMALL))
    torch.nn.init.normal_(mlp.router, std=0.5)
    if case == "random":
        flat = torch.randn(24, SMALL["hidden"], generator=torch.Generator().manual_seed(2))
    else:
        flat = torch.zeros(24, SMALL["hidden"])
    got = _route_outputs(mlp.route, mlp, flat)
    want = _route_outputs(lambda x: _topk_route(mlp, x), mlp, flat)
    for name, g, w in zip(("gate", "indices", "aux", "router_grad", "input_grad"), got, want):
        assert torch.equal(g, w), f"{case}: {name} differs from the topk route"


@pytest.mark.parametrize("name,cfg", [("small", SMALL), ("run_m_width", RUN_M)])
def test_moe_gemm_grad_parity(name, cfg):
    """Acceptance item 4: gemm against torch, loss with the auxiliary term, 1e-4."""
    b = _tokens(cfg["vocab_size"], 4, cfg["ctx"] - 1, 7)
    loss_t, aux_t, g_t, _ = _grads(cfg, "torch", b)
    loss_g, aux_g, g_g, model = _grads(cfg, "gemm", b)
    assert aux_t > 0.5 and abs(aux_g - aux_t) < 1e-5
    assert abs(loss_g - loss_t) < 1e-4, f"loss torch {loss_t} gemm {loss_g}"
    assert [n for n in g_t if n.endswith("mlp.router")], "router must be a parameter"
    worst_name, worst = "", 0.0
    for n, want in g_t.items():
        rel = (g_g[n] - want).norm().item() / max(want.norm().item(), 1e-30)
        if rel > worst:
            worst_name, worst = n, rel
        assert want.norm() > 0, f"{n} has no gradient signal"
    assert worst < 1e-4, f"worst relative error {worst:.3e} at {worst_name}"
    slots = 4 * (b.shape[1] - 1) * cfg["moe_topk"]
    assert len(model.moe_counts) == cfg["n_layers"]
    assert all(int(c.sum()) == slots for c in model.moe_counts)


def test_moe_gemm_router_gets_gradient_through_gate_weights():
    """The router gradient with the auxiliary term off comes only from gate_w."""
    cfg = {**SMALL, "moe_aux": 0.0}
    b = _tokens(cfg["vocab_size"], 2, 15, 3)
    _, _, g_t, _ = _grads(cfg, "torch", b)
    _, _, g_g, _ = _grads(cfg, "gemm", b)
    name = "blocks.0.mlp.router"
    assert g_t[name].norm() > 0
    assert (g_g[name] - g_t[name]).norm() / g_t[name].norm() < 1e-4


def test_moe_gemm_loss_tracks_torch_across_optimizer_steps():
    """A packed expert tensor that survives an optimizer step splits the loss paths."""
    from optim import ManualAdamW
    cfg = M.Config(**{**SMALL, "n_layers": 1})
    b = _tokens(cfg.vocab_size, 4, 31, 3)
    losses = {}
    for kind in ("torch", "gemm"):
        torch.manual_seed(0)
        model = M.Decoder(cfg)
        M.set_matmul(kind, model)
        opt = ManualAdamW(model.param_groups(0.1), 3e-2)
        run = []
        for _ in range(6):
            opt.zero_grad()
            logits = model(b[:, :-1])
            loss = (F.cross_entropy(logits.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1))
                    + cfg.moe_aux * model.aux_loss)
            loss.backward()
            opt.step()
            run.append(float(loss.detach()))
        losses[kind] = run
    assert losses["torch"][-1] < losses["torch"][0] - 0.2
    torch.testing.assert_close(torch.tensor(losses["gemm"]), torch.tensor(losses["torch"]),
                               rtol=1e-4, atol=0)


def test_gemm_moe_rejects_wrong_dtype():
    f64 = torch.float64
    with pytest.raises(ValueError):
        M.GemmMoE.apply(torch.zeros(2, 4, dtype=f64), torch.zeros(2, 1, dtype=f64),
                        torch.zeros(2, 1, dtype=torch.long), torch.zeros(2, 3, 4, dtype=f64),
                        torch.zeros(2, 3, 4, dtype=f64), torch.zeros(2, 4, 3, dtype=f64))


def test_load_init_accepts_a_config_without_moe_keys(tmp_path):
    """f2 compares the checkpoint config with Config(); old checkpoints lack moe_*."""
    old = M.Config().dict()
    for key in ("moe_experts", "moe_topk", "moe_ffn", "moe_aux"):
        del old[key]
    path = tmp_path / "model.pt"
    src = M.Decoder(M.Config(vocab_size=8192))
    torch.save({"step": 5, "config": old, "state_dict": src.state_dict()}, path)
    assert f2.load_init(M.Decoder(M.Config()), path) == 5


@pytest.mark.skipif(not (RUN_F.exists() and GOLDEN.exists()),
                    reason="runs/wikien/F/model.pt or the golden logits are not in the tree")
def test_dense_checkpoint_loads():
    """Acceptance item 5: run F loads without moe keys and keeps its logits.

    The golden logits come from the revision before the MoE fields existed.
    """
    golden = json.loads(GOLDEN.read_text())
    if hashlib.sha256(RUN_F.read_bytes()).hexdigest() != golden["sha256"]:
        pytest.skip("runs/wikien/F/model.pt is not the checkpoint the golden logits came from")
    ck = torch.load(RUN_F, map_location="cpu", weights_only=False)
    assert not any(k.startswith("moe_") for k in ck["config"])
    model = M.Decoder(M.Config(**ck["config"]))
    assert model.cfg.moe_experts == 0
    model.load_state_dict(ck["state_dict"])
    model.eval()
    tokens = torch.randint(0, 8192, (1, 48), generator=torch.Generator().manual_seed(golden["tokens_seed"]))
    with torch.no_grad():
        logits = model(tokens)
    got = logits[0][golden["rows"]][:, golden["cols"]]
    torch.testing.assert_close(got, torch.tensor(golden["logits"]), rtol=1e-5, atol=1e-5)


def test_evaluate_sums_expert_counts_over_batches():
    """Run M logs imbalance over the whole val subset, not the last batch."""
    import numpy as np
    from engine import evaluate
    torch.manual_seed(0)
    model = M.Decoder(M.Config(**SMALL)).eval()
    tokens = np.random.default_rng(0).integers(0, 128, size=8 * 33 + 1).astype(np.uint16)
    counts = []
    evaluate(model, tokens, list(range(8)), torch.device("cpu"), batch=3, ctx=32, moe_counts=counts)
    assert len(counts) == SMALL["n_layers"]
    assert all(int(c.sum()) == 8 * 32 * SMALL["moe_topk"] for c in counts)
    plain = evaluate(model, tokens, list(range(8)), torch.device("cpu"), batch=3, ctx=32)
    assert plain == evaluate(model, tokens, list(range(8)), torch.device("cpu"), batch=3, ctx=32,
                             moe_counts=[])


def test_train_parser_accepts_run_m():
    import train
    assert train.build_parser().parse_args(["--run", "M"]).run == "M"


# ---- shared expert and the mini config ----------------------------------

REDUCED_MINI = dict(vocab_size=512, hidden=384, n_layers=2, n_heads=8, n_kv_heads=2, ffn=1024,
                    ctx=64, moe_experts=8, moe_topk=2, moe_ffn=256, moe_shared_ffn=256, moe_aux=0.5)
INIT_GOLDEN = Path(__file__).with_name("data") / "dense_init_base.json"


def test_shared_expert_matches_reference():
    """Acceptance item 1: block output is x + attn + mlp(h) + shared(h), h = n2(x)."""
    torch.manual_seed(0)
    model = M.Decoder(M.Config(**REDUCED_MINI))
    blk = model.blocks[0]
    x = torch.randn(2, 9, 384)
    cos, sin = model.cos[:9], model.sin[:9]
    with torch.no_grad():
        got = blk(x, cos, sin)
        x1 = x + blk.attn(blk.n1(x), cos, sin)
        h = blk.n2(x1)
        routed, _ = _loop_reference(blk.mlp, h)
        gate, up = blk.shared.gate_up.weight.double().split([256, 256], 0)
        shared = (F.silu(h.double() @ gate.t()) * (h.double() @ up.t())) @ blk.shared.down.weight.double().t()
    torch.testing.assert_close(got.double(), x1.double() + routed + shared, rtol=1e-4, atol=1e-6)
    assert shared.abs().max() > 1e-4, "the shared expert must contribute"


def test_shared_expert_init():
    """Acceptance item 2: finite weights at the right scale, dense stream unchanged."""
    cfg = M.Config(**REDUCED_MINI)
    torch.manual_seed(0)
    model = M.Decoder(cfg)
    resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
    for blk in model.blocks:
        for w, want in ((blk.shared.gate_up.weight, 0.02), (blk.shared.down.weight, resid_std)):
            assert torch.isfinite(w).all()
            assert abs(w.std().item() / want - 1) < 0.10
    # Each torch build draws different float bits.
    golden = json.loads(INIT_GOLDEN.read_text())[sys.platform]
    for name, cfg in (("small", M.Config(vocab_size=64, hidden=32, n_layers=2, n_heads=2,
                                         n_kv_heads=1, ffn=64, ctx=16)),
                      ("default", M.Config())):
        torch.manual_seed(0)
        digest = hashlib.sha256()
        for key, t in M.Decoder(cfg).state_dict().items():
            digest.update(key.encode())
            digest.update(t.contiguous().numpy().tobytes())
        assert digest.hexdigest() == golden[name], f"dense init drifted for {name}"


def test_shared_without_experts_is_rejected():
    """Acceptance item 6."""
    with pytest.raises(ValueError):
        M.Config(moe_shared_ffn=64)
    with pytest.raises(ValueError):
        M.Config(moe_experts=0, moe_shared_ffn=64, ffn=64)


def test_mini_config_shape():
    """Acceptance item 3: 27,359,616 total and 13,203,840 active parameters."""
    import train
    model = M.Decoder(M.Config(**train.MINI_CONFIG))
    assert M.count_params(model) == 27_359_616
    assert M.active_params(model) == 13_203_840
    assert model.cfg.hidden // model.cfg.n_heads == 48 and model.cfg.n_kv_heads == 2
    assert all(b.shared is not None for b in model.blocks)


def test_mini_gemm_grad_parity():
    """Acceptance item 4: reduced mini, gemm against torch, every parameter within 1e-4."""
    b = _tokens(REDUCED_MINI["vocab_size"], 4, REDUCED_MINI["ctx"] - 1, 11)
    loss_t, _, g_t, _ = _grads(REDUCED_MINI, "torch", b)
    loss_g, _, g_g, _ = _grads(REDUCED_MINI, "gemm", b)
    assert abs(loss_g - loss_t) < 1e-4
    assert any(".shared." in n for n in g_t)
    worst_name, worst = "", 0.0
    for n, want in g_t.items():
        assert want.norm() > 0, f"{n} has no gradient signal"
        rel = (g_g[n] - want).norm().item() / want.norm().item()
        if rel > worst:
            worst_name, worst = n, rel
    assert worst < 1e-4, f"worst relative error {worst:.3e} at {worst_name}"


def test_forward_cached_matches_full_forward_moe():
    """Acceptance item 5: 16-token prompt plus 4 cached steps on the reduced mini config."""
    import chat
    torch.manual_seed(0)
    model = M.Decoder(M.Config(**REDUCED_MINI)).eval()
    ids = torch.randint(0, REDUCED_MINI["vocab_size"], (1, 20), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        full = model(ids)
    cache = chat.KVCache(model.cfg)
    got = [chat.forward_cached(model, ids[:, :16], cache)]
    got += [chat.forward_cached(model, ids[:, 16 + i:17 + i], cache) for i in range(4)]
    torch.testing.assert_close(torch.cat(got, 1), full, rtol=1e-4, atol=1e-4)
