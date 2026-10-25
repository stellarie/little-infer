"""Gradient parity, routing, and weight-cache checks for ``--matmul vk``.

The parity and cache tests need a Vulkan device and skip with the driver error
otherwise. The routing and guard tests need none.
``vk_autograd`` loads before torch: it preloads the system libdrm that RADV needs.
"""
import pytest

vk_autograd = pytest.importorskip("vk_autograd")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import model as M  # noqa: E402
from vk_autograd import VkLinear  # noqa: E402


@pytest.fixture(scope="module")
def vk():
    err = vk_autograd.device_error()
    if err:
        pytest.skip(f"no usable Vulkan device: {err} (torch before vk_autograd also causes this)")
    yield vk_autograd
    vk_autograd.close()


@pytest.fixture(autouse=True)
def _torch_matmul():
    yield
    M.set_matmul("torch")


def _tokens_batch(vocab, rows, length, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (rows, length + 1), generator=g)


def _loss(model, b):
    return torch.nn.functional.cross_entropy(
        model(b[:, :-1]).reshape(-1, model.cfg.vocab_size), b[:, 1:].reshape(-1))


def _grads(cfg, kind, b):
    torch.manual_seed(0)
    model = M.Decoder(cfg)
    M.set_matmul(kind, model)
    loss = _loss(model, b)
    loss.backward()
    return float(loss.detach()), {n: p.grad.clone() for n, p in model.named_parameters()}


def _rel_errors(want, got):
    return {name: (got[name] - w).norm().item() / max(w.norm().item(), 1e-30)
            for name, w in want.items()}


def test_f_config_grad_parity(vk):
    """Acceptance item 2: run F config, every parameter gradient within 1e-4.

    Catches a wrong transpose, a wrong padding, and a wrong tied-head gradient.
    The embedding gradient sums the lookup path and the head path.
    """
    cfg = M.Config()
    b = _tokens_batch(cfg.vocab_size, 4, 511, 7)
    loss_t, g_t = _grads(cfg, "torch", b)
    loss_v, g_v = _grads(cfg, "vk", b)
    assert abs(loss_v - loss_t) < 1e-4
    errs = _rel_errors(g_t, g_v)
    worst = max(errs, key=errs.get)
    assert errs[worst] < 1e-4, f"worst relative error {errs[worst]:.3e} at {worst}"


def test_odd_shapes_grad_parity(vk):
    """Sizes that are not multiples of 4 or 16 reach the padded pitches."""
    cfg = M.Config(vocab_size=67, hidden=40, n_layers=2, n_heads=4, n_kv_heads=1,
                   ffn=90, ctx=32)
    b = _tokens_batch(cfg.vocab_size, 3, 13, 11)
    loss_t, g_t = _grads(cfg, "torch", b)
    loss_v, g_v = _grads(cfg, "vk", b)
    assert abs(loss_v - loss_t) < 1e-4
    errs = _rel_errors(g_t, g_v)
    worst = max(errs, key=errs.get)
    assert errs[worst] < 1e-4, f"worst relative error {errs[worst]:.3e} at {worst}"


def test_loss_tracks_torch_across_optimizer_steps(vk):
    """Catches a device weight that survives an optimizer step.

    A stale upload leaves the forward on the old weights, so the loss path
    splits from torch after the first update.
    """
    from optim import ManualAdamW
    cfg = M.Config(vocab_size=512, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1,
                   ffn=128, ctx=64)
    b = _tokens_batch(cfg.vocab_size, 4, 63, 3)
    losses = {}
    for kind in ("torch", "vk"):
        torch.manual_seed(0)
        model = M.Decoder(cfg)
        M.set_matmul(kind, model)
        opt = ManualAdamW(model.param_groups(0.1), 3e-2)
        run = []
        for _ in range(6):
            opt.zero_grad()
            loss = _loss(model, b)
            loss.backward()
            opt.step()
            run.append(float(loss.detach()))
        losses[kind] = run
    assert losses["torch"][-1] < losses["torch"][0] - 0.2
    np.testing.assert_allclose(losses["vk"], losses["torch"], rtol=1e-4)


def test_weight_uploads_follow_the_version(vk, monkeypatch):
    """An unchanged weight uploads once. An in-place update uploads it again."""
    from little_vk.backward import DeviceWeight
    calls = []
    real = DeviceWeight.set
    monkeypatch.setattr(DeviceWeight, "set", lambda self, w: (calls.append(1), real(self, w))[1])
    torch.manual_seed(0)
    x, w = torch.randn(5, 32), torch.randn(24, 32)
    for _ in range(3):
        VkLinear.apply(x, w)
    assert len(calls) == 1
    with torch.no_grad():
        w.mul_(-1.0)
    y = VkLinear.apply(x, w)
    assert len(calls) == 2
    torch.testing.assert_close(y, torch.nn.functional.linear(x, w), rtol=1e-5, atol=1e-5)


def test_vk_linear_forward_and_backward_match_torch(vk):
    torch.manual_seed(0)
    x0, w0 = torch.randn(2, 3, 256), torch.randn(384, 256)
    xa, wa = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    ya = torch.nn.functional.linear(xa, wa)
    ga = torch.autograd.grad(ya.pow(2).sum(), (xa, wa))
    xb, wb = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    yb = VkLinear.apply(xb, wb)
    gb = torch.autograd.grad(yb.pow(2).sum(), (xb, wb))
    assert torch.allclose(ya, yb, rtol=1e-5, atol=1e-5)
    for want, got in zip(ga, gb):
        assert (want - got).norm() / want.norm() < 1e-5


def test_vk_linear_rejects_wrong_dtype_and_shape():
    with pytest.raises(ValueError):
        VkLinear.apply(torch.zeros(2, 4, dtype=torch.float64), torch.zeros(3, 4))
    with pytest.raises(ValueError):
        VkLinear.apply(torch.zeros(2, 5), torch.zeros(3, 4))


def test_routing_covers_four_block_linears_and_tied_head(monkeypatch):
    """Acceptance item 3: 25 VkLinear calls per forward for 6 layers; gemm and torch use none."""
    calls = {"vk": 0, "gemm": 0}

    class Spy:
        def __init__(self, name):
            self.name = name

        def apply(self, x, w):
            calls[self.name] += 1
            return torch.nn.functional.linear(x, w)

    monkeypatch.setattr(M, "VkLinear", Spy("vk"))
    monkeypatch.setattr(M, "GemmLinear", Spy("gemm"))
    cfg = M.Config(vocab_size=64, hidden=32, n_layers=6, n_heads=4, n_kv_heads=1, ffn=64, ctx=16)
    model = M.Decoder(cfg)
    tok = torch.zeros(1, 8, dtype=torch.long)
    for kind, want in (("torch", (0, 0)), ("gemm", (0, 25)), ("vk", (25, 0))):
        calls.update(vk=0, gemm=0)
        M.set_matmul(kind, model)
        model(tok)
        assert (calls["vk"], calls["gemm"]) == want, kind


def test_ternary_guard_and_unknown_kind():
    cfg = M.Config(vocab_size=64, hidden=32, n_layers=1, n_heads=2, n_kv_heads=1,
                   ffn=64, ctx=64, ternary=True)
    with pytest.raises(ValueError, match="ternary training stays on torch"):
        M.set_matmul("vk", M.Decoder(cfg))
    with pytest.raises(ValueError, match="unknown matmul"):
        M.set_matmul("cuda")
