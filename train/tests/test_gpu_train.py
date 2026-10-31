"""GPU against CPU: gradients, MoE routing, and the ternary loss on the training device.

``get_device("gpu")`` is the ROCm device on Linux and the DirectML device on
Windows. The file skips with the device error when no GPU exists. DirectML has
no backward for topk or gather, so a failure in the MoE cases points at ``MoE.route``.
"""
import pytest
import torch
import torch.nn.functional as F

import model as M
from engine import get_device

RUN_M = dict(moe_experts=8, moe_topk=2, moe_ffn=512, moe_aux=0.01)
MINI = dict(hidden=384, n_layers=8, n_heads=8, n_kv_heads=2, moe_experts=8,
            moe_topk=2, moe_ffn=256, moe_shared_ffn=256)
ROWS, LENGTH = 4, 128


@pytest.fixture(scope="module")
def gpu():
    try:
        return get_device("gpu")
    except RuntimeError as exc:
        pytest.skip(str(exc))


def _batch(vocab):
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, vocab, (ROWS, LENGTH + 1), generator=g)


def _run(cfg, device):
    """Loss, MoE terms, and every parameter gradient of one step on ``device``."""
    torch.manual_seed(0)
    model = M.Decoder(cfg).to(device)
    b = _batch(cfg.vocab_size).to(device)
    logits = model(b[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1))
    if cfg.moe_experts > 0:
        loss = loss + cfg.moe_aux * model.aux_loss
    loss.backward()
    grads = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}
    return (float(loss.detach()), float(model.aux_loss.detach()),
            [c.cpu() for c in model.moe_counts], grads)


def _worst_relative_error(want, got):
    worst_name, worst = "", 0.0
    for name, w in want.items():
        rel = (got[name] - w).norm().item() / max(w.norm().item(), 1e-30)
        if rel > worst:
            worst_name, worst = name, rel
    return worst_name, worst


def test_f_grad_parity_gpu(gpu):
    cfg = M.Config()
    loss_c, _, _, g_c = _run(cfg, "cpu")
    loss_g, _, _, g_g = _run(cfg, gpu)
    name, worst = _worst_relative_error(g_c, g_g)
    assert worst < 1e-4, f"{name}: relative gradient error {worst:.2e}"
    assert abs(loss_g - loss_c) / loss_c < 1e-4


@pytest.mark.parametrize("name,kwargs", [("run_m", RUN_M), ("mini", MINI)])
def test_moe_grad_parity_gpu(gpu, name, kwargs):
    cfg = M.Config(**kwargs)
    loss_c, aux_c, counts_c, g_c = _run(cfg, "cpu")
    loss_g, aux_g, counts_g, g_g = _run(cfg, gpu)
    worst_name, worst = _worst_relative_error(g_c, g_g)
    assert worst < 1e-4, f"{name} {worst_name}: relative gradient error {worst:.2e}"
    assert abs(aux_g - aux_c) / aux_c < 1e-6
    assert len(counts_g) == len(counts_c) == cfg.n_layers
    for layer, (c, g) in enumerate(zip(counts_c, counts_g)):
        assert torch.equal(c, g), f"{name} layer {layer}: expert counts differ"
    assert abs(loss_g - loss_c) / loss_c < 1e-4


def test_t_loss_parity_gpu(gpu):
    cfg = M.Config(ternary=True)
    loss_c, _, _, _ = _run(cfg, "cpu")
    loss_g, _, _, _ = _run(cfg, gpu)
    assert abs(loss_g - loss_c) / loss_c < 1e-4
