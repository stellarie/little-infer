import math

import pytest
import torch
import torch.nn.functional as F

from engine import evaluate
from model import Config, Decoder, apply_rope, count_params
from optim import ManualAdamW

TINY = dict(vocab_size=64, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1,
            ffn=128, ctx=32)


def tiny(ternary, seed=0):
    torch.manual_seed(seed)
    return Decoder(Config(**TINY, ternary=ternary))


def test_default_config_is_the_7_7m_plan_model():
    # Catches drift from the stage 2 sizing in research/00-plan.md.
    assert count_params(Decoder(Config())) == 7_703_808


@pytest.mark.parametrize("ternary", [False, True])
def test_logits_ignore_future_tokens(ternary):
    m = tiny(ternary).eval()
    a = torch.randint(0, 64, (2, 32))
    b = a.clone()
    b[:, 20:] = (b[:, 20:] + 7) % 64
    with torch.no_grad():
        la, lb = m(a), m(b)
    torch.testing.assert_close(la[:, :20], lb[:, :20], rtol=0, atol=1e-6)
    assert not torch.allclose(la[:, 20:], lb[:, 20:])


def test_fused_attention_matches_manual_reference():
    m = tiny(False).eval()
    attn = m.blocks[0].attn
    x = torch.randn(2, 32, 64)
    cos, sin = m.cos[:32], m.sin[:32]
    with torch.no_grad():
        got = attn(x, cos, sin)
        q, k, v = attn.qkv(x).split([attn.q_dim, attn.kv_dim, attn.kv_dim], -1)
        hd = attn.head_dim
        q = apply_rope(q.view(2, 32, attn.n_heads, hd).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(2, 32, 1, hd).transpose(1, 2), cos, sin)
        v = v.view(2, 32, 1, hd).transpose(1, 2)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        s = s.masked_fill(torch.triu(torch.ones(32, 32, dtype=torch.bool), 1), float("-inf"))
        want = attn.out((torch.softmax(s, -1) @ v).transpose(1, 2).reshape(2, 32, -1))
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_twins_share_init_and_differ_only_in_forward():
    f, t = tiny(False), tiny(True)
    for (kf, vf), (kt, vt) in zip(f.state_dict().items(), t.state_dict().items()):
        assert kf == kt
        torch.testing.assert_close(vf, vt, rtol=0, atol=0)
    x = torch.randint(0, 64, (2, 32))
    with torch.no_grad():
        assert not torch.allclose(f(x), t(x), atol=1e-4)


def test_ternary_model_trains_and_every_matrix_gets_gradient():
    # Catches a straight-through estimator that never reaches the shadow weights.
    m = tiny(True)
    opt = ManualAdamW(m.param_groups(0.0), lr=3e-3)
    x = torch.randint(0, 64, (4, 33))
    first = None
    for _ in range(60):
        loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, 64), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        if first is None:
            first = float(loss)
            for name, mod in m.quant_linears():
                assert mod.weight.grad.abs().sum() > 0, name
        opt.step()
    assert float(loss) < 0.6 * first


@pytest.mark.parametrize("ternary", [False, True])
def test_eval_loss_is_deterministic_and_batch_invariant(ternary):
    m = tiny(ternary)
    tokens = torch.randint(0, 64, (40 * 32 + 1,)).numpy().astype("uint16")
    ids = list(range(40))
    a = evaluate(m, tokens, ids, torch.device("cpu"), batch=8, ctx=32)
    b = evaluate(m, tokens, ids, torch.device("cpu"), batch=8, ctx=32)
    c = evaluate(m, tokens, ids, torch.device("cpu"), batch=5, ctx=32)
    assert a == b
    assert abs(a - c) < 1e-5
    assert abs(a - math.log(64)) < 0.5  # untrained model is near uniform
