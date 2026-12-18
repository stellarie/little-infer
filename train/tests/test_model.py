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


def test_float64_causal_attention_is_finite_and_matches_reference():
    m = tiny(False).double().eval()
    attn = m.blocks[0].attn
    x = torch.randn(2, 32, 64, dtype=torch.float64)
    cos, sin = m.cos[:32].double(), m.sin[:32].double()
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
    assert got.dtype == torch.float64
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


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


def test_moe_route_guards_against_zero_top_p_sum():
    from model import MoE
    cfg = Config(**TINY, moe_experts=4, moe_topk=2, moe_ffn=32)
    moe = MoE(cfg)
    with torch.no_grad():
        moe.router.zero_()
    flat = torch.randn(8, cfg.hidden)
    gate_w, top_i = moe.route(flat)
    assert torch.isfinite(gate_w).all()
    torch.testing.assert_close(gate_w.sum(-1), torch.ones(8))


def test_looped_model_shape_causality_effective_layers_and_params():
    flat_cfg = Config(**{**TINY, "n_layers": 4})
    loop_cfg = Config(**{**TINY, "n_layers": 4}, n_loops=3, n_prelude=1, n_coda=1, loop_inject=True)
    assert loop_cfg.effective_layers == 1 + 2 * 3 + 1
    assert loop_cfg.effective_layers_for(5) == 1 + 2 * 5 + 1
    torch.manual_seed(0)
    flat_m = Decoder(flat_cfg).eval()
    torch.manual_seed(0)
    loop_m = Decoder(loop_cfg).eval()
    assert count_params(loop_m) == count_params(flat_m)

    a = torch.randint(0, 64, (2, 16))
    b = a.clone()
    b[:, 10:] = (b[:, 10:] + 5) % 64
    with torch.no_grad():
        la, lb = loop_m(a), loop_m(b)
    assert la.shape == (2, 16, 64)
    torch.testing.assert_close(la[:, :10], lb[:, :10], rtol=0, atol=1e-6)
    assert not torch.allclose(la[:, 10:], lb[:, 10:])


def test_looped_truncated_bptt_gradients():
    cfg = Config(**{**TINY, "n_layers": 4}, n_loops=4, n_prelude=1, n_coda=1, loop_bptt=2)
    torch.manual_seed(0)
    m = Decoder(cfg)
    x = torch.randint(0, 64, (2, 17))
    logits = m(x[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    for blk in m.blocks[1:]:  # core and coda blocks
        for p in blk.parameters():
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
            assert p.grad.abs().sum() > 0


def test_looped_dynamic_n_loops_override():
    cfg = Config(**{**TINY, "n_layers": 4}, n_loops=2, n_prelude=1, n_coda=1, loop_inject=True)
    torch.manual_seed(0)
    m = Decoder(cfg).eval()
    x = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        l2 = m(x)
        l2_explicit = m(x, n_loops=2)
        l4 = m(x, n_loops=4)
    torch.testing.assert_close(l2, l2_explicit, rtol=0, atol=0)
    assert l4.shape == l2.shape
    assert not torch.allclose(l2, l4)


def test_chat_forward_cached_matches_looped_decoder():
    import chat
    cfg = Config(**{**TINY, "n_layers": 4}, n_loops=3, n_prelude=1, n_coda=1, loop_inject=True)
    torch.manual_seed(0)
    m = Decoder(cfg).eval()
    ids = torch.randint(0, 64, (1, 14))
    with torch.no_grad():
        want = m(ids)
        cache = chat.KVCache(cfg)
        prefill = chat.forward_cached(m, ids[:, :9], cache)
        step_logits = [prefill]
        for pos in range(9, 14):
            step_logits.append(chat.forward_cached(m, ids[:, pos:pos + 1], cache))
        got = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_vk_step_check_config_looped_model():
    import vk_step
    vk_step.check_config(Config(**{**TINY, "n_layers": 4}, n_loops=2, n_prelude=1, n_coda=1, loop_inject=True))
    vk_step.check_config(Config(**{**TINY, "n_layers": 4}, n_loops=2, loop_bptt=1))
    vk_step.check_config(Config(**{**TINY, "n_layers": 4}, n_loops=2, loop_norm=True))
    with pytest.raises(ValueError, match="MLA|mla_dim"):
        vk_step.check_config(Config(**TINY, mla_dim=16))
    with pytest.raises(ValueError, match="sparse"):
        vk_step.check_config(Config(**TINY, sparse_topk_blocks=2))


def test_loop_norm_bounds_hidden_norms_and_has_finite_gradients():
    cfg = Config(**{**TINY, "n_layers": 4}, n_loops=3, n_prelude=1, n_coda=1,
                 loop_inject=True, loop_norm=True)
    torch.manual_seed(0)
    m = Decoder(cfg)
    assert m.loop_norm is not None
    assert count_params(m) == count_params(Decoder(Config(**{**TINY, "n_layers": 4}))) + cfg.hidden

    # Amplify core residual weights so unnormalized loops would grow rapidly.
    with torch.no_grad():
        for blk in m.blocks[1:3]:
            blk.attn.out.weight.mul_(4.0)
            blk.mlp.down.weight.mul_(4.0)

    seen_norms = []
    handle = m.loop_norm.register_forward_hook(
        lambda _mod, _inp, out: seen_norms.append(float(out.pow(2).mean(-1).sqrt().max()))
    )
    x = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        for r in range(1, 7):
            seen_norms.clear()
            logits = m(x, n_loops=r)
            assert torch.isfinite(logits).all()
            assert len(seen_norms) == r - 1
            for rms in seen_norms:
                assert 0.5 <= rms <= 1.5
    handle.remove()

    logits = m(x[:, :-1], n_loops=4)
    loss = F.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    assert m.loop_norm.weight.grad is not None
    assert torch.isfinite(m.loop_norm.weight.grad).all()
    assert m.loop_norm.weight.grad.abs().sum() > 0
    for p in m.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("loop_inject", [False, True])
def test_chat_forward_cached_matches_loop_norm_decoder(loop_inject):
    import chat
    cfg = Config(**{**TINY, "n_layers": 4}, n_loops=3, n_prelude=1, n_coda=1,
                 loop_inject=loop_inject, loop_norm=True)
    torch.manual_seed(0)
    m = Decoder(cfg).eval()
    ids = torch.randint(0, 64, (1, 14))
    with torch.no_grad():
        want = m(ids)
        cache = chat.KVCache(cfg)
        prefill = chat.forward_cached(m, ids[:, :9], cache)
        step_logits = [prefill]
        for pos in range(9, 14):
            step_logits.append(chat.forward_cached(m, ids[:, pos:pos + 1], cache))
        got = torch.cat(step_logits, dim=1)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_mla_forward_causality_backward_and_kv_cache_compression():
    import chat
    base_cfg = Config(**{**TINY, "n_kv_heads": 2})  # 2 * kv_dim = 2 * 2 * 16 = 64
    mla_cfg = Config(**{**TINY, "n_kv_heads": 2}, mla_dim=16)  # 4x smaller KV cache
    torch.manual_seed(0)
    m = Decoder(mla_cfg)

    # Forward shape, finiteness, and strict causality
    m.eval()
    a = torch.randint(0, 64, (2, 24))
    b = a.clone()
    b[:, 15:] = (b[:, 15:] + 7) % 64
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert la.shape == (2, 24, 64)
    assert torch.isfinite(la).all()
    torch.testing.assert_close(la[:, :15], lb[:, :15], rtol=0, atol=1e-6)
    assert not torch.allclose(la[:, 15:], lb[:, 15:])

    # KV cache compression ratio (4x smaller than uncompressed K+V)
    base_cache = chat.KVCache(base_cfg)
    mla_cache = chat.KVCache(mla_cfg)
    base_elems = sum(t.numel() for t in base_cache.k) + sum(t.numel() for t in base_cache.v)
    mla_elems = sum(t.numel() for t in mla_cache.c_kv)
    assert base_elems == 4 * mla_elems

    # forward_cached prefill + token-by-token decode matches Decoder.forward
    ids = torch.randint(0, 64, (1, 18))
    with torch.no_grad():
        want = m(ids)
        prefill = chat.forward_cached(m, ids[:, :11], mla_cache)
        steps = [prefill] + [chat.forward_cached(m, ids[:, p:p + 1], mla_cache) for p in range(11, 18)]
        got = torch.cat(steps, dim=1)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    # Backward gradients on q_proj, kv_down, kv_up, out
    m.train()
    x = torch.randint(0, 64, (2, 17))
    loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    for blk in m.blocks:
        for proj in (blk.attn.q_proj, blk.attn.kv_down, blk.attn.kv_up, blk.attn.out):
            assert proj.weight.grad is not None
            assert torch.isfinite(proj.weight.grad).all()
            assert proj.weight.grad.abs().sum() > 0


def test_deepselect_sparse_causality_gradients_and_dense_limit():
    sparse_cfg = Config(**TINY, sparse_topk_blocks=2, sparse_block_size=4)
    torch.manual_seed(0)
    m_sparse = Decoder(sparse_cfg).eval()

    # Strict token-level causality
    a = torch.randint(0, 64, (2, 32))
    b = a.clone()
    b[:, 20:] = (b[:, 20:] + 5) % 64
    with torch.no_grad():
        la, lb = m_sparse(a), m_sparse(b)
    assert la.shape == (2, 32, 64)
    assert torch.isfinite(la).all()
    torch.testing.assert_close(la[:, :20], lb[:, :20], rtol=0, atol=1e-6)
    assert not torch.allclose(la[:, 20:], lb[:, 20:])

    # When sparse_topk_blocks >= n_blocks, matches dense attention exactly
    dense_cfg = Config(**TINY)
    full_sparse_cfg = Config(**TINY, sparse_topk_blocks=8, sparse_block_size=4)
    torch.manual_seed(3)
    m_dense = Decoder(dense_cfg).eval()
    torch.manual_seed(3)
    m_full = Decoder(full_sparse_cfg).eval()
    with torch.no_grad():
        torch.testing.assert_close(m_full(a), m_dense(a), rtol=1e-5, atol=1e-5)
        # With topk=1 on 8 blocks, later tokens mask out unselected past blocks
        torch.manual_seed(3)
        m_top1 = Decoder(Config(**TINY, sparse_topk_blocks=1, sparse_block_size=4)).eval()
        assert not torch.allclose(m_top1(a)[:, 12:], m_dense(a)[:, 12:], atol=1e-4)

    # Backward pass produces finite non-zero gradients
    m_sparse.train()
    x = torch.randint(0, 64, (2, 25))
    loss = F.cross_entropy(m_sparse(x[:, :-1]).reshape(-1, 64), x[:, 1:].reshape(-1))
    loss.backward()
    for p in m_sparse.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


def test_mla_plus_deepselect_forward_cached_parity():
    import chat
    cfg = Config(**{**TINY, "n_kv_heads": 2}, mla_dim=16, sparse_topk_blocks=2, sparse_block_size=4)
    torch.manual_seed(1)
    m = Decoder(cfg).eval()
    ids = torch.randint(0, 64, (1, 22))
    with torch.no_grad():
        want = m(ids)
        cache = chat.KVCache(cfg)
        parts = [chat.forward_cached(m, ids[:, :10], cache),
                 chat.forward_cached(m, ids[:, 10:15], cache)]
        for p in range(15, 22):
            parts.append(chat.forward_cached(m, ids[:, p:p + 1], cache))
        got = torch.cat(parts, dim=1)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_train_cli_parses_mla_and_sparse_flags():
    pytest.importorskip("psutil")
    import train
    args = train.build_parser().parse_args([
        "--run", "F", "--mla-dim", "32", "--sparse-topk-blocks", "4", "--sparse-block-size", "16",
    ])
    assert (args.mla_dim, args.sparse_topk_blocks, args.sparse_block_size) == (32, 4, 16)
