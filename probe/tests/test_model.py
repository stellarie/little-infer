import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Config, Decoder, generate  # noqa: E402


def make():
    torch.manual_seed(0)
    m = Decoder(Config()).eval()
    # Default init gives near-flat logits, so a cache bug could still pick the
    # same argmax. Larger weights make the token choice depend on the cache.
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(std=0.3)
    return m


def test_forward_shape():
    m = make()
    toks = torch.randint(0, 8192, (3, 17))
    logits, cache = m(toks)
    assert logits.shape == (3, 17, 8192)
    assert len(cache) == 2
    assert cache[0][0].shape == (3, 4, 17, 64)


def test_param_count_is_small():
    n = sum(p.numel() for p in make().parameters())
    assert 3_000_000 < n < 5_000_000


def test_cache_equals_no_cache_16_tokens():
    m = make()
    prompt = torch.randint(0, 8192, (1, 5))
    with_cache = generate(m, prompt, 16, use_cache=True)
    without = generate(m, prompt, 16, use_cache=False)
    assert with_cache.shape == (1, 16)
    assert torch.equal(with_cache, without)


def test_cache_logits_match_full_pass():
    m = make()
    toks = torch.randint(0, 8192, (1, 12))
    full, _ = m(toks)
    _, cache = m(toks[:, :8])
    step, _ = m(toks[:, 8:], cache)
    assert torch.allclose(full[:, 8:], step, atol=1e-4)


def test_causality():
    m = make()
    a = torch.randint(0, 8192, (1, 10))
    b = a.clone()
    b[0, 9] = (b[0, 9] + 1) % 8192
    la, _ = m(a)
    lb, _ = m(b)
    assert torch.allclose(la[:, :9], lb[:, :9], atol=1e-5)
