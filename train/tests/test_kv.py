import pytest
import torch

from pathlib import Path

import chat
import chatformat as fmt
from model import Config, Decoder

TINY = dict(vocab_size=64, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1, ffn=128, ctx=64)
RUN_F = Path(__file__).resolve().parents[1] / "runs" / "F" / "model.pt"


def tiny(seed=0, vocab_size=64):
    torch.manual_seed(seed)
    return Decoder(Config(**{**TINY, "vocab_size": vocab_size})).eval()


def greedy_cached(model, ids, n_new):
    """Greedy decode through the KV cache."""
    ids = torch.tensor([ids])
    cache = chat.KVCache(model.cfg, torch.device("cpu"), model.embed.weight.dtype)
    logits = chat.forward_cached(model, ids, cache)[0, -1]
    out = []
    for _ in range(n_new):
        nxt = int(logits.argmax())
        out.append(nxt)
        logits = chat.forward_cached(model, torch.tensor([[nxt]]), cache)[0, -1]
    return out


def greedy_plain(model, ids, n_new):
    """Greedy decode that reruns the whole prefix, like engine.greedy."""
    ids, out = list(ids), []
    for _ in range(n_new):
        nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
        out.append(nxt)
        ids.append(nxt)
    return out


def test_prefill_logits_match_the_plain_forward():
    m = tiny()
    ids = torch.randint(0, 64, (1, 20))
    cache = chat.KVCache(m.cfg, torch.device("cpu"))
    got = chat.forward_cached(m, ids, cache)
    assert cache.n == 20
    torch.testing.assert_close(got, m(ids), rtol=0, atol=1e-6)


def test_cached_last_token_matches_uncached_within_1e_4():
    m = tiny()
    ids = torch.randint(0, 64, (1, 17))
    want = m(ids)[0, -1]
    cache = chat.KVCache(m.cfg, torch.device("cpu"))
    chat.forward_cached(m, ids[:, :-1], cache)
    got = chat.forward_cached(m, ids[:, -1:], cache)[0, -1]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-4)


def test_cached_prompt_matches_uncached_logits_at_every_step():
    m = tiny()
    prompt = list(range(10, 22))
    cache = chat.KVCache(m.cfg, torch.device("cpu"))
    logits = chat.forward_cached(m, torch.tensor([prompt]), cache)
    for i, want in enumerate(m(torch.tensor([prompt]))[0]):
        torch.testing.assert_close(logits[0, i], want, rtol=0, atol=1e-5)


def test_greedy_sequence_is_identical_with_and_without_the_cache():
    m = tiny(seed=3)
    prompt = list(range(1, 13))
    assert greedy_cached(m, prompt, 12) == greedy_plain(m, prompt, 12)


def test_cache_refuses_to_write_past_the_context():
    m = tiny()
    cache = chat.KVCache(m.cfg, torch.device("cpu"))
    chat.forward_cached(m, torch.randint(0, 64, (1, 60)), cache)
    with pytest.raises(ValueError):
        chat.forward_cached(m, torch.randint(0, 64, (1, 10)), cache)


def test_kv_cache_is_reset_between_requests():
    m = tiny()
    a = greedy_cached(m, [5, 6, 7], 5)
    b = greedy_cached(m, [5, 6, 7], 5)
    assert a == b


def test_generate_stops_at_a_stop_token():
    m = tiny()
    stop = int(m(torch.tensor([[5, 6, 7]]))[0, -1].argmax())
    gen = torch.Generator().manual_seed(0)
    out = list(chat.generate(m, [5, 6, 7], 20, 1e-5, 1.0, gen, stop_ids=(stop,)))
    assert out == []


@pytest.mark.skipif(not RUN_F.exists(), reason="runs/F/model.pt is not in the tree")
def test_run_f_cached_logits_match_within_1e_4():
    model, _ = chat.load_checkpoint(RUN_F)
    chat.resize_embedding(model)
    model.eval()
    ids = torch.randint(0, 8192, (1, 96))
    want = model(ids)[0, -1]
    cache = chat.KVCache(model.cfg, torch.device("cpu"))
    chat.forward_cached(model, ids[:, :-1], cache)
    got = chat.forward_cached(model, ids[:, -1:], cache)[0, -1]
    assert got.shape == (fmt.CHAT_VOCAB,)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-4)
