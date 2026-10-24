import pytest
import torch

import chatformat as fmt
import chat
from model import Config, Decoder

BASE = dict(vocab_size=8192, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1, ffn=128, ctx=64)


@pytest.fixture(scope="module")
def tok():
    return fmt.load_tokenizer(True)


def tiny(vocab_size=8192, seed=0):
    torch.manual_seed(seed)
    return Decoder(Config(**{**BASE, "vocab_size": vocab_size})).eval()


def test_chat_tokenizer_keeps_the_base_vocabulary(tok):
    base = fmt.load_tokenizer(False)
    assert tok.get_vocab_size() == 8195 == fmt.MASKED_FROM
    assert [tok.token_to_id(s) for s in fmt.CHAT_SPECIALS] == [8192, 8193, 8194]
    for i in (0, 1, 2, 7, 100, 4096, 8191):
        assert tok.id_to_token(i) == base.id_to_token(i)
    text = "The sky is blue because of Rayleigh scattering."
    assert tok.encode(text, add_special_tokens=False).ids == \
        base.encode(text, add_special_tokens=False).ids


def test_template_renders_every_turn_and_drops_system(tok):
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    ids = fmt.chat_prompt(tok, msgs)
    assert ids[0] == fmt.USER_ID and ids[-1] == fmt.ASSISTANT_ID
    assert fmt.decode(tok, ids) == (
        "<|user|>Hi<|end|><|assistant|>Hello<|end|>"
        "<|user|>How are you?<|end|><|assistant|>")


def test_turns_pair_user_with_the_reply_that_follows():
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "tool", "content": "ignored"},
        {"role": "user", "content": [{"type": "text", "text": " c "}]},
    ]
    assert fmt.chat_turns(msgs) == [("a", "b"), ("c", None)]


def test_truncate_keeps_the_last_user_turn_and_drops_oldest_first(tok):
    msgs = []
    for i in range(4):
        msgs += [{"role": "user", "content": f"question {i} " * 6},
                 {"role": "assistant", "content": f"answer {i} " * 6}]
    msgs.append({"role": "user", "content": "last one"})
    full = fmt.chat_prompt(tok, msgs)
    two = fmt.chat_prompt(tok, msgs[-5:])
    budget = len(two)

    got = fmt.truncate_prompt(tok, msgs, budget)
    assert len(got) <= budget
    assert got == fmt.chat_prompt(tok, msgs[len(msgs) - 5:])
    text = fmt.decode(tok, got)
    assert "question 3" in text and "last one" in text
    assert "question 0" not in text
    assert len(full) > budget


def test_truncate_keeps_the_tail_of_one_long_user_turn(tok):
    text = " ".join(f"word{i}" for i in range(300))
    msgs = [{"role": "user", "content": text}]
    got = fmt.truncate_prompt(tok, msgs, 40)
    assert len(got) <= 40
    assert got[0] == fmt.USER_ID and got[-2:] == [fmt.END_ID, fmt.ASSISTANT_ID]
    decoded = fmt.decode(tok, got)
    assert "word299" in decoded and "word0 " not in decoded


def test_loss_mask_covers_assistant_text_and_its_end_token(tok):
    ids, mask = fmt.example(tok, "Hi there", "Hello!")
    u, a = fmt.encode(tok, "Hi there"), fmt.encode(tok, "Hello!")
    assert ids == [fmt.USER_ID, *u, fmt.END_ID, fmt.ASSISTANT_ID, *a, fmt.END_ID]
    assert len(mask) == len(ids)
    assert mask == [0] * (len(u) + 3) + [1] * (len(a) + 1)
    assert mask[2 + len(u)] == 0, "the assistant opener is context, not a target"
    assert mask[3 + len(u)] == 1, "the first reply token is a target"
    assert mask[-1] == 1, "the assistant end token is a target"


def test_conversation_masks_every_assistant_span(tok):
    turns = [("Hi", "Hello"), ("How are you?", "Fine, thanks!")]
    ids, mask = fmt.conversation(tok, turns)
    assert len(ids) == len(mask) > 0
    assert ids[0] == fmt.USER_ID and ids[-1] == fmt.END_ID
    assert fmt.decode(tok, ids) == (
        "<|user|>Hi<|end|><|assistant|>Hello<|end|>"
        "<|user|>How are you?<|end|><|assistant|>Fine, thanks!<|end|>")
    one = fmt.example(tok, "Hi", "Hello")[1]
    assert mask[:len(one)] == one, "the first pair masks the same as a single turn"
    a = fmt.encode(tok, "Fine, thanks!")
    assert mask[-len(a) - 1:] == [1] * (len(a) + 1)


def test_fit_turns_keeps_the_most_whole_pairs_that_fit(tok):
    turns = [(f"question {i} " * 5, f"answer {i} " * 5) for i in range(3)]
    full = len(fmt.conversation(tok, turns)[0])
    two = len(fmt.conversation(tok, turns[:2])[0])
    assert fmt.fit_turns(tok, turns, full) == (turns, 3)
    assert fmt.fit_turns(tok, turns, full - 1) == (turns[:2], 2)
    assert fmt.fit_turns(tok, turns, two) == (turns[:2], 2)
    assert fmt.fit_turns(tok, turns, two - 1) == (turns[:1], 1)
    assert fmt.fit_turns(tok, turns, 3) == ([], 0)
    assert fmt.fit_turns(tok, [("a", None), ("b", "c")], 400) == ([("b", "c")], 1)


def test_pad_extends_ids_and_mask_to_ctx(tok):
    ids, mask = fmt.example(tok, "Hi", "Hello")
    pids, pmask = fmt.pad(ids, mask, 64)
    assert len(pids) == len(pmask) == 64
    assert pids[:len(ids)] == ids and pids[len(ids):] == [fmt.PAD_ID] * (64 - len(ids))
    assert sum(pmask) == sum(mask)
    with pytest.raises(ValueError):
        fmt.pad(ids, mask, 4)


def test_resize_embedding_grows_the_tied_head_and_starts_at_the_mean():
    m = tiny()
    old = m.embed.weight.detach().clone()
    chat.resize_embedding(m)
    assert m.cfg.vocab_size == fmt.CHAT_VOCAB
    assert m.embed.weight.shape == (fmt.CHAT_VOCAB, BASE["hidden"])
    assert torch.equal(m.embed.weight[:8192], old)
    torch.testing.assert_close(m.embed.weight[8192:], old.mean(0).expand(8, -1), rtol=0, atol=0)

    logits = m(torch.randint(0, 8192, (1, 8)))[0, -1].clone()
    assert logits.shape == (fmt.CHAT_VOCAB,)
    assert torch.isfinite(logits).all()
    chat.mask_logits(logits)
    assert torch.isinf(logits[fmt.MASKED_FROM:]).all() and (logits[fmt.MASKED_FROM:] < 0).all()
    assert torch.isfinite(logits[:fmt.MASKED_FROM]).all()


def test_resize_is_a_noop_on_a_chat_checkpoint():
    m = tiny(vocab_size=fmt.CHAT_VOCAB)
    weight = m.embed.weight
    chat.resize_embedding(m)
    assert m.embed.weight is weight


def test_masked_ids_get_zero_probability():
    m = tiny(vocab_size=fmt.CHAT_VOCAB)
    logits = chat.mask_logits(m(torch.randint(0, 8192, (2, 5)))[..., -1, :].clone())
    probs = torch.softmax(logits, -1)
    assert probs[..., fmt.MASKED_FROM:].abs().max() == 0
    assert probs.sum(-1).sub(1).abs().max() < 1e-5


def test_repetition_penalty_divides_positive_and_multiplies_negative():
    logits = torch.tensor([0.0, 2.0, -2.0])
    out = chat.apply_repetition_penalty(logits, [1, 2], 2.0)
    assert out is logits
    torch.testing.assert_close(logits, torch.tensor([0.0, 1.0, -4.0]))


def test_repetition_penalty_counts_each_distinct_token_once():
    logits = torch.tensor([2.0])
    chat.apply_repetition_penalty(logits, [0, 0, 0], 2.0)
    torch.testing.assert_close(logits, torch.tensor([1.0]))


def test_min_p_drops_tokens_below_min_p_times_the_top_probability():
    probs = torch.tensor([0.5, 0.3, 0.2])
    p, idx = chat.filter_probs(probs, top_p=1.0, min_p=0.7)
    torch.testing.assert_close(p, torch.tensor([1.0]))
    assert idx.tolist() == [0]

    p, idx = chat.filter_probs(probs, top_p=1.0, min_p=0.5)
    torch.testing.assert_close(p, torch.tensor([0.5 / 0.8, 0.3 / 0.8]))
    assert idx.tolist() == [0, 1]


def test_min_p_and_top_p_together_keep_the_smaller_cut():
    probs = torch.tensor([0.5, 0.3, 0.2])
    p, idx = chat.filter_probs(probs, top_p=0.9, min_p=0.7)
    assert idx.tolist() == [0]

    p, idx = chat.filter_probs(probs, top_p=0.6, min_p=0.0)
    assert idx.tolist() == [0, 1]

    p, idx = chat.filter_probs(probs, top_p=0.6, min_p=0.7)
    assert idx.tolist() == [0]

    p, idx = chat.filter_probs(probs, top_p=0.6, min_p=0.3)
    torch.testing.assert_close(p, torch.tensor([0.5 / 0.8, 0.3 / 0.8]))
    assert idx.tolist() == [0, 1]


def test_sample_next_penalises_a_recent_token():
    logits = torch.tensor([2.0, 1.5])
    gen = torch.Generator().manual_seed(0)
    assert chat.sample_next(logits, [], 1e-5, 1.0, 0.0, 1.0, gen) == 0
    assert chat.sample_next(logits, [0], 1e-5, 1.0, 0.0, 2.0, gen) == 1


def test_generate_penalises_only_generated_tokens(monkeypatch):
    calls = []

    def fake(logits, recent, temp, top_p, min_p, rep_penalty, gen):
        calls.append(list(recent))
        return 2

    monkeypatch.setattr(chat, "sample_next", fake)
    m = tiny(vocab_size=fmt.CHAT_VOCAB)
    gen = torch.Generator().manual_seed(0)
    out = list(chat.generate(m, [5, 6], 3, 0.5, 0.9, gen, stop_ids=(99999,),
                             min_p=0.05, rep_penalty=1.15, rep_window=2))
    assert out == [2, 2, 2]
    assert calls == [[], [2], [2, 2]]


def test_generate_keeps_the_end_token_stop(monkeypatch):
    monkeypatch.setattr(chat, "sample_next", lambda *a, **kw: fmt.END_ID)
    m = tiny(vocab_size=fmt.CHAT_VOCAB)
    out = list(chat.generate(m, [5], 4, 0.5, 0.9, torch.Generator().manual_seed(0)))
    assert out == []
