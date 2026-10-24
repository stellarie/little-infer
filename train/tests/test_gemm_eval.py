"""Parity tests for evaluation and sampling through the little_gemm backend.

The same checkpoint answers through torch on the CPU and through
``GemmBackend``. Greedy decoding must agree on every token, and sampled
decoding may differ on one prompt in twenty because a float difference in the
logits can change one draw. The loss path must agree within 1e-3 nats.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TRAIN = Path(__file__).resolve().parents[1]
ROOT = TRAIN.parent
for p in (str(TRAIN), str(ROOT / "gemm" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

backend = pytest.importorskip("backend")

import chat  # noqa: E402
import chatformat as fmt  # noqa: E402
import sft  # noqa: E402
import sft_eval  # noqa: E402
from common import TOKENS  # noqa: E402
from data import open_tokens  # noqa: E402

BEST = TRAIN / "runs" / "DISTILL3" / "best.pt"
BASIC = ROOT / "data" / "eval_basic.jsonl"
N_PROMPTS, N_NEW, N_ROWS = 20, 120, 64
TOP_P, SEED = 0.9, 7
NATS_TOL = 1e-3

pytestmark = pytest.mark.skipif(not BEST.exists(), reason="DISTILL3 best.pt is absent")


@pytest.fixture(scope="module")
def world():
    """DISTILL3 best.pt, its tokenizer, and one f32 kernel backend."""
    model, tok, _ = chat.load_chat_model(BEST, "cpu")
    return model, tok, backend.load("DISTILL3", "f32", threads=1, model=model)


def prompts():
    rows = [json.loads(line) for line in BASIC.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return [row["prompt"] for row in rows[:N_PROMPTS]]


def chat_ids(tok, prompt):
    return fmt.chat_prompt(tok, [{"role": "user", "content": prompt}])


def torch_ids(model, ids, temp):
    gen = torch.Generator().manual_seed(SEED)
    return list(chat.generate(model, ids, N_NEW, temp, TOP_P, gen,
                              (fmt.END_ID, fmt.EOS_ID)))


def gemm_ids(impl, model, ids, temp):
    gen = torch.Generator().manual_seed(SEED)
    return list(chat.generate_backend(impl, model.cfg.ctx, ids, N_NEW, temp, TOP_P, gen,
                                      (fmt.END_ID, fmt.EOS_ID)))


def test_greedy_parity(world):
    """20 of 20 id sequences match at temp 0, where the sampler takes the argmax."""
    model, tok, impl = world
    bad = []
    for prompt in prompts():
        ids = chat_ids(tok, prompt)
        want = torch_ids(model, ids, 0.0)
        got = gemm_ids(impl, model, ids, 0.0)
        if got != want:
            bad.append((prompt, want, got))
    print(f"greedy: {N_PROMPTS - len(bad)} of {N_PROMPTS} identical")
    assert not bad, f"{len(bad)} of {N_PROMPTS} prompts diverge: {bad[:1]}"


def test_sampled_parity(world):
    """19 of 20 replies match at temp 0.7; one float flip is accepted."""
    model, tok, impl = world
    same, bad = 0, []
    for prompt in prompts():
        ids = chat_ids(tok, prompt)
        if torch_ids(model, ids, 0.7) == gemm_ids(impl, model, ids, 0.7):
            same += 1
        else:
            bad.append(prompt)
    print(f"sampled: {same} of {N_PROMPTS} identical")
    assert same >= N_PROMPTS - 1, f"{same} of {N_PROMPTS} identical; diverged: {bad}"


def test_loss_parity(world):
    """64 pretrain chunks and 64 chat rows agree within 1e-3 nats of torch."""
    model, tok, impl = world
    device = torch.device("cpu")
    val = open_tokens("val")
    chunks = list(range(N_ROWS))
    want = sft_eval.evaluate_vocab(model, val, chunks, device, batch=8)
    got = sft_eval.evaluate_vocab(model, val, chunks, device, batch=8, impl=impl)
    print(f"pretrain nats: torch {want:.6f} gemm {got:.6f}")
    assert abs(got - want) <= NATS_TOL, f"pretrain nats torch {want:.6f} gemm {got:.6f}"

    chat_val = sft.ChatSet(TOKENS / "chat", "val")
    rows = list(range(N_ROWS))
    want = sft_eval.chat_loss(model, chat_val, rows, device, batch=8)
    got = sft_eval.chat_loss(model, chat_val, rows, device, batch=8, impl=impl)
    print(f"chat nats: torch {want:.6f} gemm {got:.6f}")
    assert abs(got - want) <= NATS_TOL, f"chat nats torch {want:.6f} gemm {got:.6f}"


def test_logits_returns_every_position_and_clears_the_cache(world):
    """``logits`` must start at position 0 and leave the cache empty."""
    model, _, impl = world
    ids = list(range(2, 12))
    out = impl.logits(ids)
    assert out.shape == (len(ids), model.cfg.vocab_size)
    assert impl.n == 0
    first = impl.prefill(ids)
    impl.logits(ids)
    assert np.array_equal(first, impl.prefill(ids))
