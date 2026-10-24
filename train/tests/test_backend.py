"""Parity tests for the torch and little_gemm backends.

The gemm backend runs the same math as ``Decoder.forward`` in numpy and sends each
matrix multiply to ``little_gemm``. A float32 kernel reproduces the torch logits to
about 1e-5, and a quantized kernel only has to keep the argmax.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

TRAIN = Path(__file__).resolve().parents[1]
ROOT = TRAIN.parent
for p in (str(TRAIN), str(ROOT / "gemm" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

backend = pytest.importorskip("backend")
from common import run_dir  # noqa: E402

PROMPTS = [
    [1, 10, 20, 30, 40, 50, 60],
    [1, 5, 5, 5, 5],
    [1, 100, 200, 300, 400, 500, 600, 700, 800, 900],
    [1, 7],
]


@pytest.fixture(scope="module")
def models():
    """One SFT model, shared by the torch and gemm backends."""
    if not (run_dir("SFT") / "model.pt").exists():
        pytest.skip("runs/SFT/model.pt is not in the tree")
    torch_backend = backend.load("SFT", "torch", threads=2)
    return torch_backend, torch_backend.model


def test_torch_prefill_matches_decoder(models):
    """The torch backend must return the last position of the plain forward."""
    tb, model = models
    import torch
    ids = PROMPTS[0]
    want = model(torch.tensor([ids], dtype=torch.long))[0, -1].detach().float().numpy()
    got = tb.prefill(ids)
    assert got.shape == want.shape
    assert np.allclose(got, want, atol=1e-4)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_gemm_f32_prefill_parity(models, prompt):
    tb, model = models
    gb = backend.load("SFT", "f32", threads=2, model=model)
    want = tb.prefill(prompt)
    got = gb.prefill(prompt)
    assert got.shape == want.shape
    assert float(np.abs(got - want).max()) < 1e-3
    assert int(got.argmax()) == int(want.argmax())


def test_gemm_f32_decode_parity(models):
    """A decode step must match the cached torch forward, not only prefill."""
    tb, model = models
    gb = backend.load("SFT", "f32", threads=2, model=model)
    tb.prefill(PROMPTS[0])
    gb.prefill(PROMPTS[0])
    for tid in (100, 200, 300, 400):
        want = tb.step(tid)
        got = gb.step(tid)
        assert float(np.abs(got - want).max()) < 1e-3
        assert int(got.argmax()) == int(want.argmax())


def test_gemm_q8_keeps_argmax(models):
    tb, model = models
    gb = backend.load("SFT", "q8", threads=2, model=model)
    want = tb.prefill(PROMPTS[0])
    got = gb.prefill(PROMPTS[0])
    assert got.shape == want.shape
    top_want, top_got = np.argsort(want)[-1], np.argsort(got)[-1]
    assert int(top_got) == int(top_want)


def test_t2_kind_loads(models):
    """Run T is the ternary model; the t2 path must produce finite logits."""
    tb, model = models
    gb = backend.load("SFT", "t2", threads=2, model=model)
    got = gb.prefill(PROMPTS[1])
    assert np.isfinite(got).all()
    assert got.shape == (model.cfg.vocab_size,)


def test_unknown_kind_is_rejected(models):
    with pytest.raises(ValueError):
        backend.load("SFT", "cuda", threads=1)


@pytest.mark.parametrize("kind", ["f32", "q8"])
def test_decode_32_steps_keep_argmax(models, kind):
    """The Thread requires 32 decode steps at each quantized format.

    The kernel backend keeps its own KV cache, so a decode step is where a cache
    layout difference would show up. The bar is 99 percent argmax agreement.
    """
    tb, model = models
    gb = backend.load("SFT", kind, threads=1, model=model)
    tb.prefill(PROMPTS[0])
    gb.prefill(PROMPTS[0])
    hits = 0
    for i in range(32):
        tid = 100 + (i * 37) % 900
        hits += int(int(tb.step(tid).argmax()) == int(gb.step(tid).argmax()))
    assert hits >= 0.99 * 32, f"{kind}: {hits} of 32 argmax matches"


def test_decode_32_steps_run_t_ternary():
    """Run T is the ternary model. Its t2 backend must track its torch forward."""
    if not (run_dir("T") / "model.pt").exists():
        pytest.skip("runs/T/model.pt is not in the tree")
    tb = backend.load("T", "torch", threads=2)
    gb = backend.load("T", "t2", threads=1, model=tb.model)
    ids = [1, 10, 20, 30, 40, 50, 60]
    tb.prefill(ids)
    gb.prefill(ids)
    hits = 0
    for i in range(32):
        tid = 100 + (i * 37) % 900
        hits += int(int(tb.step(tid).argmax()) == int(gb.step(tid).argmax()))
    assert hits >= 0.99 * 32, f"t2: {hits} of 32 argmax matches"
