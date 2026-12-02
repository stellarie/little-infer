"""Parity tests for the torch, little_gemm, and little_vk backends.

The gemm and vk backends run the same math as ``Decoder.forward`` in numpy and send
each matrix multiply to a kernel. A float32 kernel reproduces the torch logits to
about 1e-5, and a quantized kernel only has to keep the argmax.

The vk tests need a Vulkan device. They skip with the driver error otherwise.
``backend`` loads before torch: it preloads the system libdrm that RADV needs.
"""
import os
import subprocess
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
import torch  # noqa: E402

from common import run_dir  # noqa: E402
from model import Config, Decoder  # noqa: E402

# The chat run the parity tests load. Needs LITTLE_CORPUS=wikien.
RUN = "SFT_R1E"

PROMPTS = [
    [1, 10, 20, 30, 40, 50, 60],
    [1, 5, 5, 5, 5],
    [1, 100, 200, 300, 400, 500, 600, 700, 800, 900],
    [1, 7],
]


@pytest.fixture(scope="module")
def models():
    """One SFT model, shared by the torch and gemm backends."""
    if not (run_dir(RUN) / "model.pt").exists():
        pytest.skip(f"runs/{RUN}/model.pt is not in the tree")
    torch_backend = backend.load(RUN, "torch", threads=2)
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
    gb = backend.load(RUN, "f32", threads=2, model=model)
    want = tb.prefill(prompt)
    got = gb.prefill(prompt)
    assert got.shape == want.shape
    assert float(np.abs(got - want).max()) < 1e-3
    assert int(got.argmax()) == int(want.argmax())


def test_gemm_f32_decode_parity(models):
    """A decode step must match the cached torch forward, not only prefill."""
    tb, model = models
    gb = backend.load(RUN, "f32", threads=2, model=model)
    tb.prefill(PROMPTS[0])
    gb.prefill(PROMPTS[0])
    for tid in (100, 200, 300, 400):
        want = tb.step(tid)
        got = gb.step(tid)
        assert float(np.abs(got - want).max()) < 1e-3
        assert int(got.argmax()) == int(want.argmax())


def test_gemm_q8_keeps_argmax(models):
    tb, model = models
    gb = backend.load(RUN, "q8", threads=2, model=model)
    want = tb.prefill(PROMPTS[0])
    got = gb.prefill(PROMPTS[0])
    assert got.shape == want.shape
    top_want, top_got = np.argsort(want)[-1], np.argsort(got)[-1]
    assert int(top_got) == int(top_want)


def test_t2_kind_loads(models):
    """Run T is the ternary model; the t2 path must produce finite logits."""
    tb, model = models
    gb = backend.load(RUN, "t2", threads=2, model=model)
    got = gb.prefill(PROMPTS[1])
    assert np.isfinite(got).all()
    assert got.shape == (model.cfg.vocab_size,)


def test_unknown_kind_is_rejected(models):
    with pytest.raises(ValueError):
        backend.load(RUN, "cuda", threads=1)


@pytest.mark.parametrize("kind", ["f32", "q8"])
def test_decode_32_steps_keep_argmax(models, kind):
    """The Thread requires 32 decode steps at each quantized format.

    The kernel backend keeps its own KV cache, so a decode step is where a cache
    layout difference would show up. The bar is 99 percent argmax agreement for
    f32 and 90 percent for q8.
    """
    tb, model = models
    gb = backend.load(RUN, kind, threads=1, model=model)
    tb.prefill(PROMPTS[0])
    gb.prefill(PROMPTS[0])
    hits = 0
    for i in range(32):
        tid = 100 + (i * 37) % 900
        hits += int(int(tb.step(tid).argmax()) == int(gb.step(tid).argmax()))
    # 32 steps catch a cache bug, not a 1% drift.
    # gemm_serve_bench.py --agreement gates q8.
    bar = 0.99 if kind == "f32" else 0.90
    assert hits >= bar * 32, f"{kind}: {hits} of 32 argmax matches"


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


class _KernelSpy:
    """The kernel module, with the ``deq`` and ``act`` of each call recorded."""

    def __init__(self, lg):
        self._lg = lg
        self.calls = []

    def __getattr__(self, name):
        return getattr(self._lg, name)

    def q8_gemm(self, x, wq, ws, k, threads=1, deq=False, act="row"):
        self.calls.append(("q8", x.shape[0], deq, act))
        return self._lg.q8_gemm(x, wq, ws, k, threads, deq=deq, act=act)

    def t2_gemm(self, x, packed, ws, k, threads=1, deq=False):
        self.calls.append(("t2", x.shape[0], deq, None))
        return self._lg.t2_gemm(x, packed, ws, k, threads, deq=deq)


@pytest.mark.parametrize("kind", ["q8", "t2"])
def test_gemm_deq_policy_follows_row_count(tiny, kind):
    """Decode rows use the int8 kernel and prefill rows use the deq kernel."""
    gb = backend.GemmBackend(tiny, kind, threads=1, deq_min_m=4)
    spy = _KernelSpy(gb.lg)
    gb.lg = spy
    gb.prefill([1, 2, 3, 4, 5, 6, 7, 8])
    prefill = list(spy.calls)
    spy.calls.clear()
    out = gb.step(9)
    decode = list(spy.calls)
    assert np.isfinite(out).all()
    assert prefill and {c[1] for c in prefill} == {8}
    assert all(c[2] is True for c in prefill)
    assert decode and {c[1] for c in decode} == {1}
    assert all(c[2] is False for c in decode)
    if kind == "q8":
        assert all(c[3] == "blk" for c in decode)


def test_gemm_default_deq_min_m_keeps_short_prompts_on_int8(tiny):
    """A prompt below DEQ_MIN_M rows runs the int8 kernel."""
    gb = backend.GemmBackend(tiny, "q8", threads=1)
    spy = _KernelSpy(gb.lg)
    gb.lg = spy
    gb.prefill(list(range(1, backend.DEQ_MIN_M)))
    assert all(c[2] is False for c in spy.calls)
    spy.calls.clear()
    gb.reset()
    gb.prefill(list(range(1, backend.DEQ_MIN_M + 1)))
    assert all(c[2] is True for c in spy.calls)


# -- little_vk -------------------------------------------------------------
# Sizes chosen so every padding path runs:
# - vocab 1002 pads the head row stride ldy to 1004.
# - ffn 129 pads the down projection K to 160 and the gate_up N to 258.
# - 2 KV heads for 8 query heads expose a wrong head mapping.
VK_CFG = dict(vocab_size=1002, hidden=128, n_layers=2, n_heads=8, n_kv_heads=2,
              ffn=129, ctx=256)
BOUND = 1e-3


@pytest.fixture(scope="module")
def tiny():
    """A random model whose logits have a real spread, so argmax is meaningful."""
    torch.manual_seed(7)
    model = Decoder(Config(**VK_CFG))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or name.endswith(("n1.weight", "n2.weight")):
                p.uniform_(0.8, 1.2)
            elif name == "embed.weight":
                p.normal_(0.0, 1.0)
            else:
                p.normal_(0.0, p.shape[-1] ** -0.5)
    return model.eval()


@pytest.fixture(scope="module")
def vk_ready():
    try:
        lv = backend._load_little_vk()
    except ModuleNotFoundError as e:
        pytest.skip(f"little_vk is not importable: {e}")
    try:
        lv.Ctx().close()
    except lv.VkError as e:
        pytest.skip(f"no usable Vulkan device: {e} (torch before backend also causes this)")


@pytest.fixture(scope="module")
def torch_tiny(tiny):
    return backend.TorchBackend(tiny, threads=1)


@pytest.fixture(scope="module")
def vk_tiny(tiny, vk_ready):
    vb = backend.load("F", "vk", model=tiny)
    yield vb
    vb.close()


def ids_of(n, seed):
    return [int(i) for i in np.random.default_rng(seed).integers(0, VK_CFG["vocab_size"], n)]


def assert_close(got, want):
    assert got.shape == want.shape
    assert float(np.abs(got - want).max()) <= BOUND


def test_vk_f32_greedy_decode_matches_torch_for_64_steps(torch_tiny, vk_tiny):
    prompt = ids_of(12, 1)
    want, got = torch_tiny.prefill(prompt), vk_tiny.prefill(prompt)
    for i in range(64):
        assert_close(got, want)
        assert int(got.argmax()) == int(want.argmax()), f"step {i}"
        tid = int(want.argmax())
        want, got = torch_tiny.step(tid), vk_tiny.step(tid)
    assert_close(got, want)


# Mixed order on purpose: a bucket must not leak rows from an earlier longer call.
@pytest.mark.parametrize("n", [17, 200, 1, 65, 3, 64, 16, 2])
def test_vk_prefill_then_steps_match_torch(torch_tiny, vk_tiny, n):
    prompt = ids_of(n, 100 + n)
    want, got = torch_tiny.prefill(prompt), vk_tiny.prefill(prompt)
    assert_close(got, want)
    assert int(got.argmax()) == int(want.argmax())
    for tid in ids_of(8, 200 + n):
        want, got = torch_tiny.step(tid), vk_tiny.step(tid)
        assert_close(got, want)
    assert vk_tiny.n == torch_tiny.cache.n == n + 8


def test_vk_logits_of_every_position_match_torch(tiny, vk_tiny):
    prompt = ids_of(40, 5)
    with torch.no_grad():
        want = tiny(torch.tensor([prompt], dtype=torch.long))[0].float().numpy()
    got = vk_tiny.logits(prompt)
    assert got.shape == (40, VK_CFG["vocab_size"])
    assert float(np.abs(got - want).max()) <= BOUND
    assert vk_tiny.n == 0


@pytest.mark.parametrize("kind", ["gemm", "vk"])
def test_prefill_past_ctx_raises_value_error(tiny, request, kind):
    if kind == "vk":
        request.getfixturevalue("vk_ready")
    b = backend.load("F", "f32" if kind == "gemm" else "vk", model=tiny)
    try:
        ctx = VK_CFG["ctx"]
        with pytest.raises(ValueError):
            b.prefill(ids_of(ctx + 1, 3))
        b.prefill(ids_of(ctx, 3))
        with pytest.raises(ValueError):
            b.step(0)
    finally:
        if hasattr(b, "close"):
            b.close()


@pytest.mark.parametrize("kind", ["vk-q8", "vk-t2"])
def test_vk_quantized_kinds_run_their_own_format(tiny, torch_tiny, vk_ready, kind):
    """A quantized kind must differ from f32 and still track it."""
    prompt = ids_of(20, 9)
    want = torch_tiny.prefill(prompt)
    b = backend.load("F", kind, model=tiny)
    try:
        got = b.prefill(prompt)
    finally:
        b.close()
    assert np.isfinite(got).all()
    assert float(np.abs(got - want).max()) > BOUND
    rel = float(np.sqrt(np.mean((got - want) ** 2) / np.mean(want ** 2)))
    assert rel < (0.15 if kind == "vk-q8" else 1.0), f"{kind}: relative error {rel:.3f}"


def test_kind_for_names_the_load_kind():
    assert backend.kind_for("gemm", "q8") == "q8"
    assert backend.kind_for("vk", "f32") == "vk"
    assert backend.kind_for("vk", "q8") == "vk-q8"
    assert backend.kind_for("vk", "t2") == "vk-t2"
    assert set(backend.kind_for("vk", q) for q in ("f32", "q8", "t2")) <= set(backend.KINDS)


def test_unknown_vk_kind_is_rejected(tiny):
    with pytest.raises(ValueError):
        backend.VkBackend(tiny, "vk-q4")


def run_python(code, **env):
    """Run ``code`` in a fresh interpreter, so module state starts empty."""
    e = {**os.environ, **env, "PYTHONPATH": os.pathsep.join(
        [str(TRAIN), str(ROOT / "gemm" / "python")])}
    out = subprocess.run([sys.executable, "-c", code], cwd=TRAIN, env=e, text=True,
                         capture_output=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_torch_and_gemm_kinds_never_import_little_vk():
    code = """
import sys
import backend
from model import Config, Decoder
m = Decoder(Config(vocab_size=64, hidden=64, n_layers=1, n_heads=4, n_kv_heads=1, ffn=64, ctx=32))
for kind in ("torch", "f32", "q8"):
    backend.load("F", kind, model=m).prefill([1, 2, 3])
print("little_vk" in sys.modules)
"""
    assert run_python(code) == "False"


def test_corpus_env_selects_the_runs_directory():
    """``load("F")`` must ask for the checkpoint under the corpus in LITTLE_CORPUS."""
    code = """
import sys
import backend
import eval as ev
ev.load_run = lambda path, device: (print(path), sys.exit(0))
backend.load("F", "torch")
"""
    assert run_python(code, LITTLE_CORPUS="wikien") == str(TRAIN / "runs" / "wikien" / "F" / "model.pt")
    assert run_python(code, LITTLE_CORPUS="") == str(TRAIN / "runs" / "F" / "model.pt")


def test_load_reads_the_checkpoint_under_the_active_corpus(tiny, tmp_path, monkeypatch):
    """The loaded backend must hold the weights of the file under common.RUNS."""
    import common
    run = tmp_path / "wikien" / "F"
    run.mkdir(parents=True)
    torch.save({"config": tiny.cfg.dict(), "state_dict": tiny.state_dict()}, run / "model.pt")
    monkeypatch.setattr(common, "RUNS", tmp_path / "wikien")
    assert backend.run_path("F") == run / "model.pt"
    prompt = ids_of(9, 4)
    got = backend.load("F", "torch").prefill(prompt)
    want = backend.TorchBackend(tiny).prefill(prompt)
    assert np.allclose(got, want, atol=1e-6)


# -- corpus guard ----------------------------------------------------------
def save_checkpoint(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.cfg.dict(), "state_dict": model.state_dict()}, path)


@pytest.fixture
def runs_tree(tiny, tmp_path, monkeypatch):
    """A fake train directory with `CORPUS` empty, the way an unset env loads."""
    import common
    monkeypatch.setattr(common, "TRAIN_DIR", tmp_path)
    monkeypatch.setattr(common, "CORPUS", "")
    return tmp_path / "runs"


def test_corpus_guard_rejects_a_run_of_another_corpus(tiny, runs_tree):
    """A wikien run loaded without LITTLE_CORPUS would use the wrong tokenizer."""
    import chat
    import eval as ev
    path = runs_tree / "wikien" / "X" / "model.pt"
    save_checkpoint(tiny, path)
    for load in (chat.load_checkpoint, lambda p: ev.load_run(p, "cpu")):
        with pytest.raises(ValueError, match=r"LITTLE_CORPUS=wikien"):
            load(path)


def test_corpus_guard_allows_matching_and_outside_paths(tiny, runs_tree, tmp_path, monkeypatch):
    import chat
    import common
    import eval as ev
    inside = runs_tree / "wikien" / "X" / "model.pt"
    legacy = runs_tree / "F" / "model.pt"
    outside = tmp_path / "elsewhere" / "model.pt"
    for path in (inside, legacy, outside):
        save_checkpoint(tiny, path)
    # Outside runs/: no check, whatever the corpus.
    assert chat.load_checkpoint(outside)[0].cfg == tiny.cfg
    assert ev.load_run(outside, "cpu")[0].cfg == tiny.cfg
    # Legacy layout under the empty corpus.
    assert chat.load_checkpoint(legacy)[0].cfg == tiny.cfg
    # Matching corpus.
    monkeypatch.setattr(common, "CORPUS", "wikien")
    assert chat.load_checkpoint(inside)[0].cfg == tiny.cfg
    assert ev.load_run(inside, "cpu")[0].cfg == tiny.cfg
    # A legacy run under a set corpus is a mismatch too.
    with pytest.raises(ValueError, match=r"unset LITTLE_CORPUS"):
        chat.load_checkpoint(legacy)
    # A different corpus names the one the run belongs to.
    monkeypatch.setattr(common, "CORPUS", "other")
    with pytest.raises(ValueError, match=r"LITTLE_CORPUS=wikien"):
        chat.load_checkpoint(inside)


def test_corpus_guard_follows_symlinked_run_dirs(tiny, runs_tree):
    """A link into a corpus directory must not hide the corpus of the target."""
    import chat
    save_checkpoint(tiny, runs_tree / "wikien" / "X" / "model.pt")
    (runs_tree / "link").symlink_to(runs_tree / "wikien" / "X", target_is_directory=True)
    with pytest.raises(ValueError, match=r"LITTLE_CORPUS=wikien"):
        chat.load_checkpoint(runs_tree / "link" / "model.pt")


def test_corpus_guard_treats_a_legacy_run_without_model_pt_as_legacy(tiny, runs_tree):
    """`runs/SFT_R1E/best.pt` has no sibling model.pt and is still a legacy run."""
    import chat
    save_checkpoint(tiny, runs_tree / "SFT_R1E" / "best.pt")
    assert chat.load_checkpoint(runs_tree / "SFT_R1E" / "best.pt")[0].cfg == tiny.cfg


def test_silu_handles_large_negative_float32_without_overflow():
    x = np.array([-1000.0, -100.0, -89.5, -1.0, 0.0, 1.0, 100.0], dtype=np.float32)
    with np.errstate(over="raise"):
        got = backend._silu(x)
    assert np.isfinite(got).all()
    assert np.allclose(got[:3], 0.0, atol=1e-30)
    assert np.isclose(got[3], -1.0 / (1.0 + np.exp(1.0)), atol=1e-6)
    assert got[4] == 0.0
    assert np.isclose(got[5], 1.0 / (1.0 + np.exp(-1.0)), atol=1e-6)
    assert np.isclose(got[6], 100.0, atol=1e-5)
