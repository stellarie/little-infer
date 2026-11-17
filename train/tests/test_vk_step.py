"""The device-resident step of ``--matmul vkstep`` against torch.

The config and CLI tests need no device. The step tests need a Vulkan device and
skip with the driver error otherwise. The reference is the torch model in float64
with the clip and ``ManualAdamW`` of ``train.py``.

Entries whose gradient is near zero move by about lr whatever their size, because
Adam divides by sqrt(v), so one float32 rounding flips them. The loss therefore
gets a tight bound at every step and the parameters a looser one.
"""
import sys

import numpy as np
import pytest

vk_autograd = pytest.importorskip("vk_autograd")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import model as M  # noqa: E402
import vk_step  # noqa: E402
from optim import ManualAdamW  # noqa: E402

TINY = dict(vocab_size=256, hidden=64, n_layers=2, n_heads=4, ffn=128, ctx=32)
BATCH, SEQ = 4, 32
STEPS = 5
LRS = (3e-3, 3e-3, 2e-3, 1e-3, 5e-4)
CLIP, WD = 0.5, 0.1
# Measured on this config: loss 3e-8 and parameters 9e-6 after five steps. The loss bound is about
# 15 float32 ulps over the measurement and the parameter and gradient bounds are the A1 and A2 bound.
LOSS_BOUND = 1e-6
PARAM_BOUND = 1e-4
GRAD_BOUND = 1e-4


@pytest.fixture(scope="module")
def device():
    try:
        trainer = vk_step.VkStepTrainer(M.Decoder(M.Config(**TINY)), WD, BATCH, SEQ)
    except RuntimeError as exc:
        pytest.skip(f"no usable Vulkan device: {exc}")
    trainer.close()


def _model(seed=0, **over):
    torch.manual_seed(seed)
    return M.Decoder(M.Config(**{**TINY, **over}))


def _batches(n, vocab=TINY["vocab_size"]):
    g = torch.Generator().manual_seed(7)
    return [torch.randint(0, vocab, (BATCH, SEQ + 1), generator=g) for _ in range(n)]


def _rel_rms(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return float(np.sqrt(np.mean((got - want) ** 2)) / max(np.sqrt(np.mean(want ** 2)), 1e-30))


def _torch_loss(model, b):
    logits = model(b[:, :-1])
    return F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), b[:, 1:].reshape(-1))


def _reference_run(batches, lrs):
    """Losses, per-step parameters and the first gradients of the float64 torch run."""
    model = _model().double()
    params = list(model.parameters())
    opt = ManualAdamW(model.param_groups(WD), lrs[0], betas=(0.9, 0.95))
    losses, snaps, grads = [], [], None
    for b, lr in zip(batches, lrs):
        opt.lr = lr
        opt.zero_grad()
        loss = _torch_loss(model, b)
        loss.backward()
        if grads is None:
            grads = {n: p.grad.clone().numpy() for n, p in model.named_parameters()}
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        losses.append(float(loss.detach()))
        snaps.append({n: p.detach().numpy().copy() for n, p in model.named_parameters()})
    return losses, snaps, grads


def test_given_dense_config_when_mapped_then_dims_carry_every_field():
    cfg = M.Config(**TINY, rope_theta=5000.0, eps=1e-5)
    d = vk_step.dims_of(cfg)
    assert (d.vocab_size, d.hidden, d.n_layers, d.n_heads, d.ffn, d.ctx) == (256, 64, 2, 4, 128, 32)
    assert (d.rope_theta, d.eps) == (5000.0, 1e-5)


@pytest.mark.parametrize("over, word", [
    (dict(ternary=True), "ternary"),
    (dict(moe_experts=4, moe_topk=2, moe_ffn=64), "MoE"),
    (dict(n_kv_heads=2), "KV head"),
])
def test_given_unsupported_config_when_checked_then_value_error_names_it(over, word):
    cfg = M.Config(**{**TINY, **over})
    with pytest.raises(ValueError, match=word):
        vk_step.check_config(cfg)
    with pytest.raises(ValueError, match=word):
        vk_step.VkStepTrainer(M.Decoder(cfg), WD, BATCH, SEQ)


def test_given_run_f_config_when_checked_then_it_is_supported():
    vk_step.check_config(M.Config())


def test_given_float64_model_when_built_then_value_error_before_any_device(monkeypatch):
    monkeypatch.setattr(vk_autograd, "_load_little_vk", lambda: pytest.fail("device touched"))
    monkeypatch.setattr(vk_step, "dims_of", lambda cfg: None)
    with pytest.raises(ValueError, match="float32"):
        vk_step.VkStepTrainer(_model().double(), WD, BATCH, SEQ)


def test_given_misaligned_hidden_when_built_then_value_error(device):
    with pytest.raises(ValueError, match="multiple of 16"):
        vk_step.VkStepTrainer(_model(hidden=72, n_heads=4, ffn=128), WD, BATCH, SEQ)


def test_c5_1_state_round_trip_is_exact(device):
    """The device copy of the init, then three steps, then sync_to: bit-equal to the device."""
    model = _model()
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    try:
        start = {n: v.numpy().copy() for n, v in model.state_dict().items()}
        got = trainer.step.get_params()
        assert all(np.array_equal(got[n], start[n]) for n in start)
        for b, lr in zip(_batches(3), LRS):
            trainer.train_step(b.numpy(), lr, CLIP)
        other = _model(seed=99)
        trainer.sync_to(other)
        got = trainer.step.get_params()
        assert any(not np.array_equal(got[n], start[n]) for n in start)
        for n, v in other.state_dict().items():
            assert np.array_equal(v.numpy(), got[n]), n
    finally:
        trainer.close()


def test_c5_2_loss_and_grads_match_torch(device):
    model = _model()
    b = _batches(1)[0]
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    try:
        dev_loss = trainer.step.loss(b.numpy())
        grads = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s))).reshape(s)
                 for n, s in trainer.step.shapes.items()}
    finally:
        trainer.close()
    ref = _model().double()
    loss = _torch_loss(ref, b)
    loss.backward()
    assert abs(dev_loss - float(loss.detach())) / float(loss.detach()) < LOSS_BOUND
    worst = {n: _rel_rms(grads[n], p.grad.numpy()) for n, p in ref.named_parameters()}
    assert max(worst.values()) < GRAD_BOUND, worst


def test_given_five_steps_when_compared_with_torch_then_losses_and_parameters_agree(device, capsys):
    batches = _batches(STEPS)
    want_loss, want_params, _ = _reference_run(batches, LRS)
    model = _model()
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    loss_err, param_err = [], []
    try:
        for b, lr, wl, wp in zip(batches, LRS, want_loss, want_params):
            loss, gnorm = trainer.train_step(b.numpy(), lr, CLIP)
            assert np.isfinite(gnorm)
            loss_err.append(abs(loss - wl) / wl)
            got = trainer.step.get_params()
            param_err.append(max(_rel_rms(got[n], wp[n]) for n in wp))
    finally:
        trainer.close()
    with capsys.disabled():
        print(f"\nvkstep parity loss errors {['%.1e' % e for e in loss_err]} "
              f"param errors {['%.1e' % e for e in param_err]}", file=sys.stderr)
    assert max(loss_err) < LOSS_BOUND, loss_err
    assert max(param_err) < PARAM_BOUND, param_err


def test_given_nonfinite_gradient_when_stepped_then_parameters_stay(device):
    model = _model()
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    try:
        before = trainer.step.get_params()
        trainer.step.set_params({**before, "norm.weight": np.full_like(before["norm.weight"], np.inf)})
        with pytest.raises(FloatingPointError):
            trainer.train_step(_batches(1)[0].numpy(), 1e-3, CLIP)
        after = trainer.step.get_params()
        assert all(np.array_equal(after[n], before[n]) for n in before if n != "norm.weight")
    finally:
        trainer.close()


@pytest.fixture
def train_main():
    """train.main and its argument parser, or a skip when its imports are missing (psutil)."""
    pytest.importorskip("psutil")
    import train
    return train


def test_given_vkstep_when_resume_then_exit_names_the_reason(train_main, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--run", "F", "--matmul", "vkstep",
                                      "--resume", "--smoke", "1", "--tag", "nodir"])
    with pytest.raises(SystemExit) as exc:
        train_main.main()
    assert "resume" in str(exc.value)


@pytest.mark.parametrize("run", ["T", "M", "MINI"])
def test_given_vkstep_when_run_is_not_dense_fp32_then_exit_names_the_reason(train_main, monkeypatch, run):
    monkeypatch.setattr(sys, "argv", ["train.py", "--run", run, "--matmul", "vkstep",
                                      "--smoke", "1", "--tag", "nodir"])
    with pytest.raises(SystemExit) as exc:
        train_main.main()
    assert "vkstep" in str(exc.value)


def test_given_vkstep_when_device_gpu_then_exit(train_main, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py", "--run", "F", "--matmul", "vkstep",
                                      "--device", "gpu", "--smoke", "1", "--tag", "nodir"])
    with pytest.raises(SystemExit) as exc:
        train_main.main()
    assert "--device cpu" in str(exc.value)
