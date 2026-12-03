"""The device-resident step of ``--matmul vkstep`` against torch.

The config and CLI tests need no device. The step tests need a Vulkan device and
skip with the driver error otherwise. The reference is the torch model in float64
with the clip and ``ManualAdamW`` of ``train.py``.

Entries whose gradient is near zero move by about lr whatever their size, because
Adam divides by sqrt(v), so one float32 rounding flips them. The loss therefore
gets a tight bound at every step and the parameters a looser one.
"""
import gc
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
RESUME_BOUND = 1.5e-3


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
    (dict(mla_dim=16), "MLA"),
    (dict(sparse_topk_blocks=2), "sparse"),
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


def test_sc10_c5_1_state_round_trip_is_exact(device):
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


def test_sc11_c5_2_loss_and_grads_match_torch(device):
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


def test_looped_loss_and_grads_match_torch(device):
    over = dict(n_layers=4, n_prelude=1, n_coda=1, n_loops=3, loop_inject=True)
    model = _model(**over)
    b = _batches(1)[0]
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    try:
        dev_loss = trainer.step.loss(b.numpy())
        grads = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s))).reshape(s)
                 for n, s in trainer.step.shapes.items()}
    finally:
        trainer.close()
    ref = _model(**over).double()
    loss = _torch_loss(ref, b)
    loss.backward()
    assert abs(dev_loss - float(loss.detach())) / float(loss.detach()) < LOSS_BOUND
    worst = {n: _rel_rms(grads[n], p.grad.numpy()) for n, p in ref.named_parameters()}
    assert max(worst.values()) < GRAD_BOUND, worst


@pytest.mark.parametrize("loop_inject", [True, False])
def test_looped_truncated_bptt_matches_torch(device, loop_inject):
    over = dict(n_layers=4, n_prelude=1, n_coda=1, n_loops=4, loop_bptt=2, loop_inject=loop_inject)
    model = _model(**over)
    b = _batches(1)[0]
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    try:
        dev_loss = trainer.step.loss(b.numpy())
        grads = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s))).reshape(s)
                 for n, s in trainer.step.shapes.items()}
    finally:
        trainer.close()
    ref = _model(**over).double()
    loss = _torch_loss(ref, b)
    loss.backward()
    assert abs(dev_loss - float(loss.detach())) / float(loss.detach()) < LOSS_BOUND
    worst = {
        n: _rel_rms(grads[n], p.grad.numpy() if p.grad is not None else np.zeros_like(grads[n]))
        for n, p in ref.named_parameters()
    }
    assert max(worst.values()) < GRAD_BOUND, worst


@pytest.mark.parametrize("loop_inject", [False, True])
@pytest.mark.parametrize("loop_bptt", [0, 2])
def test_loop_norm_loss_and_grads_match_torch(device, loop_inject, loop_bptt):
    over = dict(n_layers=4, n_prelude=1, n_coda=1, n_loops=4,
                loop_inject=loop_inject, loop_norm=True, loop_bptt=loop_bptt)
    model = _model(**over)
    b = _batches(1)[0]
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ)
    try:
        dev_loss = trainer.step.loss(b.numpy())
        grads = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s))).reshape(s)
                 for n, s in trainer.step.shapes.items()}
    finally:
        trainer.close()
    ref = _model(**over).double()
    loss = _torch_loss(ref, b)
    loss.backward()
    assert abs(dev_loss - float(loss.detach())) / float(loss.detach()) < LOSS_BOUND
    worst = {
        n: _rel_rms(grads[n], p.grad.numpy() if p.grad is not None else np.zeros_like(grads[n]))
        for n, p in ref.named_parameters()
    }
    assert max(worst.values()) < GRAD_BOUND, worst


def test_looped_fp16_step_matches_torch(device):
    """VkStepTrainer(..., fp16=True) runs forward+backward+AdamW on a looped model within FP16 tolerance."""
    over = dict(n_layers=4, n_prelude=1, n_coda=1, n_loops=3, loop_inject=True)
    model = _model(**over)
    b = _batches(1)[0]
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ, fp16=True)
    try:
        dev_loss, dev_gnorm = trainer.train_step(b.numpy(), LRS[0], CLIP)
        grads = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s))).reshape(s)
                 for n, s in trainer.step.shapes.items()}
        dev_params = trainer.step.get_params()
    finally:
        trainer.close()
    ref = _model(**over).double()
    opt = ManualAdamW(ref.param_groups(WD), LRS[0], betas=(0.9, 0.95))
    opt.zero_grad()
    loss = _torch_loss(ref, b)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(ref.parameters()), CLIP)
    opt.step()
    assert np.isfinite(dev_loss) and np.isfinite(dev_gnorm)
    assert abs(dev_loss - float(loss.detach())) / float(loss.detach()) < 5e-3
    assert all(np.all(np.isfinite(g)) for g in grads.values())
    assert all(np.all(np.isfinite(p)) for p in dev_params.values())


def test_masked_sft_loss_and_grads_match_torch(device):
    """Masked SFT loss + valid_vocab logit masking on a looped model with vocab_size % 16 == 8."""
    import sft as SFT
    vocab, valid_v = 264, 259  # 264 % 16 == 8 (same alignment as CHAT_VOCAB=8200, MASKED_FROM=8195)
    over = dict(vocab_size=vocab, n_layers=4, n_prelude=1, n_coda=1, n_loops=2, loop_inject=True)
    model = _model(**over)
    g = torch.Generator().manual_seed(11)
    x = torch.randint(0, valid_v, (BATCH, SEQ - 1), generator=g)
    y = torch.randint(0, valid_v, (BATCH, SEQ - 1), generator=g)
    m = (torch.rand((BATCH, SEQ - 1), generator=g) > 0.4).long()
    m[0, :] = 0  # exercise an all-masked sequence too
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ - 1, micro=2, valid_vocab=valid_v, masked=True)
    try:
        dev_loss, dev_gnorm = trainer.train_step_masked(x.numpy(), y.numpy(), m.numpy(), LRS[0], CLIP)
        dev_params = trainer.step.get_params()
    finally:
        trainer.close()
    ref = _model(**over).double()
    opt = ManualAdamW(ref.param_groups(WD), LRS[0], betas=(0.9, 0.95))
    opt.zero_grad()
    logits = ref(x)
    logits[..., valid_v:] = -1e9
    nll, count = SFT.masked_nll(logits, y, m)
    loss = nll / count.clamp(min=1.0)
    loss.backward()
    ref_gnorm = float(torch.nn.utils.clip_grad_norm_(list(ref.parameters()), CLIP))
    opt.step()
    assert abs(dev_loss - float(loss.detach())) / float(loss.detach()) < LOSS_BOUND
    assert abs(dev_gnorm - ref_gnorm) / ref_gnorm < GRAD_BOUND
    worst = {n: _rel_rms(dev_params[n], p.detach().numpy()) for n, p in ref.named_parameters()}
    assert max(worst.values()) < PARAM_BOUND, worst


def test_eval_nll_matches_torch_unmasked_and_masked_non_multiple_micro(device):
    """GPU-side eval_nll matches float64 torch masked_nll for unmasked and masked+valid_vocab,
    including batch sizes that are not multiples of micro, without modifying gradients."""
    import sft as SFT
    vocab, valid_v = 264, 259
    over = dict(vocab_size=vocab, n_layers=4, n_prelude=1, n_coda=1, n_loops=2, loop_inject=True)
    model = _model(**over)
    n_seq = 5  # non-multiple of micro=2
    g = torch.Generator().manual_seed(29)
    x = torch.randint(0, valid_v, (n_seq, SEQ - 1), generator=g)
    y = torch.randint(0, valid_v, (n_seq, SEQ - 1), generator=g)
    m = (torch.rand((n_seq, SEQ - 1), generator=g) > 0.4).long()
    m[0, :] = 0  # all-masked sequence
    trainer = vk_step.VkStepTrainer(model, WD, BATCH, SEQ - 1, micro=2, valid_vocab=valid_v, masked=True)
    try:
        # Capture initial grads buffer (zeroed or arbitrary) and verify eval_nll does not touch it.
        grads_before = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s))).copy()
                        for n, s in trainer.step.shapes.items()}
        dev_unmasked_nll, dev_unmasked_cnt = trainer.eval_nll(x.numpy(), y.numpy())
        dev_masked_nll, dev_masked_cnt = trainer.eval_nll(x.numpy(), y.numpy(), m.numpy())
        grads_after = {n: trainer.step.grads[n].read(np.float32, int(np.prod(s)))
                       for n, s in trainer.step.shapes.items()}
        assert all(np.array_equal(grads_before[n], grads_after[n]) for n in grads_before)
    finally:
        trainer.close()

    ref = _model(**over).double()
    with torch.no_grad():
        logits = ref(x)
        logits[..., valid_v:] = -1e9
        ref_unmasked_nll, ref_unmasked_cnt = SFT.masked_nll(logits, y, torch.ones_like(m))
        ref_masked_nll, ref_masked_cnt = SFT.masked_nll(logits, y, m)

    assert dev_unmasked_cnt == int(ref_unmasked_cnt) == n_seq * (SEQ - 1)
    assert dev_masked_cnt == int(ref_masked_cnt)
    assert abs(dev_unmasked_nll - float(ref_unmasked_nll)) / float(ref_unmasked_nll) < LOSS_BOUND
    assert abs(dev_masked_nll - float(ref_masked_nll)) / float(ref_masked_nll) < LOSS_BOUND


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


# --- Gradient accumulation (S7) ---

def _trainer(model, micro=None, batch=BATCH):
    return vk_step.VkStepTrainer(model, WD, batch, SEQ, micro=micro)


def test_sc14_c7_1_accumulated_step_matches_one_pass(device):
    """Four sequences in one pass and in two passes of two: the same loss, norm and parameters."""
    batches = _batches(STEPS)
    one, two = _trainer(_model()), _trainer(_model(), micro=2)
    try:
        assert one.adamw.acc is None and two.adamw.acc is not None
        assert (one.step.batch, two.step.batch) == (4, 2)
        for b, lr in zip(batches, LRS):
            loss_one, norm_one = one.train_step(b.numpy(), lr, CLIP)
            loss_two, norm_two = two.train_step(b.numpy(), lr, CLIP)
            assert abs(loss_one - loss_two) / loss_one < 1e-4, (loss_one, loss_two)
            assert abs(norm_one - norm_two) / norm_one < 1e-4, (norm_one, norm_two)
            got, want = two.step.get_params(), one.step.get_params()
            worst = {n: _rel_rms(got[n], want[n]) for n in want}
            assert max(worst.values()) < 1e-4, worst
    finally:
        one.close()
        two.close()


def test_four_passes_of_one_sequence_match_one_pass(device):
    b = _batches(1)[0].numpy()
    one, four = _trainer(_model()), _trainer(_model(), micro=1)
    try:
        loss_one, norm_one = one.train_step(b, LRS[0], CLIP)
        loss_four, norm_four = four.train_step(b, LRS[0], CLIP)
        assert abs(loss_one - loss_four) / loss_one < 1e-4
        assert abs(norm_one - norm_four) / norm_one < 1e-4
        got, want = four.step.get_params(), one.step.get_params()
        assert max(_rel_rms(got[n], want[n]) for n in want) < 1e-4
    finally:
        one.close()
        four.close()


@pytest.mark.parametrize("micro", [0, -2, 3, 8, 2.0, True])
def test_given_micro_that_does_not_divide_the_batch_when_built_then_value_error_before_any_device(
        monkeypatch, micro):
    monkeypatch.setattr(vk_autograd, "_load_little_vk", lambda: pytest.fail("device touched"))
    monkeypatch.setattr(vk_step, "dims_of", lambda cfg: None)
    with pytest.raises(ValueError, match="micro"):
        vk_step.VkStepTrainer(_model(), WD, BATCH, SEQ, micro=micro)


def test_given_no_micro_when_built_then_one_pass_and_no_accumulator(device):
    trainer = _trainer(_model())
    try:
        assert (trainer.micro, trainer.passes, trainer.adamw.acc) == (BATCH, 1, None)
    finally:
        trainer.close()


def test_given_a_wrong_batch_shape_when_stepped_then_value_error_and_nothing_changes(device):
    trainer = _trainer(_model(), micro=2)
    try:
        before = trainer.step.get_params()
        with pytest.raises(ValueError, match="shape"):
            trainer.train_step(_batches(1)[0].numpy()[:2], 1e-3, CLIP)
        assert all(np.array_equal(trainer.step.get_params()[n], before[n]) for n in before)
        assert trainer.adamw.t == 0
    finally:
        trainer.close()


def test_given_a_bad_token_in_a_later_pass_when_stepped_then_the_earlier_passes_are_dropped(device):
    b = _batches(1)[0].numpy().copy()
    bad = b.copy()
    bad[3, 5] = TINY["vocab_size"]
    trainer, fresh = _trainer(_model(), micro=2), _trainer(_model(), micro=2)
    try:
        with pytest.raises(ValueError):
            trainer.train_step(bad, 1e-3, CLIP)
        assert trainer.adamw.t == 0
        # The first pass of `bad` was accumulated and dropped, so this step equals a fresh trainer's.
        got, want = trainer.train_step(b, 1e-3, CLIP), fresh.train_step(b, 1e-3, CLIP)
        assert got == want
        p, q = trainer.step.get_params(), fresh.step.get_params()
        assert all(np.array_equal(p[n], q[n]) for n in p)
    finally:
        trainer.close()
        fresh.close()


def test_given_a_nonfinite_gradient_when_accumulating_then_parameters_stay_and_the_next_step_runs(device):
    trainer = _trainer(_model(), micro=2)
    try:
        before = trainer.step.get_params()
        trainer.step.set_params({**before, "norm.weight": np.full_like(before["norm.weight"], np.inf)})
        with pytest.raises(FloatingPointError):
            trainer.train_step(_batches(1)[0].numpy(), 1e-3, CLIP)
        trainer.step.set_params(before)
        loss, norm = trainer.train_step(_batches(1)[0].numpy(), 1e-3, CLIP)
        assert np.isfinite(loss) and np.isfinite(norm)
    finally:
        trainer.close()


# --- Optimizer state (S6) ---

def test_opt_state_has_the_vkstep_kind_and_torch_tensors(device):
    trainer = _trainer(_model())
    try:
        trainer.train_step(_batches(1)[0].numpy(), 1e-3, CLIP)
        state = trainer.opt_state()
        assert state.keys() == {"kind", "t", "m", "v"}
        assert state["kind"] == "vkstep" and state["t"] == 1 and isinstance(state["t"], int)
        for key in ("m", "v"):
            assert list(state[key]) == list(trainer.step.shapes)
            for n, x in state[key].items():
                assert isinstance(x, torch.Tensor) and x.dtype == torch.float32, (key, n)
                assert tuple(x.shape) == trainer.step.shapes[n]
        assert any(x.abs().sum() > 0 for x in state["m"].values())
    finally:
        trainer.close()


@pytest.mark.parametrize("micro", [None, 2])
def test_given_a_saved_opt_state_when_loaded_into_a_new_trainer_then_the_next_step_is_bit_equal(
        device, tmp_path, micro):
    """Through torch.save and torch.load(weights_only=True), as the checkpoint does."""
    batches = _batches(3)
    model = _model()
    first = _trainer(model, micro=micro)
    try:
        for b, lr in zip(batches[:2], LRS):
            first.train_step(b.numpy(), lr, CLIP)
        first.sync_to(model)
        torch.save({"opt": first.opt_state()}, tmp_path / "ck.pt")
        state = torch.load(tmp_path / "ck.pt", map_location="cpu", weights_only=True)["opt"]
        second = _trainer(model, micro=micro)
        try:
            second.load_opt_state(state)
            assert second.adamw.t == 2
            want = first.train_step(batches[2].numpy(), LRS[2], CLIP)
            assert second.train_step(batches[2].numpy(), LRS[2], CLIP) == want
            got, ref = second.step.get_params(), first.step.get_params()
            assert all(np.array_equal(got[n], ref[n]) for n in ref)
        finally:
            second.close()
    finally:
        first.close()


@pytest.mark.parametrize("state", [
    {"kind": "torch", "t": 0, "m": {}, "v": {}},
    {"t": 0, "m": [], "v": []},
    {"kind": "vkstep", "t": 0},
    {"kind": "vkstep", "t": -1, "m": {}, "v": {}},
    "vkstep",
], ids=["other_kind", "torch_adamw_state", "missing_moments", "bad_t", "not_a_dict"])
def test_given_a_state_of_another_kind_when_loaded_then_value_error_and_the_moments_stay(device, state):
    trainer = _trainer(_model())
    try:
        trainer.train_step(_batches(1)[0].numpy(), 1e-3, CLIP)
        before = trainer.opt_state()
        with pytest.raises(ValueError):
            trainer.load_opt_state(state)
        after = trainer.opt_state()
        assert after["t"] == before["t"]
        assert all(torch.equal(after[k][n], before[k][n]) for k in ("m", "v") for n in before[k])
    finally:
        trainer.close()


# --- train.py: resume and --micro ---

@pytest.fixture
def run_in(tmp_path, monkeypatch, train_main):
    """Runs train.main in a temporary run directory on random token files, so no corpus is read."""
    import common
    import data
    tokens = tmp_path / "tokens"
    tokens.mkdir()
    rng = np.random.default_rng(0)
    # 64 train chunks cover 6 steps at batch 4. The 8 val chunks all go into the validation subset.
    for split, chunks in (("train", 64), ("val", 8)):
        rng.integers(0, M.Config().vocab_size, chunks * train_main.CTX + 1, dtype=np.uint16).tofile(tokens / f"{split}.bin")
    monkeypatch.setattr(data, "TOKENS", tokens)
    # bits_per_byte reads meta.json of the corpus in LITTLE_CORPUS, so fix the value it caches.
    monkeypatch.setattr(common, "_bytes_per_token", 4.0)
    monkeypatch.setattr(train_main, "run_dir", lambda run, smoke=False: tmp_path / "run")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")
    threads = torch.get_num_threads()
    import gemm_autograd
    gemm_threads = gemm_autograd._THREADS

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["train.py", "--run", "F", "--smoke", "6", "--ckpt-every", "3",
                                          "--batch", "2", *argv])
        train_main.main()

    yield run
    torch.set_num_threads(threads)
    gemm_autograd.set_threads(gemm_threads)


class Stop(BaseException):
    """Ends a run right after a checkpoint, as a killed process would."""


def _stop_after_checkpoint(train_main, monkeypatch, step):
    real = train_main.save_atomic

    def save(obj, path):
        real(obj, path)
        if path.name == "ckpt.pt" and obj["step"] == step:
            raise Stop

    monkeypatch.setattr(train_main, "save_atomic", save)
    return real


def _final_params(tmp_path, name="run"):
    return torch.load(tmp_path / name / "model.pt", map_location="cpu")["state_dict"]


def _events(tmp_path, kind):
    import json
    lines = (tmp_path / "run" / "log.jsonl").read_text().splitlines()
    return [e for e in map(json.loads, lines) if e["event"] == kind]


def _assert_resumed_like_unbroken(unbroken, resumed):
    """The relative L2 gap is under RESUME_BOUND, as torch CPU kernels are not bit-deterministic here."""
    assert unbroken.keys() == resumed.keys()
    gap = sum(float((unbroken[n].double() - resumed[n].double()).pow(2).sum()) for n in unbroken)
    size = sum(float(unbroken[n].double().pow(2).sum()) for n in unbroken)
    assert (gap / size) ** 0.5 < RESUME_BOUND, (gap / size) ** 0.5


def _run_to_the_end_and_to_a_stop(train_main, monkeypatch, tmp_path, run_in, *argv, before_resume=None):
    """The final model.pt of an unbroken run, and of a run stopped at step 3 and resumed.

    before_resume is called with no arguments after the stop, to break the resume on purpose.
    """
    run_in(*argv)
    unbroken = _final_params(tmp_path)
    (tmp_path / "run").rename(tmp_path / "unbroken")
    real = _stop_after_checkpoint(train_main, monkeypatch, 3)
    with pytest.raises(Stop):
        run_in(*argv)
    assert not (tmp_path / "run" / "model.pt").exists()
    assert torch.load(tmp_path / "run" / "ckpt.pt", map_location="cpu")["step"] == 3
    monkeypatch.setattr(train_main, "save_atomic", real)
    gc.collect()
    if before_resume:
        before_resume()
    run_in(*argv, "--resume")
    return unbroken, _final_params(tmp_path)


def test_sc13_c6_2_resume_equals_unbroken_run(device, train_main, run_in, monkeypatch, tmp_path):
    unbroken, resumed = _run_to_the_end_and_to_a_stop(train_main, monkeypatch, tmp_path, run_in,
                                                      "--matmul", "vkstep")
    _assert_resumed_like_unbroken(unbroken, resumed)
    ck = torch.load(tmp_path / "run" / "ckpt.pt", map_location="cpu")
    assert ck["opt"]["kind"] == "vkstep" and ck["opt"]["t"] == 6
    assert [e["start_step"] for e in _events(tmp_path, "config")] == [0, 3]


def test_c6_2_resume_with_accumulation_equals_unbroken_run(device, train_main, run_in, monkeypatch, tmp_path):
    unbroken, resumed = _run_to_the_end_and_to_a_stop(train_main, monkeypatch, tmp_path, run_in,
                                                      "--matmul", "vkstep", "--micro", "1")
    _assert_resumed_like_unbroken(unbroken, resumed)


def test_a_torch_path_run_still_resumes_from_its_own_checkpoint(train_main, run_in, monkeypatch, tmp_path):
    unbroken, resumed = _run_to_the_end_and_to_a_stop(train_main, monkeypatch, tmp_path, run_in,
                                                      "--matmul", "torch", "--micro", "1")
    _assert_resumed_like_unbroken(unbroken, resumed)
    assert isinstance(torch.load(tmp_path / "run" / "ckpt.pt", map_location="cpu")["opt"]["m"], list)


@pytest.mark.parametrize("argv, cls, load", [
    (("--matmul", "torch", "--micro", "1"), ManualAdamW, "load_state_dict"),
    (("--matmul", "vkstep"), vk_step.VkStepTrainer, "load_opt_state"),
], ids=["torch", "vkstep"])
def test_a_resume_that_loses_the_step_count_does_not_equal_the_unbroken_run(
        request, train_main, run_in, monkeypatch, tmp_path, argv, cls, load):
    if "vkstep" in argv:
        request.getfixturevalue("device")
    real = getattr(cls, load)

    def lose_t():
        monkeypatch.setattr(cls, load, lambda self, state: real(self, {**state, "t": 0}))

    unbroken, resumed = _run_to_the_end_and_to_a_stop(train_main, monkeypatch, tmp_path, run_in,
                                                      *argv, before_resume=lose_t)
    with pytest.raises(AssertionError):
        _assert_resumed_like_unbroken(unbroken, resumed)


def _write_checkpoint(tmp_path, **over):
    cfg = M.Config()
    model = M.Decoder(cfg)
    ck = {"step": 2, "config": cfg.dict(), "state_dict": {k: v.detach() for k, v in model.state_dict().items()}}
    ck.update(over)
    (tmp_path / "run").mkdir()
    torch.save(ck, tmp_path / "run" / "ckpt.pt")
    return model


def _exit_of(run_in, *argv):
    with pytest.raises(SystemExit) as exc:
        run_in("--resume", *argv)
    return str(exc.value)


def test_given_a_torch_path_checkpoint_when_vkstep_resumes_then_exit_names_both_kinds(run_in, tmp_path):
    model = _write_checkpoint(tmp_path)
    ck = torch.load(tmp_path / "run" / "ckpt.pt", map_location="cpu")
    ck["opt"] = ManualAdamW(model.param_groups(WD), 1e-3).state_dict()
    torch.save(ck, tmp_path / "run" / "ckpt.pt")
    msg = _exit_of(run_in, "--matmul", "vkstep")
    assert "ckpt.pt" in msg and "vkstep" in msg and "torch" in msg


def test_given_an_old_vkstep_checkpoint_without_opt_when_vkstep_resumes_then_exit_says_so(run_in, tmp_path):
    _write_checkpoint(tmp_path)
    msg = _exit_of(run_in, "--matmul", "vkstep")
    assert "no optimizer state" in msg and "vkstep" in msg


@pytest.mark.parametrize("path", ["torch", "gemm", "vk"])
def test_given_a_vkstep_checkpoint_when_a_torch_path_resumes_then_exit_names_vkstep(run_in, tmp_path, path):
    _write_checkpoint(tmp_path, opt={"kind": "vkstep", "t": 2, "m": {}, "v": {}})
    msg = _exit_of(run_in, "--matmul", path, "--micro", "1")
    assert "ckpt.pt" in msg and "--matmul vkstep" in msg


def test_given_a_checkpoint_without_opt_when_a_torch_path_resumes_then_exit_says_so(run_in, tmp_path):
    _write_checkpoint(tmp_path)
    msg = _exit_of(run_in, "--matmul", "torch", "--micro", "1")
    assert "no optimizer state" in msg and "--matmul torch" in msg


def test_given_a_damaged_vkstep_state_when_resumed_then_exit_names_the_checkpoint(device, run_in, tmp_path):
    _write_checkpoint(tmp_path, opt={"kind": "vkstep", "t": 2, "m": {}, "v": {}})
    msg = _exit_of(run_in, "--matmul", "vkstep")
    assert "ckpt.pt" in msg and "m has the wrong names" in msg


def test_sc15_micro_reaches_the_device_step(device, run_in, tmp_path):
    run_in("--matmul", "vkstep", "--batch", "4", "--micro", "2")
    (config,) = _events(tmp_path, "config")
    assert config["batch"] == 4 and config["micro"] == 2
    assert "micro_ignored" not in config and "vkstep_attn" in config
    losses = [e["loss"] for e in _events(tmp_path, "train")]
    assert losses and np.isfinite(losses).all()
    assert _final_params(tmp_path).keys()


def test_given_no_micro_when_vkstep_runs_then_micro_is_the_batch(device, run_in, tmp_path):
    run_in("--matmul", "vkstep", "--batch", "4")
    assert _events(tmp_path, "config")[0]["micro"] == 4


def test_vkstep_validation_reads_the_device_weights(device, train_main, run_in, tmp_path):
    """The val event of a vkstep run holds the loss of the trained weights, not of the torch copy.

    The validation at step 6 comes before the checkpoint of that step, so only its own sync puts the
    device weights into the torch model. Without it the loss would be that of the initial weights.
    """
    import data
    import engine
    run_in("--matmul", "vkstep", "--val-every", "6")
    (val,) = _events(tmp_path, "val")
    assert val["step"] == 6
    val_tok = data.open_tokens("val")
    val_ids = data.val_subset(data.chunk_count(len(val_tok)))[:64]

    def loss_of(model):
        return round(engine.evaluate(model, val_tok, val_ids, engine.get_device("cpu"),
                                     batch=16, ctx=train_main.CTX), 4)

    trained = M.Decoder(M.Config())
    trained.load_state_dict(_final_params(tmp_path))
    torch.manual_seed(0)
    initial = M.Decoder(M.Config())
    assert val["val_nats"] == loss_of(trained)
    assert val["val_nats"] != loss_of(initial)


def test_given_a_finished_vkstep_run_then_the_trainer_is_closed_once(device, run_in, monkeypatch):
    closed = []
    real = vk_step.VkStepTrainer.close

    def close(self):
        closed.append(self)
        real(self)

    monkeypatch.setattr(vk_step.VkStepTrainer, "close", close)
    run_in("--matmul", "vkstep")
    assert len(closed) == 1


def test_given_no_micro_when_a_torch_path_runs_then_micro_is_4_as_before(run_in, tmp_path):
    run_in("--matmul", "torch", "--batch", "8", "--smoke", "1")
    assert _events(tmp_path, "config")[0]["micro"] == 4


@pytest.mark.parametrize("micro", ["3", "0"])
def test_given_a_micro_that_does_not_divide_the_batch_when_run_then_exit(run_in, tmp_path, micro):
    with pytest.raises(SystemExit, match="multiple of --micro"):
        run_in("--matmul", "vkstep", "--batch", "4", "--micro", micro)
    assert not (tmp_path / "run").exists()


def test_given_a_micro_that_does_not_divide_the_batch_on_a_torch_path_then_no_run_directory(run_in, tmp_path):
    with pytest.raises(SystemExit, match="multiple of --micro"):
        run_in("--matmul", "torch", "--batch", "4", "--micro", "3")
    assert not (tmp_path / "run").exists()


def test_fp16_large_batch_attn_qkv_grads_do_not_underflow(device):
    """Regression test: at batch=32, seq=512 (m=16,384), FP16 activation grads stay unscaled so
    attention QKV gradients do not underflow into FP16 subnormals and match FP32 within < 5%."""
    cfg = M.Config()
    torch.manual_seed(0)
    model = M.Decoder(cfg)
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, cfg.vocab_size, (32, 513), dtype=np.int32)
    keys = ("blocks.1.attn.qkv.weight", "blocks.5.attn.qkv.weight")

    t32 = vk_step.VkStepTrainer(model, WD, 32, 512, fp16=False)
    try:
        loss32 = t32.step.loss(tokens)
        g32 = {k: t32.step.grads[k].read(np.float32, int(np.prod(t32.step.shapes[k]))) for k in keys}
    finally:
        t32.close()

    t16 = vk_step.VkStepTrainer(model, WD, 32, 512, fp16=True)
    try:
        loss16 = t16.step.loss(tokens)
        g16 = {k: t16.step.grads[k].read(np.float32, int(np.prod(t16.step.shapes[k]))) for k in keys}
    finally:
        t16.close()

    assert abs(loss16 - loss32) / abs(loss32) < 1e-2
    for k in keys:
        assert np.all(np.isfinite(g16[k])), f"{k} has non-finite FP16 grad"
        rel = float(np.linalg.norm(g16[k] - g32[k]) / max(np.linalg.norm(g32[k]), 1e-12))
        assert rel < 0.05, f"{k}: FP16 vs FP32 rel err {rel:.4f} (fp16_norm={np.linalg.norm(g16[k]):.6f}, fp32_norm={np.linalg.norm(g32[k]):.6f})"
