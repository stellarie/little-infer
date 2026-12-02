import numpy as np
import pytest
import torch

from engine import get_device
from quant import (BLOCK, act_quantize_int8, act_ste, round_to_f16,
                   ternary_dequantize, ternary_quantize, ternary_weight)


def blocks_of(row, k):
    for s in range(0, k, BLOCK):
        yield row[s:s + BLOCK]


@pytest.mark.parametrize("n,k", [(5, 256), (4, 300), (3, 1024), (2, 100)])
def test_ternary_output_has_only_minus_scale_zero_plus_scale(n, k):
    # Catches blocks cut along the wrong axis, a wrong divisor on a partial
    # last block, and a scale that is not the fp16-rounded block mean.
    g = torch.Generator().manual_seed(1)
    w = torch.randn(n, k, generator=g) * 0.02
    codes, d = ternary_quantize(w)
    wq = ternary_dequantize(codes, d).numpy()
    wn = w.numpy().astype(np.float64)
    assert d.shape == (n, (k + BLOCK - 1) // BLOCK)
    for r in range(n):
        for b, (blk_q, blk_w) in enumerate(zip(blocks_of(wq[r], k), blocks_of(wn[r], k))):
            scale = np.float32(np.float16(np.abs(blk_w).mean()))
            assert d[r, b].item() == scale
            vals = set(np.unique(blk_q).tolist())
            assert vals <= {-float(scale), 0.0, float(scale)}
            assert len(vals) == 3  # random data uses all three levels
            nz = blk_q != 0
            assert (np.sign(blk_q[nz]) == np.sign(blk_w[nz])).all()


def test_ternary_codes_follow_round_to_nearest_scale_multiple():
    w = torch.tensor([[0.0, 0.4, 0.6, -0.4, -0.6, 1.9, -1.9, 0.0] * 16])  # K=128
    d = np.float32(np.float16(np.abs(w.numpy()).mean()))
    codes, _ = ternary_quantize(w)
    expect = np.clip(np.rint(w.numpy() / d), -1, 1)
    np.testing.assert_array_equal(codes.numpy(), expect)


def test_all_zero_block_quantizes_to_zero_without_nan():
    w = torch.zeros(2, 256)
    w[1, 128:] = 0.01
    codes, d = ternary_quantize(w)
    assert torch.isfinite(d).all()
    assert (codes[0] == 0).all() and (codes[1, :128] == 0).all()
    assert (ternary_dequantize(codes, d)[1, 128:] != 0).all()


def test_weight_ste_passes_gradient_unchanged():
    w = (torch.randn(8, 256) * 0.02).requires_grad_(True)
    g = torch.randn(8, 256)
    (ternary_weight(w) * g).sum().backward()
    torch.testing.assert_close(w.grad, g, rtol=0, atol=0)


def test_activation_ste_passes_gradient_unchanged():
    x = torch.randn(6, 64, requires_grad=True)
    g = torch.randn(6, 64)
    (act_ste(x) * g).sum().backward()
    torch.testing.assert_close(x.grad, g, rtol=0, atol=0)


def test_quant_linear_weight_gradient_uses_quantized_activations():
    # Downstream state: dL/dW must equal g^T @ x_q, the straight-through gradient.
    from model import QuantLinear
    torch.manual_seed(0)
    lin = QuantLinear(256, 32, ternary=True)
    torch.nn.init.normal_(lin.weight, std=0.02)
    x = torch.randn(10, 256)
    g = torch.randn(10, 32)
    (lin(x) * g).sum().backward()
    codes, scale = act_quantize_int8(x)
    torch.testing.assert_close(lin.weight.grad, g.t() @ (codes * scale),
                               rtol=1e-5, atol=1e-5)


def test_activation_quantizer_range_and_error():
    x = torch.randn(7, 300) * 5
    x[3] = 0.0
    codes, scale = act_quantize_int8(x)
    assert (codes == codes.round()).all()
    assert codes.abs().max() <= 127
    assert (codes[[0, 1, 2, 4, 5, 6]].abs().amax(-1) == 127).all()  # row absmax maps to 127
    deq = codes * scale
    assert (deq[3] == 0).all()
    err = (deq - x).abs()
    assert (err <= scale / 2 + 1e-6).all()


def test_round_to_f16_matches_numpy_half_including_ties():
    rng = np.random.default_rng(0)
    vals = np.concatenate([
        rng.uniform(1e-8, 0.2, 20000), rng.uniform(0, 4, 5000),
        np.array([0.0, 2.0 ** -14, 2.0 ** -24, 2.0 ** -25, 65504.0]),
    ]).astype(np.float32)
    # Exact ties between two fp16 neighbours: low 13 mantissa bits = 0x1000.
    bits = (rng.integers(0x3C00, 0x3F00, 500).astype(np.uint32) << 13) | 0x1000
    vals = np.concatenate([vals, bits.view(np.float32)])
    want = vals.astype(np.float16).astype(np.float32)
    got = round_to_f16(torch.from_numpy(vals)).numpy()
    np.testing.assert_array_equal(got, want)


def test_round_to_f16_clamps_overflow_to_max_f16():
    extreme = torch.tensor([65504.0, 65520.0, 1e6, 1e20, float("inf")], dtype=torch.float32)
    got = round_to_f16(extreme)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, torch.full_like(extreme, 65504.0))


def test_gpu_quantizer_matches_cpu_quantizer():
    # A float32 -> float16 conversion that truncates would shift about half the
    # scales. Skipped when no GPU is visible.
    try:
        dev = get_device("gpu")
    except RuntimeError as exc:
        pytest.skip(f"no GPU: {exc}")
    g = torch.Generator().manual_seed(3)
    w = torch.randn(2048, 256, generator=g) * 0.02
    codes_c, d_c = ternary_quantize(w)
    codes_d, d_d = ternary_quantize(w.to(dev))
    codes_d, d_d = codes_d.cpu(), d_d.cpu()
    # fp32 block sums on the GPU may differ from the CPU float64 sums by one
    # fp16 step in a few thousandths of the blocks.
    assert (d_c != d_d).float().mean() < 1e-3
    assert (codes_c != codes_d).float().mean() < 1e-4
    x = torch.randn(256, 512, generator=g) * 4
    xc, sc = act_quantize_int8(x)
    xd, sd = act_quantize_int8(x.to(dev))
    assert (xc != xd.cpu()).float().mean() < 1e-4
    torch.testing.assert_close(sc, sd.cpu(), rtol=1e-6, atol=0)
