import numpy as np
import pytest
import torch

from quant import act_quantize_int8, ternary_quantize

try:
    from export_t2 import load_gemm
    ig = load_gemm()
    from little_gemm import reference as ref
except (ImportError, FileNotFoundError, OSError) as exc:  # gemm/build missing
    pytest.skip(f"little_gemm unavailable: {exc}", allow_module_level=True)

from export_t2 import pack_weight, rel_err
from model import QuantLinear

SHAPES = [(320, 256), (256, 256), (2048, 256), (256, 1024), (7, 683), (3, 100)]


@pytest.mark.parametrize("n,k", SHAPES)
def test_torch_quantizer_matches_c_quantizer_bit_for_bit(n, k):
    # Training must quantize exactly as the deployed packer does.
    g = torch.Generator().manual_seed(n * 1000 + k)
    w = torch.randn(n, k, generator=g) * 0.02
    w[0, : min(k, 128)] = 0.0  # one all-zero block
    codes, d = ternary_quantize(w)
    tern, ws = ig.t2_quantize(w.numpy())
    np.testing.assert_array_equal(codes.numpy().astype(np.int8), tern)
    scale_bits = d.half().view(torch.int16).numpy().view(np.uint16)
    np.testing.assert_array_equal(scale_bits, ws)


@pytest.mark.parametrize("n,k", SHAPES)
def test_pack_unpack_round_trip_and_layout(n, k):
    g = torch.Generator().manual_seed(k)
    w = torch.randn(n, k, generator=g)
    tern, packed, _ = pack_weight(ig, w.numpy())
    np.testing.assert_array_equal(ig.t2_unpack(packed, k), tern)
    np.testing.assert_array_equal(ref.t2_unpack_ref(packed, k), tern)
    np.testing.assert_array_equal(packed, ref.t2_pack_ref(tern))


@pytest.mark.parametrize("m", [1, 7, 130])
@pytest.mark.parametrize("n,k", SHAPES)
def test_t2_gemm_on_packed_weights_matches_torch_ternary_forward(m, n, k):
    # A wrong block order in the export changes y. The tolerance matches gemm/tests.
    torch.manual_seed(n + k + m)
    lin = QuantLinear(k, n, ternary=True)
    torch.nn.init.normal_(lin.weight, std=0.02)
    x = torch.randn(m, k) * 2
    with torch.no_grad():
        want = lin(x).numpy()
    _, packed, ws = pack_weight(ig, lin.weight.detach().numpy())
    got = ig.t2_gemm(x.numpy(), packed, ws, k, 1)
    assert rel_err(got, want) < 1e-4


def test_activation_quantizer_matches_c_quantizer_bit_for_bit():
    # Round-half ties differ if the divide is replaced by a reciprocal multiply.
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4096, 256, generator=g) * 3
    x[7] = 0.0
    codes, scale = act_quantize_int8(x)
    xq, xs, _ = ig.act_quantize(x.numpy())
    np.testing.assert_array_equal(codes.numpy().astype(np.int8), xq[:, :256])
    np.testing.assert_array_equal(scale.numpy()[:, 0], xs)


def _tie_row():
    """A row where x * (127 / amax) is an exact half-integer under IEEE division,
    but a reciprocal multiply lands on the other side of the tie."""
    rng = np.random.default_rng(0)
    one, q = np.float32(1), np.float32(127)
    for _ in range(20000):
        amax = np.float32(rng.uniform(0.5, 4))
        inv_true, inv_rec = q / amax, q * (one / amax)
        if inv_true == inv_rec:
            continue
        for k in range(40, 126):
            x = np.float32(k + 0.5) / inv_true
            if (np.float32(x * inv_true) == np.float32(k + 0.5)
                    and np.rint(np.float32(x * inv_rec)) != np.rint(np.float32(x * inv_true))):
                return amax, x, np.rint(np.float32(x * inv_true))
    raise AssertionError("no tie case found")


def test_activation_quantizer_rounds_division_ties_like_the_c_kernel():
    amax, x, want = _tie_row()
    row = np.zeros((1, 128), dtype=np.float32)
    row[0, 0], row[0, 1] = amax, x
    xq, _, _ = ig.act_quantize(row)
    assert xq[0, 1] == want  # the C kernel divides
    codes, _ = act_quantize_int8(torch.from_numpy(row))
    assert codes[0, 1].item() == want
