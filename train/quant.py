"""Ternary weight and int8 activation quantizers for run T.

The weight quantizer mirrors `little_t2_quantize` in gemm/: per output row,
one scale per 128 input values, scale = fp16(mean |w|), code = round(w / scale)
clamped to [-1, 1]. The activation quantizer mirrors `little_act_quantize`:
one scale per token row, scale = amax / 127.

Both return the dequantized tensor in the forward pass and pass the gradient
straight through in the backward pass.
"""
import torch
import torch.nn.functional as F

BLOCK = 128
QMAX = 127.0


class _PassThrough(torch.autograd.Function):
    """Forward returns the quantized tensor. Backward is the identity."""

    @staticmethod
    def forward(ctx, x, quantized):
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def round_to_f16(s: torch.Tensor) -> torch.Tensor:
    """Round non-negative float32 values to the nearest fp16 value, ties to even.

    DirectML converts float32 to float16 by truncation, which disagrees with the
    C quantizer. This keeps 11 significant bits with ops DirectML runs exactly.
    """
    s = s.clamp_max(65504.0)
    e = torch.floor(torch.log2(s)).clamp_min(-14.0)
    ulp = torch.exp2(e - 10.0)
    return torch.round(s / ulp) * ulp


def block_count(k: int) -> int:
    return (k + BLOCK - 1) // BLOCK


def block_abs_mean(w: torch.Tensor) -> torch.Tensor:
    """Mean |w| per 128-block of each row. Shape (N, nb), float32."""
    n, k = w.shape
    nb = block_count(k)
    pad = nb * BLOCK - k
    wp = F.pad(w, (0, pad)) if pad else w
    # The C quantizer sums in float64. DirectML has no float64, so only the CPU
    # path reproduces it bit for bit.
    acc = torch.float64 if w.device.type == "cpu" else torch.float32
    sums = wp.abs().reshape(n, nb, BLOCK).sum(-1, dtype=acc)
    counts = torch.full((nb,), float(BLOCK), dtype=acc, device=w.device)
    counts[-1] = k - (nb - 1) * BLOCK
    return (sums / counts).to(torch.float32)


@torch.no_grad()
def ternary_quantize(w: torch.Tensor):
    """Return (codes, scales).

    codes has the shape of w and holds -1, 0, or 1 as float32.
    scales has shape (N, nb) and holds fp16-rounded values as float32.
    """
    n, k = w.shape
    nb = block_count(k)
    pad = nb * BLOCK - k
    d = round_to_f16(block_abs_mean(w))
    # A zero scale means every weight in the block rounds to zero.
    safe = torch.where(d == 0, torch.ones_like(d), d)
    wp = F.pad(w, (0, pad)) if pad else w
    codes = torch.round(wp.reshape(n, nb, BLOCK) / safe[:, :, None])
    codes = codes.clamp(-1, 1) * (d > 0).to(w.dtype)[:, :, None]
    return codes.reshape(n, nb * BLOCK)[:, :k], d


def ternary_dequantize(codes: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    nb = d.shape[1]
    pad = nb * BLOCK - k
    cp = F.pad(codes, (0, pad)) if pad else codes
    return (cp.reshape(n, nb, BLOCK) * d[:, :, None]).reshape(n, nb * BLOCK)[:, :k]


def ternary_weight(w: torch.Tensor) -> torch.Tensor:
    codes, d = ternary_quantize(w)
    return _PassThrough.apply(w, ternary_dequantize(codes, d))


@torch.no_grad()
def act_quantize_int8(x: torch.Tensor):
    """Return (codes, scale). codes in [-127, 127] as float, scale per row."""
    amax = x.abs().amax(-1, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    qmax = torch.full_like(amax, QMAX)
    # tensor / tensor is IEEE division. "scalar / tensor" and "tensor / scalar"
    # multiply by a reciprocal and change round-half ties against the C kernel.
    codes = torch.round(x * (qmax / safe)).clamp(-QMAX, QMAX)
    return codes, amax / qmax


def act_ste(x: torch.Tensor) -> torch.Tensor:
    codes, scale = act_quantize_int8(x)
    return _PassThrough.apply(x, codes * scale)
