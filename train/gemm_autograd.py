"""Linear layers on the little_gemm f32 kernel, forward and backward.

Every kernel computes ``Y[M,N] = X[M,K] @ W[N,K].T``, the layout of every
``QuantLinear`` weight in ``model.py``. A linear backward is two more calls of
the same form:

    dX = dY @ W      ->  f32_gemm(dY,   pack(W.T), K)
    dW = dY.T @ X    ->  f32_gemm(dY.T, pack(X.T), K)

The optimizer, the norms, the attention, and the loss stay in torch.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

_LG = None
_THREADS = 1
_TIMERS = {"pack_s": 0.0, "gemm_s": 0.0}


def _kernel():
    """The kernel module, from the environment or the repository's gemm package.

    ``uv run --project train`` does not install ``little_gemm``, so a plain
    script run needs the repository path. An installed copy still wins.
    """
    global _LG
    if _LG is None:
        try:
            import little_gemm as lg
        except ModuleNotFoundError:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemm" / "python"))
            import little_gemm as lg
        _LG = lg
    return _LG


def set_threads(n: int) -> None:
    """Threads per kernel call. One is the default, as in ``train/backend.py``."""
    global _THREADS
    _THREADS = max(1, int(n))


def reset_timers() -> None:
    for key in _TIMERS:
        _TIMERS[key] = 0.0


def timers() -> dict:
    """Seconds spent in packing and in kernel calls since the last reset."""
    return dict(_TIMERS)


def _check(x, weight) -> None:
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError(f"GemmLinear needs float32, got {x.dtype} and {weight.dtype}")
    if x.device.type != "cpu" or weight.device.type != "cpu":
        raise ValueError(f"GemmLinear runs on the CPU, got {x.device} and {weight.device}")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f"x has {x.shape[-1]} features, weight has {weight.shape[1]}")


class GemmLinear(torch.autograd.Function):
    """``y = x @ weight.T`` through the f32 kernel. CPU float32 only."""

    @staticmethod
    def forward(ctx, x, weight):
        _check(x, weight)
        lg = _kernel()
        n, k = weight.shape
        w = weight.detach().numpy()
        x2 = x.detach().contiguous().reshape(-1, k).numpy()
        t0 = time.perf_counter()
        packed = lg.f32_pack(w)
        _TIMERS["pack_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        y = lg.f32_gemm(x2, packed, n, _THREADS)
        _TIMERS["gemm_s"] += time.perf_counter() - t0
        ctx.save_for_backward(x, weight)
        ctx.x_shape = tuple(x.shape)
        return torch.from_numpy(y).reshape(ctx.x_shape[:-1] + (n,))

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        lg = _kernel()
        n, k = weight.shape
        w = weight.detach().numpy()
        x2 = x.detach().contiguous().reshape(-1, k).numpy()
        dy2 = dy.detach().contiguous().reshape(-1, n).numpy()
        t0 = time.perf_counter()
        packed_wt = lg.f32_pack(w.T)
        packed_xt = lg.f32_pack(x2.T)
        _TIMERS["pack_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        dx = lg.f32_gemm(dy2, packed_wt, k, _THREADS)
        dw = lg.f32_gemm(dy2.T, packed_xt, k, _THREADS)
        _TIMERS["gemm_s"] += time.perf_counter() - t0
        return torch.from_numpy(dx).reshape(ctx.x_shape), torch.from_numpy(dw)
