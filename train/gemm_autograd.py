"""Linear layers on the little_gemm f32 kernel, forward and backward.

Every kernel computes ``Y[M,N] = X[M,K] @ W[N,K].T``, the layout of every
``QuantLinear`` weight in ``model.py``. A linear backward is two more calls of
the same form:

    dX = dY @ W      ->  f32_gemm(dY,   pack_t(W), K)
    dW = dY.T @ X    ->  f32_gemm(dY.T, pack_t(X), K)

``pack_t`` packs the transpose straight from the source, so no transposed copy
exists. ``dY.T`` is the one explicit transpose. The packed weights are cached
until the optimizer changes the weight, so a step with two micro-batches packs
each weight once per layout. The tied head runs through the same function.

The optimizer, the norms, the attention, and the loss stay in torch.

``GemmMoE`` runs the routed experts of an MoE block on the grouped kernel. The
router and the top-k stay in torch, and the router gradient is ``d gate_w``.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
import weakref
from pathlib import Path

import numpy as np
import torch

_LG = None
_THREADS = 1
_TIMERS = {"pack_s": 0.0, "gemm_s": 0.0}
_PACKS = {}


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


def default_threads(matmul: str) -> int:
    """Training threads when ``--threads`` is absent.

    The GPU and torch paths need few. The gemm path runs the whole step on the
    CPU. One thread per physical core measured as fast as any larger count.
    """
    if matmul != "gemm":
        return 2
    return max(1, (os.cpu_count() or 2) // 2)


def keep_memory() -> bool:
    """Stop glibc from returning big buffers to the kernel after every free.

    A step allocates tens of megabytes per layer. With the default mmap
    threshold each one costs page faults and a zeroing pass. Without it a
    step ran 7 percent faster. Returns False where ``mallopt`` is absent,
    as on Windows.
    """
    if sys.platform == "win32":
        return False
    return _keep_memory_glibc()


def _keep_memory_glibc() -> bool:
    m_trim_threshold, m_mmap_max = -1, -4
    try:
        libc = ctypes.CDLL(None)
        return bool(libc.mallopt(m_mmap_max, 0)) and bool(
            libc.mallopt(m_trim_threshold, 1 << 30))
    except (OSError, AttributeError):
        return False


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


def _weight_pack(weight, transposed):
    """Packed ``weight`` or ``weight.T``, reused until the weight changes.

    The optimizer updates a parameter in place, which bumps ``_version``. A
    write through ``.data`` does not, so no caller may rely on that path.
    """
    key = id(weight)
    ent = _PACKS.get(key)
    if ent is None or ent[0]() is not weight:
        ref = weakref.ref(weight, lambda _, key=key: _PACKS.pop(key, None))
        ent = _PACKS[key] = [ref, -1, None, None]
    if ent[1] != weight._version:
        ent[1:] = [weight._version, None, None]
    slot = 3 if transposed else 2
    if ent[slot] is None:
        lg = _kernel()
        w = weight.detach().numpy()
        pack = lg.f32_pack_t if transposed else lg.f32_pack
        t0 = time.perf_counter()
        if w.ndim == 3:
            ent[slot] = lg.aligned_copy(np.stack([pack(w[i], _THREADS) for i in range(w.shape[0])]))
        else:
            ent[slot] = pack(w, _THREADS)
        _TIMERS["pack_s"] += time.perf_counter() - t0
    return ent[slot]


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
        x_contig = x.detach().contiguous()
        x2 = x_contig.reshape(-1, k).numpy()
        packed = _weight_pack(weight, False)
        t0 = time.perf_counter()
        y = lg.f32_gemm(x2, packed, n, _THREADS)
        _TIMERS["gemm_s"] += time.perf_counter() - t0
        ctx.save_for_backward(x_contig, weight)
        ctx.x_shape = tuple(x.shape)
        return torch.from_numpy(y.reshape(ctx.x_shape[:-1] + (n,)))

    @staticmethod
    def backward(ctx, dy):
        need_x, need_w = ctx.needs_input_grad
        if not need_x and not need_w:
            return None, None
        x, weight = ctx.saved_tensors
        lg = _kernel()
        n, k = weight.shape
        dy2 = dy.detach().contiguous().reshape(-1, n).numpy()
        dx = dw = None
        if need_x:
            packed_wt = _weight_pack(weight, True)
            t0 = time.perf_counter()
            dx_np = lg.f32_gemm(dy2, packed_wt, k, _THREADS)
            _TIMERS["gemm_s"] += time.perf_counter() - t0
            dx = torch.from_numpy(dx_np).reshape(ctx.x_shape)
        if need_w:
            x2 = x.detach().reshape(-1, k).numpy()
            t0 = time.perf_counter()
            packed_xt = lg.f32_pack_t(x2, _THREADS)
            dyt = lg.f32_transpose(dy2, _THREADS)
            _TIMERS["pack_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            dw_np = lg.f32_gemm(dyt, packed_xt, k, _THREADS)
            _TIMERS["gemm_s"] += time.perf_counter() - t0
            dw = torch.from_numpy(dw_np)
        return dx, dw


def _check_moe(x, gate_w, idx, wg, wu, wd) -> None:
    for t in (x, gate_w, wg, wu, wd):
        if t.dtype != torch.float32:
            raise ValueError(f"GemmMoE needs float32, got {t.dtype}")
        if t.device.type != "cpu":
            raise ValueError(f"GemmMoE runs on the CPU, got {t.device}")
    e, f, h = wg.shape
    if wu.shape != (e, f, h) or wd.shape != (e, h, f):
        raise ValueError(f"expert shapes {tuple(wg.shape)} {tuple(wu.shape)} {tuple(wd.shape)} disagree")
    if x.ndim != 2 or x.shape[1] != h:
        raise ValueError(f"x {tuple(x.shape)} does not match hidden {h}")
    if gate_w.shape != idx.shape or gate_w.shape[0] != x.shape[0]:
        raise ValueError(f"gate_w {tuple(gate_w.shape)} and idx {tuple(idx.shape)} must be [tokens, topk]")


class GemmMoE(torch.autograd.Function):
    """Routed SwiGLU experts through the grouped f32 kernel. CPU float32 only.

    ``idx`` comes from torch ``topk`` and the router stays in torch, so the
    router gradient is the returned ``d gate_w``. ``y[t] = sum_j gate_w[t, j] *
    expert_{idx[t, j]}(x[t])``. The forward keeps the hidden state the backward
    needs. Both pack layouts of each expert tensor are cached until the
    optimizer changes it.
    """

    @staticmethod
    def forward(ctx, x, gate_w, idx, wg, wu, wd):
        _check_moe(x, gate_w, idx, wg, wu, wd)
        lg = _kernel()
        f = wg.shape[1]
        packed = {"fmt": lg.FMT_F32, "g": _weight_pack(wg, False),
                  "u": _weight_pack(wu, False), "d": _weight_pack(wd, False)}
        x_contig = x.detach().contiguous()
        gw_contig = gate_w.detach().contiguous()
        x2 = x_contig.numpy()
        gw = gw_contig.numpy()
        t0 = time.perf_counter()
        y, saved = lg.moe_grouped_save(packed, x2, idx.numpy(), gw, f, _THREADS)
        _TIMERS["gemm_s"] += time.perf_counter() - t0
        ctx.save_for_backward(x_contig, gw_contig, idx, wg, wu, wd)
        ctx.saved = saved
        return torch.from_numpy(y)

    @staticmethod
    def backward(ctx, dy):
        x, gate_w, idx, wg, wu, wd = ctx.saved_tensors
        lg = _kernel()
        packed_t = {"fmt": lg.FMT_F32, "gt": _weight_pack(wg, True),
                    "ut": _weight_pack(wu, True), "dt": _weight_pack(wd, True)}
        t0 = time.perf_counter()
        dx, dwg, dwu, dwd, dgw = lg.moe_grouped_bwd(
            packed_t, x.detach().numpy(), idx.numpy(),
            gate_w.detach().numpy(), ctx.saved,
            dy.detach().contiguous().numpy(), wg.shape[1], _THREADS)
        _TIMERS["gemm_s"] += time.perf_counter() - t0
        ctx.saved = None
        return (torch.from_numpy(dx), torch.from_numpy(dgw), None,
                torch.from_numpy(dwg), torch.from_numpy(dwu), torch.from_numpy(dwd))
