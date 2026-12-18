"""Linear layers on the little_vk fp32 kernels, forward and backward.

Every kernel computes ``Y[M,N] = X[M,K] @ W[N,K].T``, the layout of every
``QuantLinear`` weight in ``model.py``. A linear backward is two more kernels:

    dX = dY @ W      ->  bwdx
    dW = dY.T @ X    ->  bwdw

Tensors stay on the host. Each call uploads its operands and reads the results
back. Each weight lives on the device once and is uploaded again only when the
optimizer has changed it. The tied head runs through the same function.

The optimizer, the norms, the attention, and the loss stay in torch.
"""
from __future__ import annotations

import ctypes
import sys
import time
import weakref
from pathlib import Path


def _preload_system_drm():
    """Load the system libdrm_amdgpu before torch loads its bundled copy.

    Same rule as ``backend.py``: Mesa RADV fails to start once the older copy
    in the ROCm wheel is loaded. This must run before any ``import torch``.
    """
    try:
        ctypes.CDLL("libdrm_amdgpu.so.1", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass


_preload_system_drm()

import torch  # noqa: E402

_STATE = None
_TIMERS = {"weight_upload_s": 0.0, "call_s": 0.0}
_WEIGHTS = {}


def _load_little_vk():
    """The little_vk package, from the environment or the repository.

    The import is lazy so a host with no Vulkan device can still import
    ``model`` and run the torch and gemm paths.
    """
    try:
        import little_vk
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vulkan" / "python"))
        import little_vk
    import little_vk.backward
    return little_vk


class _State:
    def __init__(self, tiles=None, split_submits=False):
        lv = _load_little_vk()
        self.ctx = lv.Ctx()
        self.gemm = lv.backward.TrainGemm(self.ctx, tiles=tiles, split_submits=split_submits)


def configure(tiles=None, split_submits=False) -> None:
    """Rebuild the device state. Drops every cached weight upload."""
    global _STATE
    close()
    _STATE = _State(tiles, split_submits)


def close() -> None:
    global _STATE
    for ent in list(_WEIGHTS.values()):
        ent[2].buf.close()
    _WEIGHTS.clear()
    if _STATE is not None:
        _STATE.ctx.close()
        _STATE = None


def _state() -> _State:
    global _STATE
    if _STATE is None:
        _STATE = _State()
    return _STATE


def device_error() -> str | None:
    """None when a Vulkan device is usable, else the reason it is not."""
    try:
        _state()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def reset_timers() -> None:
    for key in _TIMERS:
        _TIMERS[key] = 0.0
    if _STATE is not None:
        _STATE.gemm.reset_timers()


def timers() -> dict:
    """Seconds per phase since the last reset.

    ``call_s`` covers the whole forward and backward bodies, host work included.
    """
    out = dict(_TIMERS)
    if _STATE is not None:
        out.update(_STATE.gemm.timers)
    out["upload_s"] = out.get("upload_s", 0.0) + out["weight_upload_s"]
    return out


def _drop(key) -> None:
    ent = _WEIGHTS.pop(key, None)
    if ent is not None and _STATE is not None:
        ent[2].buf.close()


def _device_weight(weight):
    """Device copy of ``weight``, uploaded again when the weight changed.

    The optimizer updates a parameter in place, which bumps ``_version``. A
    write through ``.data`` does not, so no caller may rely on that path.
    """
    st = _state()
    key = id(weight)
    ent = _WEIGHTS.get(key)
    if ent is None or ent[0]() is not weight:
        ref = weakref.ref(weight, lambda _, key=key: _drop(key))
        n, k = weight.shape
        ent = _WEIGHTS[key] = [ref, -1, st.gemm.weight(n, k)]
    if ent[1] != weight._version:
        t0 = time.perf_counter()
        ent[2].set(weight.detach().numpy())
        _TIMERS["weight_upload_s"] += time.perf_counter() - t0
        ent[1] = weight._version
    return ent[2]


def _check(x, weight) -> None:
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError(f"VkLinear needs float32, got {x.dtype} and {weight.dtype}")
    if x.device.type != "cpu" or weight.device.type != "cpu":
        raise ValueError(f"VkLinear takes host tensors, got {x.device} and {weight.device}")
    if x.shape[-1] != weight.shape[1]:
        raise ValueError(f"x has {x.shape[-1]} features, weight has {weight.shape[1]}")


class VkLinear(torch.autograd.Function):
    """``y = x @ weight.T`` through the little_vk kernels. Host float32 only."""

    @staticmethod
    def forward(ctx, x, weight):
        _check(x, weight)
        t0 = time.perf_counter()
        n, k = weight.shape
        x_contig = x.detach().contiguous()
        x2 = x_contig.reshape(-1, k).numpy()
        y = _state().gemm.forward(_device_weight(weight), x2)
        ctx.save_for_backward(x_contig, weight)
        ctx.x_shape = tuple(x.shape)
        out = torch.from_numpy(y).reshape(ctx.x_shape[:-1] + (n,))
        _TIMERS["call_s"] += time.perf_counter() - t0
        return out

    @staticmethod
    def backward(ctx, dy):
        need_x, need_w = ctx.needs_input_grad
        if not need_x and not need_w:
            return None, None
        x, weight = ctx.saved_tensors
        t0 = time.perf_counter()
        n, k = weight.shape
        x2 = x.detach().reshape(-1, k).numpy()
        dy2 = dy.detach().contiguous().reshape(-1, n).numpy()
        dx_np, dw_np = _state().gemm.backward(_device_weight(weight), x2, dy2)
        dx = torch.from_numpy(dx_np).reshape(ctx.x_shape) if need_x else None
        dw = torch.from_numpy(dw_np) if need_w else None
        _TIMERS["call_s"] += time.perf_counter() - t0
        return dx, dw
