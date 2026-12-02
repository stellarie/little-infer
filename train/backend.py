"""Backends for the chat server: torch, little_gemm on the CPU, little_vk on the GPU.

The interface is the same for all: ``load(run, kind, threads)`` returns an object
with ``prefill(ids)``, ``step(tid)`` and ``reset()``. Each call returns the logits
of the newest position as a float32 numpy array of length ``vocab_size``.

The torch backend wraps the existing code path and changes nothing about it. The
gemm backend runs the same math in numpy and sends the four matrix multiplies of
each block to ``little_gemm``. The vk backend does the same with ``little_vk`` and
also sends the LM head there. The embedding, both norms, the attention softmax
and the RoPE tables stay in numpy for both.

Matrix convention: every kernel computes ``Y[M,N] = X[M,K] @ W[N,K].T``, which is
the layout of every ``QuantLinear`` weight in ``model.py``.
"""
from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path


def _preload_system_drm():
    """Load the system libdrm_amdgpu before torch loads its bundled copy.

    The ROCm wheel of torch ships an older libdrm_amdgpu. Once it is loaded,
    Mesa RADV fails to resolve ``amdgpu_va_manager_init2`` and
    ``vkCreateInstance`` finds no driver. A host with no such library skips this.
    """
    try:
        ctypes.CDLL("libdrm_amdgpu.so.1", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass


_preload_system_drm()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import chat  # noqa: E402
import common  # noqa: E402

KINDS = ("torch", "f32", "q8", "t2", "vk", "vk-q8", "vk-t2")
VK_FORMATS = {"vk": "f32", "vk-q8": "q8", "vk-t2": "t2"}
# Deq beats int8 from this row count (q8 128, t2 512).
# Measured by gemm_serve_bench.py --speed.
DEQ_MIN_M = 128


def _load_little_gemm():
    """The kernel module, from the environment or the repository's gemm package.

    ``uv run --project train`` does not install ``little_gemm``, so a plain
    script run needs the repository path. An installed copy still wins.
    """
    try:
        import little_gemm as lg
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemm" / "python"))
        import little_gemm as lg
    return lg


def _load_little_vk():
    """The little_vk package, from the environment or the repository.

    The import is lazy: a host with no Vulkan device must still import this
    module and run the torch and gemm backends.
    """
    try:
        import little_vk
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vulkan" / "python"))
        import little_vk
    import little_vk.kernels
    import little_vk.pack
    return little_vk


def _rmsnorm(x, w, eps):
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def _silu(x):
    pos = x >= 0
    z = np.exp(np.where(pos, -x, x))
    sig = np.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))
    return x * sig


def _rope_tables(head_dim, max_len, theta):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.arange(max_len, dtype=np.float64)[:, None] * inv[None, :]
    ang = np.concatenate([ang, ang], axis=-1).astype(np.float32)
    return np.cos(ang), np.sin(ang)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _apply_rope(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


class TorchBackend:
    """The current server path, unchanged: torch decoding with a KV cache."""

    kind = "torch"

    def __init__(self, model, threads=4):
        torch.set_num_threads(max(1, int(threads)))
        self.model = model.eval()
        self.cfg = model.cfg
        self.cache = chat.KVCache(model.cfg, device="cpu")

    def reset(self):
        self.cache.reset()

    @torch.no_grad()
    def prefill(self, ids):
        self.cache.reset()
        t = torch.tensor([list(ids)], dtype=torch.long)
        out = chat.forward_cached(self.model, t, self.cache)
        return out[0, -1].float().numpy()

    @torch.no_grad()
    def step(self, tid):
        t = torch.tensor([[int(tid)]], dtype=torch.long)
        out = chat.forward_cached(self.model, t, self.cache)
        return out[0, -1].float().numpy()


class _KernelBackend:
    """Numpy forward shared by the kernel backends. A subclass supplies the matmul.

    A subclass sets up its kernels and then calls ``__init__``. It defines
    ``_pack`` and ``_load_head`` for the weights, ``_gemm_call`` for a block
    matmul and ``_project`` for the LM head matmul.
    """

    def __init__(self, model):
        self.t_gemm = 0.0
        self.t_forward = 0.0
        sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
        self.cfg = model.cfg
        c = self.cfg
        self.eps = c.eps
        self.hidden, self.n_heads, self.n_kv = c.hidden, c.n_heads, c.n_kv_heads
        self.head_dim = c.hidden // c.n_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.vocab = sd["embed.weight"].shape[0]
        self.embed = sd["embed.weight"].astype(np.float32)
        self._load_head()
        self.cos, self.sin = _rope_tables(self.head_dim, c.ctx, c.rope_theta)
        self.layers = []
        for i in range(c.n_layers):
            p = f"blocks.{i}."
            self.layers.append({
                "n1": sd[p + "n1.weight"].astype(np.float32),
                "qkv": self._pack(sd[p + "attn.qkv.weight"]),
                "out": self._pack(sd[p + "attn.out.weight"]),
                "n2": sd[p + "n2.weight"].astype(np.float32),
                "gate_up": self._pack(sd[p + "mlp.gate_up.weight"]),
                "down": self._pack(sd[p + "mlp.down.weight"]),
            })
        self.norm = sd["norm.weight"].astype(np.float32)
        self.reset()

    # -- matmul ----------------------------------------------------------
    def _gemm(self, x, packed):
        t0 = time.perf_counter()
        y = self._gemm_call(x, packed)
        self.t_gemm += time.perf_counter() - t0
        return y

    # -- state -----------------------------------------------------------
    def reset(self):
        c = self.cfg
        self.n = 0
        self.k = [np.zeros((c.ctx, self.n_kv, self.head_dim), dtype=np.float32)
                  for _ in range(c.n_layers)]
        self.v = [np.zeros((c.ctx, self.n_kv, self.head_dim), dtype=np.float32)
                  for _ in range(c.n_layers)]

    # -- forward ---------------------------------------------------------
    def _forward(self, ids, last_only=False):
        t_start = time.perf_counter()
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        t = ids.shape[0]
        pos = self.n
        if pos + t > self.cfg.ctx:
            raise ValueError(f"{pos + t} tokens exceed ctx {self.cfg.ctx}")
        cos, sin = self.cos[pos:pos + t], self.sin[pos:pos + t]
        x = self.embed[ids]
        for i, ly in enumerate(self.layers):
            h = _rmsnorm(x, ly["n1"], self.eps)
            qkv = self._gemm(h, ly["qkv"])
            q = qkv[:, : self.q_dim].reshape(t, self.n_heads, self.head_dim)
            k = qkv[:, self.q_dim: self.q_dim + self.kv_dim].reshape(t, self.n_kv, self.head_dim)
            v = qkv[:, self.q_dim + self.kv_dim:].reshape(t, self.n_kv, self.head_dim)
            q = _apply_rope(q, cos[:, None, :], sin[:, None, :])
            k = _apply_rope(k, cos[:, None, :], sin[:, None, :])
            self.k[i][pos:pos + t] = k
            self.v[i][pos:pos + t] = v
            kk = np.repeat(self.k[i][:pos + t], self.n_heads // self.n_kv, axis=1) if self.n_kv != self.n_heads else self.k[i][:pos + t]
            vv = np.repeat(self.v[i][:pos + t], self.n_heads // self.n_kv, axis=1) if self.n_kv != self.n_heads else self.v[i][:pos + t]
            scale = 1.0 / np.sqrt(self.head_dim)
            scores = np.einsum("thd,shd->hts", q, kk) * scale
            if t > 1 and pos:
                keep = np.tril(np.ones((t, pos + t), dtype=bool), k=pos)
                scores = np.where(keep[None, :, :], scores, -1e30)
            elif t > 1:
                keep = np.tril(np.ones((t, t), dtype=bool))
                scores = np.where(keep[None, :, :], scores, -1e30)
            scores = scores - scores.max(-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(-1, keepdims=True)
            y = np.einsum("hts,shd->thd", probs, vv).reshape(t, self.q_dim).astype(np.float32, copy=False)
            x = x + self._gemm(y, ly["out"])
            h2 = _rmsnorm(x, ly["n2"], self.eps)
            gu = self._gemm(h2, ly["gate_up"])
            gate, up = gu[:, : self.cfg.ffn], gu[:, self.cfg.ffn:]
            x = x + self._gemm(_silu(gate) * up, ly["down"])
        self.n = pos + t
        if last_only:
            x = x[-1:]
        out = self._project(_rmsnorm(x, self.norm, self.eps))
        self.t_forward += time.perf_counter() - t_start
        return out

    def reset_timers(self):
        self.t_gemm = 0.0
        self.t_forward = 0.0

    def cost_split(self):
        """Seconds in GEMM calls and in the numpy parts, plus the GEMM share."""
        np_time = max(self.t_forward - self.t_gemm, 0.0)
        share = self.t_gemm / self.t_forward if self.t_forward else 0.0
        return {"gemm_s": self.t_gemm, "numpy_s": np_time, "gemm_share": share}

    def prefill(self, ids):
        self.reset()
        return self._forward(ids, last_only=True)[-1].astype(np.float32)

    def step(self, tid):
        return self._forward([int(tid)])[-1].astype(np.float32)

    def logits(self, ids):
        """Logits for every position of one full-sequence forward, shape (len, vocab).

        The sequence starts at position 0, so the cache is cleared first. It is
        cleared again afterwards, because ``n`` would otherwise stay at len(ids).
        """
        self.reset()
        try:
            return self._forward(ids)
        finally:
            self.reset()


class GemmBackend(_KernelBackend):
    """Numpy forward with every block matrix multiply sent to ``little_gemm``."""

    def __init__(self, model, kind="f32", threads=1, deq_min_m=DEQ_MIN_M):
        self.lg = _load_little_gemm()
        self.kind = kind
        self.threads = max(1, int(threads))
        self.deq_min_m = deq_min_m
        # One thread per call is the default: the OpenMP fork-join costs 41 to 95
        # us a call on this build (gemm/RESULTS.md section 9), which is the whole
        # budget of a 256-wide GEMM at this model size.
        super().__init__(model)

    # -- packing ---------------------------------------------------------
    def _pack(self, w):
        w = np.ascontiguousarray(w.astype(np.float32))
        if self.kind == "f32":
            return ("f32", self.lg.f32_pack(w), w.shape[0], w.shape[1])
        if self.kind == "q8":
            wq, ws = self.lg.q8_quantize(w)
            return ("q8", (wq, ws), w.shape[0], w.shape[1])
        if self.kind == "t2":
            tern, ws = self.lg.t2_quantize(w)
            return ("t2", (self.lg.t2_pack(tern), ws), w.shape[0], w.shape[1])
        raise ValueError(f"unknown kind {self.kind!r}; expected one of {KINDS}")

    def _gemm_call(self, x, packed):
        kind, data, n, k = packed
        if kind == "f32":
            return self.lg.f32_gemm(x, data, n, self.threads)
        deq = x.shape[0] >= self.deq_min_m
        # The int8 kernels quantize x themselves.
        # Pass the float activation.
        # "blk" scales per 128 values, not per row.
        if kind == "q8":
            return self.lg.q8_gemm(x, data[0], data[1], k, self.threads,
                                   deq=deq, act="blk")
        # Quantizing twice costs 4 of 32 argmax matches.
        return self.lg.t2_gemm(x, data[0], data[1], k, self.threads, deq=deq)

    def _load_head(self):
        self.head = self.embed.T.copy()

    def _project(self, x):
        return x @ self.head


def _m_bucket(m):
    """Row count of the recorded Dense that serves ``m`` rows.

    Decode and short prompts get a GEMV tile size. Longer ones round up to a
    multiple of 64, the row tile of the GEMM variant.
    """
    for b in (1, 2, 4, 8, 16):
        if m <= b:
            return b
    return -(-m // 64) * 64


class _VkLinear:
    """One weight on the GPU, with one recorded Dense per row bucket.

    A Dense has a fixed row count, so a prefill of any length runs on the next
    bucket and the extra rows are zeros. The weight upload happens once.
    """

    def __init__(self, owner, w):
        self.owner = owner
        self.weights = owner.vk.kernels.Weights(owner.ctx, owner.fmt, w)
        self.n, self.k = self.weights.n, self.weights.k
        self.runs = {}

    def _build(self, mb):
        o, W = self.owner, self.weights
        kernels, ctx = o.vk.kernels, o.ctx
        ldy = o.vk.pack.pad_to(W.n, 4)
        # Calls run one at a time and the host reads each result before the next
        # call. Linears of one shape can therefore share their activation buffers.
        x = o.shared(("x", mb, W.kp), lambda: ctx.zeros(mb * W.kp * 4))
        y = o.shared(("y", mb, ldy), lambda: ctx.zeros(mb * ldy * 4))
        xq = None
        if o.fmt in kernels.QUANT_FORMATS:
            nbx = kernels.ceil_div(W.kp, 128)
            xq = o.shared(("xq", mb, W.kp), lambda: (
                ctx.zeros(mb * W.kp), ctx.zeros(mb * 4), ctx.zeros(mb * nbx * 4)))
        dense = kernels.Dense(ctx, o.fmt, None, mb, weights=W, x_buf=x, y_buf=y, xq_bufs=xq)
        cmd = ctx.cmd().begin()
        dense.record(cmd)
        cmd.end()
        self.runs[mb] = (dense, cmd)
        return self.runs[mb]

    def __call__(self, x):
        m = x.shape[0]
        mb = _m_bucket(m)
        dense, cmd = self.runs.get(mb) or self._build(mb)
        xp = np.zeros((mb, self.k), dtype=np.float32)
        xp[:m] = x
        dense.set_x(xp)
        cmd.submit()
        y = dense.y.read(np.float32, m * dense.ldy).reshape(m, dense.ldy)
        return np.ascontiguousarray(y[:, : self.n])


class VkBackend(_KernelBackend):
    """Numpy forward with the block matmuls and the LM head on ``little_vk``.

    ``kind`` picks the weight format: ``vk`` is f32, ``vk-q8`` and ``vk-t2`` are
    quantized. One Vulkan context belongs to the backend; ``close`` frees it.
    """

    def __init__(self, model, kind="vk"):
        if kind not in VK_FORMATS:
            raise ValueError(f"unknown kind {kind!r}; expected one of {tuple(VK_FORMATS)}")
        self.vk = _load_little_vk()
        self.kind = kind
        self.fmt = VK_FORMATS[kind]
        self.ctx = self.vk.Ctx()
        self._shared = {}
        try:
            super().__init__(model)
        except BaseException:
            self.ctx.close()
            raise

    def shared(self, key, make):
        if key not in self._shared:
            self._shared[key] = make()
        return self._shared[key]

    def close(self):
        self.ctx.close()

    def _pack(self, w):
        return _VkLinear(self, np.ascontiguousarray(w, dtype=np.float32))

    def _gemm_call(self, x, packed):
        return packed(x)

    def _load_head(self):
        # embed is [vocab, hidden], which is already the W[N, K] layout.
        self.head = self._pack(self.embed)

    def _project(self, x):
        return self._gemm(x, self.head)


def run_path(run, ckpt="model.pt"):
    """Checkpoint of one run under the active corpus, as ``common.RUNS`` sets it."""
    return common.RUNS / run / ckpt


def kind_for(backend, quant):
    """The ``load`` kind of a serve backend name and weight format."""
    if backend == "vk":
        return "vk" if quant == "f32" else f"vk-{quant}"
    return quant


def load(run, kind="torch", threads=1, model=None):
    """A backend for one run. ``kind`` is one of ``KINDS``.

    ``threads`` sets the torch and gemm thread count. The vk backend ignores it.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown backend {kind!r}; expected one of {KINDS}")
    if model is None:
        if common.is_chat_run(run):
            model, _, _ = chat.load_chat_model(run_path(run), "cpu")
        else:
            from eval import load_run
            model, _ = load_run(run_path(run), "cpu")
    if kind == "torch":
        return TorchBackend(model, threads)
    if kind in VK_FORMATS:
        return VkBackend(model, kind)
    return GemmBackend(model, kind, threads)
