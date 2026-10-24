"""Backends for the chat server: torch today, little_gemm kernels for the CPU.

The interface is the same for both: ``load(run, kind, threads)`` returns an object
with ``prefill(ids)``, ``step(tid)`` and ``reset()``. Each call returns the logits
of the newest position as a float32 numpy array of length ``vocab_size``.

The torch backend wraps the existing code path and changes nothing about it. The
gemm backend runs the same math in numpy and sends the four matrix multiplies of
each block to ``little_gemm``. The embedding, both norms, the attention softmax
and the RoPE tables stay in numpy.

Matrix convention: every kernel computes ``Y[M,N] = X[M,K] @ W[N,K].T``, which is
the layout of every ``QuantLinear`` weight in ``model.py``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

import chat

RUNS_DIR = Path(__file__).parent / "runs"
KINDS = ("torch", "f32", "q8", "t2")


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


def _rmsnorm(x, w, eps):
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def _silu(x):
    return x / (1.0 + np.exp(-x))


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


class GemmBackend:
    """Numpy forward with every matrix multiply sent to ``little_gemm``."""

    def __init__(self, model, kind="f32", threads=1):
        lg = _load_little_gemm()

        self.lg = lg
        self.kind = kind
        self.threads = max(1, int(threads))
        # One thread per call is the default: the OpenMP fork-join costs 41 to 95
        # us a call on this build (gemm/RESULTS.md section 9), which is the whole
        # budget of a 256-wide GEMM at this model size.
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
        self.head = self.embed.T.copy()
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

    def _gemm(self, x, packed):
        t0 = time.perf_counter()
        y = self._gemm_call(x, packed)
        self.t_gemm += time.perf_counter() - t0
        return y

    def _gemm_call(self, x, packed):
        kind, data, n, k = packed
        if kind == "f32":
            return self.lg.f32_gemm(x, data, n, self.threads)
        if kind == "q8":
            return self.lg.q8_gemm(x, data[0], data[1], k, self.threads, deq=True)
        # The ternary kernel quantizes the activation itself, the same way
        # train/quant.py act_ste does. Quantizing first and letting it quantize
        # again costs 4 of 32 argmax matches, so pass the float activation.
        return self.lg.t2_gemm(x, data[0], data[1], k, self.threads, deq=True)

    # -- state -----------------------------------------------------------
    def reset(self):
        c = self.cfg
        self.n = 0
        self.k = [np.zeros((c.ctx, self.n_kv, self.head_dim), dtype=np.float32)
                  for _ in range(c.n_layers)]
        self.v = [np.zeros((c.ctx, self.n_kv, self.head_dim), dtype=np.float32)
                  for _ in range(c.n_layers)]

    # -- forward ---------------------------------------------------------
    def _forward(self, ids):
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
            y = np.einsum("hts,shd->thd", probs, vv).reshape(t, self.q_dim)
            x = x + self._gemm(y, ly["out"])
            h2 = _rmsnorm(x, ly["n2"], self.eps)
            gu = self._gemm(h2, ly["gate_up"])
            gate, up = gu[:, : self.cfg.ffn], gu[:, self.cfg.ffn:]
            x = x + self._gemm(_silu(gate) * up, ly["down"])
        self.n = pos + t
        out = _rmsnorm(x, self.norm, self.eps) @ self.head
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
        return self._forward(ids)[-1].astype(np.float32)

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


def load(run, kind="torch", threads=1, model=None):
    """A backend for one run. ``kind`` is one of ``KINDS``."""
    if kind not in KINDS:
        raise ValueError(f"unknown backend {kind!r}; expected one of {KINDS}")
    if model is None:
        if run.upper().startswith(("SFT", "DISTILL")):
            model, _, _ = chat.load_chat_model(RUNS_DIR / run / "model.pt", "cpu")
        else:
            from eval import load_run
            model, _ = load_run(RUNS_DIR / run / "model.pt", "cpu")
    if kind == "torch":
        return TorchBackend(model, threads)
    return GemmBackend(model, kind, threads)
