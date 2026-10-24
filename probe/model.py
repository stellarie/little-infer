"""Tiny decoder for the stage 0 backend probe.

The model uses plain torch ops only: RMSNorm, RoPE, SwiGLU, manual attention.
It avoids complex numbers, fused kernels, and in-place cache writes so that
every backend, including DirectML and ONNX export, sees the same op set.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 8192
    hidden: int = 256
    n_layers: int = 2
    n_heads: int = 4
    ffn: int = 704
    ctx: int = 256
    rope_max: int = 1024
    rope_theta: float = 10000.0
    eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def rope_tables(head_dim, max_len, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.arange(max_len).float()[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.hidden // cfg.n_heads
        self.qkv = nn.Linear(cfg.hidden, 3 * cfg.hidden, bias=False)
        self.out = nn.Linear(cfg.hidden, cfg.hidden, bias=False)

    def forward(self, x, cos, sin, past_k=None, past_v=None):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if past_k is not None:
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        s = k.shape[2]
        scores = (q @ k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        if t > 1:
            # Query i sits at absolute position s - t + i.
            qi = torch.arange(s - t, s, device=x.device)[:, None]
            kj = torch.arange(s, device=x.device)[None, :]
            scores = scores.masked_fill(kj > qi, float("-inf"))
        att = torch.softmax(scores, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(b, t, -1)
        return self.out(y), k, v


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.up = nn.Linear(cfg.hidden, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.hidden, cfg.eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.hidden, cfg.eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, past_k=None, past_v=None):
        a, k, v = self.attn(self.n1(x), cos, sin, past_k, past_v)
        x = x + a
        x = x + self.mlp(self.n2(x))
        return x, k, v


class Decoder(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        c = self.cfg
        self.embed = nn.Embedding(c.vocab_size, c.hidden)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.hidden, c.eps)
        cos, sin = rope_tables(c.hidden // c.n_heads, c.rope_max, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens, cache=None):
        """Return (logits, new_cache).

        cache is a list of (k, v) per layer, or None for a full pass.
        The logits tie to the embedding matrix.
        """
        t = tokens.shape[1]
        start = 0 if cache is None else cache[0][0].shape[2]
        cos = self.cos[start:start + t]
        sin = self.sin[start:start + t]
        x = self.embed(tokens)
        new_cache = []
        for i, blk in enumerate(self.blocks):
            pk, pv = (None, None) if cache is None else cache[i]
            x, k, v = blk(x, cos, sin, pk, pv)
            new_cache.append((k, v))
        x = self.norm(x)
        return x @ self.embed.weight.t(), new_cache


@torch.no_grad()
def generate(model, prompt, n_new, use_cache=True, sync=None):
    """Greedy generation. prompt is a (1, T) int64 tensor.

    sync is called after each token; it forces a device sync for timing.
    """
    toks = prompt
    cache = None
    out = []
    for _ in range(n_new):
        if use_cache:
            inp = toks if cache is None else toks[:, -1:]
            logits, cache = model(inp, cache)
        else:
            logits, _ = model(toks)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        if sync is not None:
            sync(nxt)
        toks = torch.cat([toks, nxt], dim=1)
        out.append(nxt)
    return torch.cat(out, dim=1)
