"""littlest for E1: dense decoder, one KV head, SwiGLU, RMSNorm, RoPE.

Config "ternary=False" is run F (fp32 weights). Config "ternary=True" is run T:
the attention and FFN matrices run through the ternary and int8 quantizers in
the forward pass. The embedding, the tied head, and the norms stay fp32.
Plain torch ops. ``set_matmul("gemm")`` sends the four linear layers of each
block and the tied head to the little_gemm CPU kernel instead, which is a
CPU-only path. ``set_matmul("vk")`` sends them to the little_vk GPU kernels.

``moe_experts > 0`` swaps the SwiGLU of every block for a top-k routed MoE
with fp32 experts. The gemm path runs its experts on the grouped kernel. The
ternary and vk paths do not support it.
"""
import math
from dataclasses import asdict, dataclass, replace

# vk_autograd preloads the system libdrm, which must happen before torch loads.
from vk_autograd import VkLinear  # isort: skip
import torch
import torch.nn as nn
import torch.nn.functional as F

from gemm_autograd import GemmLinear, GemmMoE
from quant import act_ste, ternary_weight

MATMUL = "torch"
MATMUL_KINDS = ("torch", "gemm", "vk")


def set_matmul(kind, model=None):
    """Select the linear-layer path. ``model`` enables the ternary guard.

    The flag is module level, so a caller that switches it must switch it back.
    """
    global MATMUL
    if kind not in MATMUL_KINDS:
        raise ValueError(f"unknown matmul {kind!r}; expected one of {MATMUL_KINDS}")
    if kind in ("gemm", "vk") and model is not None and model.cfg.ternary:
        raise ValueError(f"{kind} training needs a dense model; ternary training stays on torch")
    if kind == "vk" and model is not None and model.cfg.moe_experts > 0:
        raise ValueError("vk training has no MoE; use --matmul gemm or torch")
    MATMUL = kind


@dataclass(frozen=True)
class Config:
    vocab_size: int = 8192
    hidden: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 1
    ffn: int = 1024
    ctx: int = 512
    rope_theta: float = 10000.0
    eps: float = 1e-6
    ternary: bool = False
    moe_experts: int = 0
    moe_topk: int = 2
    moe_ffn: int = 0
    moe_aux: float = 0.01
    moe_shared_ffn: int = 0

    def __post_init__(self):
        if self.moe_experts <= 0:
            if self.moe_shared_ffn > 0:
                raise ValueError("moe_shared_ffn > 0 needs moe_experts > 0")
            return
        if self.ternary:
            raise ValueError("moe_experts > 0 needs ternary=False; ternary MoE is not supported")
        if not 0 < self.moe_topk <= self.moe_experts:
            raise ValueError(f"moe_topk {self.moe_topk} must be in 1..{self.moe_experts}")
        if self.moe_ffn <= 0:
            raise ValueError("moe_experts > 0 needs moe_ffn > 0")

    def dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class QuantLinear(nn.Module):
    """Bias-free linear layer. Weight shape (out, in) matches the gemm W[N,K]."""

    def __init__(self, in_features, out_features, ternary):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.ternary = ternary

    def forward(self, x):
        if not self.ternary:
            if MATMUL == "gemm":
                return GemmLinear.apply(x, self.weight)
            if MATMUL == "vk":
                return VkLinear.apply(x, self.weight)
            return F.linear(x, self.weight)
        return F.linear(act_ste(x), ternary_weight(self.weight))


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
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.hidden // cfg.n_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.qkv = QuantLinear(cfg.hidden, self.q_dim + 2 * self.kv_dim,
                               cfg.ternary)
        self.out = QuantLinear(self.q_dim, cfg.hidden, cfg.ternary)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], -1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k[:, :, None].expand(b, self.n_kv, rep, t, -1).reshape(
                b, self.n_heads, t, self.head_dim)
            v = v[:, :, None].expand(b, self.n_kv, rep, t, -1).reshape(
                b, self.n_heads, t, self.head_dim)
        # The fused path needs about 25% less GPU memory than a manual softmax.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ffn = cfg.ffn
        self.gate_up = QuantLinear(cfg.hidden, 2 * cfg.ffn, cfg.ternary)
        self.down = QuantLinear(cfg.ffn, cfg.hidden, cfg.ternary)

    def forward(self, x):
        gate, up = self.gate_up(x).split([self.ffn, self.ffn], -1)
        return self.down(F.silu(gate) * up)


class MoE(nn.Module):
    """Top-k routed SwiGLU experts. Routing and the gate weights stay in torch.

    ``router`` is [E, hidden]. ``gate`` and ``up`` are [E, F, hidden], ``down``
    is [E, hidden, F]. The gate weights are the top-k softmax scores,
    renormalized to sum to one. Each forward stores ``aux`` (the Switch
    load-balancing term, 1.0 when routing is uniform) and ``counts`` (the
    routing slots per expert).
    """

    def __init__(self, cfg):
        super().__init__()
        self.experts = cfg.moe_experts
        self.topk = cfg.moe_topk
        self.router = nn.Parameter(torch.empty(cfg.moe_experts, cfg.hidden))
        self.gate = nn.Parameter(torch.empty(cfg.moe_experts, cfg.moe_ffn, cfg.hidden))
        self.up = nn.Parameter(torch.empty(cfg.moe_experts, cfg.moe_ffn, cfg.hidden))
        self.down = nn.Parameter(torch.empty(cfg.moe_experts, cfg.hidden, cfg.moe_ffn))
        self.aux = torch.zeros(())
        self.counts = torch.zeros(cfg.moe_experts, dtype=torch.long)

    def route(self, flat):
        probs = F.linear(flat, self.router).softmax(-1)
        # DirectML cannot backprop topk or gather.
        top_i = probs.detach().topk(self.topk, dim=-1).indices
        pick = top_i.unsqueeze(-1) == torch.arange(self.experts, device=top_i.device)
        top_p = (probs.unsqueeze(1) * pick.to(probs.dtype)).sum(-1)
        counts = torch.bincount(top_i.reshape(-1), minlength=self.experts)
        frac = counts.to(probs.dtype) / top_i.numel()
        self.aux = self.experts * (frac * probs.mean(0)).sum()
        self.counts = counts.detach()
        return top_p / top_p.sum(-1, keepdim=True), top_i

    def forward(self, x):
        if MATMUL == "vk":
            raise ValueError("vk training has no MoE; use --matmul gemm or torch")
        b, t, h = x.shape
        flat = x.reshape(-1, h)
        gate_w, top_i = self.route(flat)
        if MATMUL == "gemm":
            y = GemmMoE.apply(flat, gate_w, top_i, self.gate, self.up, self.down)
        else:
            y = torch.zeros_like(flat)
            for e in range(self.experts):
                tok, slot = (top_i == e).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                xe = flat[tok]
                hid = F.silu(xe @ self.gate[e].t()) * (xe @ self.up[e].t())
                y = y.index_add(0, tok, (hid @ self.down[e].t()) * gate_w[tok, slot, None])
        return y.reshape(b, t, h)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.hidden, cfg.eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.hidden, cfg.eps)
        self.mlp = MoE(cfg) if cfg.moe_experts > 0 else SwiGLU(cfg)
        self.shared = (SwiGLU(replace(cfg, ffn=cfg.moe_shared_ffn))
                       if cfg.moe_shared_ffn > 0 else None)

    def ffn(self, h):
        """The only FFN entry point: routed experts plus the shared expert."""
        y = self.mlp(h)
        return y if self.shared is None else y + self.shared(h)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.ffn(self.n2(x))


class Decoder(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        c = self.cfg
        self.embed = nn.Embedding(c.vocab_size, c.hidden)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.hidden, c.eps)
        self.aux_loss = torch.zeros(())
        self.moe_counts = []
        cos, sin = rope_tables(c.hidden // c.n_heads, c.ctx, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        # Same draw order for F and T, so one seed gives identical init.
        std = 0.02
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        nn.init.normal_(self.embed.weight, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv.weight, std=std)
            nn.init.normal_(blk.attn.out.weight, std=resid_std)
            if isinstance(blk.mlp, MoE):
                nn.init.normal_(blk.mlp.router, std=std)
                nn.init.normal_(blk.mlp.gate, std=std)
                nn.init.normal_(blk.mlp.up, std=std)
                nn.init.normal_(blk.mlp.down, std=resid_std)
                continue
            nn.init.normal_(blk.mlp.gate_up.weight, std=std)
            nn.init.normal_(blk.mlp.down.weight, std=resid_std)
        for blk in self.blocks:
            if blk.shared is not None:
                nn.init.normal_(blk.shared.gate_up.weight, std=std)
                nn.init.normal_(blk.shared.down.weight, std=resid_std)

    def forward(self, tokens):
        """Return logits of shape (B, T, vocab). The head ties to the embedding.

        An MoE model also sets ``aux_loss`` (mean over layers of the balance
        term, a scalar tensor) and ``moe_counts`` (one [E] count per layer).
        """
        t = tokens.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        moes = [blk.mlp for blk in self.blocks if isinstance(blk.mlp, MoE)]
        if moes:
            self.aux_loss = torch.stack([m.aux for m in moes]).mean()
            self.moe_counts = [m.counts for m in moes]
        x = self.norm(x)
        if MATMUL == "gemm":
            return GemmLinear.apply(x, self.embed.weight)
        if MATMUL == "vk":
            return VkLinear.apply(x, self.embed.weight)
        return x @ self.embed.weight.t()

    def param_groups(self, weight_decay):
        """Decay matrices and the embedding. Skip the norm gains."""
        decay, no_decay = [], []
        for p in self.parameters():
            (decay if p.ndim >= 2 else no_decay).append(p)
        return [(decay, weight_decay), (no_decay, 0.0)]

    def quant_linears(self):
        """Yield (name, module) for every matrix that run T quantizes."""
        for i, blk in enumerate(self.blocks):
            yield f"blocks.{i}.attn.qkv", blk.attn.qkv
            yield f"blocks.{i}.attn.out", blk.attn.out
            yield f"blocks.{i}.mlp.gate_up", blk.mlp.gate_up
            yield f"blocks.{i}.mlp.down", blk.mlp.down


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def active_params(model) -> int:
    """Parameters one token uses: all of them minus the experts it skips."""
    c = model.cfg
    skipped = max(0, c.moe_experts - c.moe_topk) * c.n_layers * 3 * c.moe_ffn * c.hidden
    return count_params(model) - skipped
