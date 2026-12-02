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
    n_loops: int = 1
    n_prelude: int = 0
    n_coda: int = 0
    loop_inject: bool = False
    loop_norm: bool = False
    loop_bptt: int = 0
    mla_dim: int = 0
    sparse_topk_blocks: int = 0
    sparse_block_size: int = 32

    def __post_init__(self):
        if self.n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {self.n_loops}")
        if self.n_prelude < 0:
            raise ValueError(f"n_prelude must be >= 0, got {self.n_prelude}")
        if self.n_coda < 0:
            raise ValueError(f"n_coda must be >= 0, got {self.n_coda}")
        if self.loop_bptt < 0:
            raise ValueError(f"loop_bptt must be >= 0, got {self.loop_bptt}")
        if self.mla_dim < 0:
            raise ValueError(f"mla_dim must be >= 0, got {self.mla_dim}")
        if self.sparse_topk_blocks < 0:
            raise ValueError(f"sparse_topk_blocks must be >= 0, got {self.sparse_topk_blocks}")
        if self.sparse_block_size < 1:
            raise ValueError(f"sparse_block_size must be >= 1, got {self.sparse_block_size}")
        if self.n_loops > 1 and self.n_prelude + self.n_coda >= self.n_layers:
            raise ValueError(
                f"n_prelude ({self.n_prelude}) + n_coda ({self.n_coda}) must be < n_layers ({self.n_layers}) when n_loops > 1"
            )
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

    def effective_layers_for(self, n_loops: int | None = None) -> int:
        loops = self.n_loops if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        return self.n_prelude + (self.n_layers - self.n_prelude - self.n_coda) * loops + self.n_coda

    @property
    def effective_layers(self) -> int:
        return self.effective_layers_for(self.n_loops)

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


def sparse_causal_attention(q, k, v, block_size: int, topk_blocks: int, pos: int = 0):
    """DeepSelect-style block-sparse causal attention.

    Pools keys into contiguous blocks of ``block_size`` tokens. Each query at
    absolute position ``q_pos`` (in block ``qb = q_pos // block_size``) attends
    causally to its current local block ``qb`` plus the top ``topk_blocks``
    strictly prior blocks ``kb < qb`` scored against pooled block keys.
    """
    b, h, t_q, d = q.shape
    s = k.shape[-2]
    n_blocks = (s + block_size - 1) // block_size
    pad = n_blocks * block_size - s
    k_pad = F.pad(k, (0, 0, 0, pad)) if pad > 0 else k
    k_blocks = k_pad.view(b, h, n_blocks, block_size, d)
    counts = torch.full((n_blocks,), block_size, device=q.device, dtype=q.dtype)
    if pad > 0:
        counts[-1] = block_size - pad
    k_pool = k_blocks.sum(dim=-2) / counts.view(1, 1, n_blocks, 1)

    q_pos = torch.arange(pos, pos + t_q, device=q.device)
    q_blk = q_pos // block_size
    k_pos = torch.arange(s, device=q.device)
    k_blk = k_pos // block_size
    blk_idx = torch.arange(n_blocks, device=q.device)

    prior_mask = blk_idx[None, :] < q_blk[:, None]  # (t_q, n_blocks)
    blk_scores = (q @ k_pool.transpose(-2, -1)) * (d ** -0.5)
    prior_scores = blk_scores.masked_fill(~prior_mask, float("-inf"))
    k_eff = min(topk_blocks, n_blocks)
    top_idx = prior_scores.topk(k_eff, dim=-1).indices

    sel_blk = torch.zeros((b, h, t_q, n_blocks), device=q.device, dtype=torch.bool)
    sel_blk.scatter_(-1, top_idx, True)
    sel_blk = (sel_blk & prior_mask) | (blk_idx[None, :] == q_blk[:, None])

    sel_tok = sel_blk.index_select(-1, k_blk)
    causal = k_pos[None, :] <= q_pos[:, None]
    allowed = sel_tok & causal

    att = (q @ k.transpose(-2, -1)) * (d ** -0.5)
    att = att.masked_fill(~allowed, float("-inf"))
    return F.softmax(att, dim=-1) @ v


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.hidden // cfg.n_heads
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv * self.head_dim
        self.mla_dim = cfg.mla_dim
        self.sparse_topk_blocks = cfg.sparse_topk_blocks
        self.sparse_block_size = cfg.sparse_block_size
        if self.mla_dim > 0:
            self.q_proj = QuantLinear(cfg.hidden, self.q_dim, cfg.ternary)
            self.kv_down = QuantLinear(cfg.hidden, self.mla_dim, cfg.ternary)
            self.kv_up = QuantLinear(self.mla_dim, 2 * self.kv_dim, cfg.ternary)
        else:
            self.qkv = QuantLinear(cfg.hidden, self.q_dim + 2 * self.kv_dim,
                                   cfg.ternary)
        self.out = QuantLinear(self.q_dim, cfg.hidden, cfg.ternary)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        if self.mla_dim > 0:
            q = self.q_proj(x)
            c_kv = self.kv_down(x)
            k, v = self.kv_up(c_kv).split([self.kv_dim, self.kv_dim], -1)
        else:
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
        if self.sparse_topk_blocks > 0:
            y = sparse_causal_attention(q, k, v, self.sparse_block_size,
                                        self.sparse_topk_blocks)
        elif q.dtype == torch.float64:
            # torch 2.4.1+cpu SDPA with is_causal=True produces NaNs in float64.
            att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            mask = torch.triu(
                torch.ones(t, t, device=q.device, dtype=torch.bool), diagonal=1
            )
            att = att.masked_fill(mask, float("-inf"))
            y = F.softmax(att, dim=-1) @ v
        else:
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
        return top_p / top_p.sum(-1, keepdim=True).clamp(min=1e-9), top_i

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
        self.loop_norm = RMSNorm(c.hidden, c.eps) if c.loop_norm else None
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
        resid_std = std / math.sqrt(2 * self.cfg.effective_layers)
        nn.init.normal_(self.embed.weight, std=std)
        for blk in self.blocks:
            if blk.attn.mla_dim > 0:
                nn.init.normal_(blk.attn.q_proj.weight, std=std)
                nn.init.normal_(blk.attn.kv_down.weight, std=std)
                nn.init.normal_(blk.attn.kv_up.weight, std=std)
            else:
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

    def iter_blocks(self, n_loops: int | None = None):
        """Yield ``(exec_idx, stage, loop_idx, blk)`` in execution order."""
        loops = self.cfg.n_loops if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        p = self.cfg.n_prelude
        core_end = len(self.blocks) - self.cfg.n_coda
        exec_idx = 0
        for blk in self.blocks[:p]:
            yield exec_idx, "prelude", 0, blk
            exec_idx += 1
        for r in range(loops):
            for blk in self.blocks[p:core_end]:
                yield exec_idx, "core", r, blk
                exec_idx += 1
        for blk in self.blocks[core_end:]:
            yield exec_idx, "coda", 0, blk
            exec_idx += 1

    def forward(self, tokens, n_loops: int | None = None):
        """Return logits of shape (B, T, vocab). The head ties to the embedding.

        An MoE model also sets ``aux_loss`` (mean over executed layers of the
        balance term, a scalar tensor) and ``moe_counts`` (one [E] count per
        executed layer).
        """
        loops = self.cfg.n_loops if n_loops is None else n_loops
        if loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {loops}")
        p = self.cfg.n_prelude
        core_end = len(self.blocks) - self.cfg.n_coda
        t = tokens.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        x = self.embed(tokens)
        auxes, counts = [], []

        def run_block(blk, h):
            h = blk(h, cos, sin)
            if isinstance(blk.mlp, MoE):
                auxes.append(blk.mlp.aux)
                counts.append(blk.mlp.counts)
            return h

        for blk in self.blocks[:p]:
            x = run_block(blk, x)
        e = x
        bptt_start = max(0, loops - self.cfg.loop_bptt) if self.cfg.loop_bptt > 0 else 0
        for r in range(loops):
            if self.cfg.loop_bptt > 0 and r == bptt_start and r > 0:
                x = x.detach()
            if r < bptt_start:
                with torch.no_grad():
                    if r > 0:
                        if self.cfg.loop_inject:
                            x = x + e
                        if self.cfg.loop_norm:
                            x = self.loop_norm(x)
                    for blk in self.blocks[p:core_end]:
                        x = run_block(blk, x)
            else:
                if r > 0:
                    if self.cfg.loop_inject:
                        x = x + e
                    if self.cfg.loop_norm:
                        x = self.loop_norm(x)
                for blk in self.blocks[p:core_end]:
                    x = run_block(blk, x)
        for blk in self.blocks[core_end:]:
            x = run_block(blk, x)
        if auxes:
            self.aux_loss = torch.stack(auxes).mean()
            self.moe_counts = counts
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
            if blk.attn.mla_dim > 0:
                yield f"blocks.{i}.attn.q_proj", blk.attn.q_proj
                yield f"blocks.{i}.attn.kv_down", blk.attn.kv_down
                yield f"blocks.{i}.attn.kv_up", blk.attn.kv_up
            else:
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
