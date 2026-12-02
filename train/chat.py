"""Chat-run helpers: embedding resize, logit mask, and cached decoding.

Run F has 8192 embedding rows. The chat runs use 8200 rows: the three chat
tokens at 8192 to 8194, and five unused rows at 8195 to 8199 whose logits are
masked. Decoding keeps one K/V buffer per layer, so a step reads only the new
token instead of the whole prefix.
"""
import numpy as np
import torch
import torch.nn.functional as F

import chatformat as fmt
import common
from model import Config, Decoder, apply_rope, sparse_causal_attention


def mask_logits(logits, value=float("-inf")):
    """Set the five unused row logits to ``value`` (clones when ``requires_grad``).

    The loss path passes a finite floor: the one-hot loss multiplies those logits
    by zero, and minus infinity times zero is NaN.
    """
    if logits.requires_grad and logits._is_view():
        logits = logits.clone()
    logits[..., fmt.MASKED_FROM:] = value
    return logits


@torch.no_grad()
def resize_embedding(model, rows: int = fmt.CHAT_VOCAB):
    """Grow the tied embedding to ``rows``. New rows start at the mean of the old rows.

    The embedding is also the output head, so the logits grow with it and no
    other weight changes shape.
    """
    weight = model.embed.weight
    if weight.shape[0] >= rows:
        return model
    emb = torch.nn.Embedding(rows, weight.shape[1], device=weight.device,
                             dtype=weight.dtype)
    emb.weight[:weight.shape[0]] = weight
    emb.weight[weight.shape[0]:] = weight.mean(0)
    model.embed = emb
    model.cfg = Config(**{**model.cfg.dict(), "vocab_size": rows})
    return model


def load_checkpoint(path, device="cpu"):
    common.check_run_corpus(path)
    ck = torch.load(path, map_location="cpu")
    model = Decoder(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(device), ck


def load_chat_model(path, device="cpu"):
    """Load a chat checkpoint: 8200 rows and the chat tokenizer."""
    model, ck = load_checkpoint(path, device)
    resize_embedding(model)
    return model.eval(), fmt.load_tokenizer(True), ck


class KVCache:
    """One K/V (or compressed MLA latent) buffer per executed layer, filled from position 0 up. Batch size is 1."""

    def __init__(self, cfg, device=None, dtype=torch.float32, n_loops: int | None = None):
        n_exec = cfg.effective_layers_for(n_loops)
        self.mla_dim = cfg.mla_dim
        if cfg.mla_dim > 0:
            self.c_kv = [torch.zeros((1, cfg.ctx, cfg.mla_dim), device=device, dtype=dtype)
                         for _ in range(n_exec)]
            self.k = None
            self.v = None
        else:
            head_dim = cfg.hidden // cfg.n_heads
            shape = (1, cfg.n_kv_heads, cfg.ctx, head_dim)
            self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_exec)]
            self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_exec)]
            self.c_kv = None
        self.n = 0

    def reset(self):
        self.n = 0


@torch.no_grad()
def forward_cached(model, ids, cache, n_loops: int | None = None):
    """Logits for ``ids`` appended to ``cache``, equivalent to ``model(prefix)``.

    Mirrors ``Decoder.forward`` and ``Block.forward`` but reads past keys from the
    cache. A single token attends to every cached key, so it takes no mask.
    """
    cfg = model.cfg
    t = ids.shape[1]
    pos = cache.n
    if pos + t > cfg.ctx:
        raise ValueError(f"{pos + t} tokens exceed ctx {cfg.ctx}")
    cos, sin = model.cos[pos:pos + t], model.sin[pos:pos + t]
    x = model.embed(ids)
    e = None
    last_core_loop = -1
    for exec_idx, stage, loop_idx, blk in model.iter_blocks(n_loops):
        if stage == "core" and loop_idx != last_core_loop:
            if loop_idx == 0:
                e = x
            else:
                if cfg.loop_inject:
                    x = x + e
                if cfg.loop_norm:
                    x = model.loop_norm(x)
            last_core_loop = loop_idx
        a = blk.attn
        h1 = blk.n1(x)
        if cfg.mla_dim > 0:
            q = apply_rope(a.q_proj(h1).view(1, t, a.n_heads, a.head_dim).transpose(1, 2), cos, sin)
            cache.c_kv[exec_idx][:, pos:pos + t] = a.kv_down(h1)
            c_all = cache.c_kv[exec_idx][:, :pos + t]
            kk, vv = a.kv_up(c_all).split([a.kv_dim, a.kv_dim], -1)
            kk = apply_rope(kk.view(1, pos + t, a.n_kv, a.head_dim).transpose(1, 2),
                            model.cos[:pos + t], model.sin[:pos + t])
            vv = vv.view(1, pos + t, a.n_kv, a.head_dim).transpose(1, 2)
        else:
            q, k, v = a.qkv(h1).split([a.q_dim, a.kv_dim, a.kv_dim], -1)
            q = apply_rope(q.view(1, t, a.n_heads, a.head_dim).transpose(1, 2), cos, sin)
            k = apply_rope(k.view(1, t, a.n_kv, a.head_dim).transpose(1, 2), cos, sin)
            v = v.view(1, t, a.n_kv, a.head_dim).transpose(1, 2)
            cache.k[exec_idx][:, :, pos:pos + t] = k
            cache.v[exec_idx][:, :, pos:pos + t] = v
            kk, vv = cache.k[exec_idx][:, :, :pos + t], cache.v[exec_idx][:, :, :pos + t]
        if a.n_kv != a.n_heads:
            rep = a.n_heads // a.n_kv
            kk = kk[:, :, None].expand(1, a.n_kv, rep, pos + t, -1).reshape(
                1, a.n_heads, pos + t, a.head_dim)
            vv = vv[:, :, None].expand(1, a.n_kv, rep, pos + t, -1).reshape(
                1, a.n_heads, pos + t, a.head_dim)
        if cfg.sparse_topk_blocks > 0:
            y = sparse_causal_attention(q, kk, vv, cfg.sparse_block_size,
                                        cfg.sparse_topk_blocks, pos=pos)
        elif t > 1 and pos:
            allowed = torch.ones(t, pos + t, dtype=torch.bool, device=ids.device).tril(diagonal=pos)
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=allowed)
        else:
            y = F.scaled_dot_product_attention(q, kk, vv, is_causal=t > 1)
        x = x + a.out(y.transpose(1, 2).reshape(1, t, -1))
        x = x + blk.ffn(blk.n2(x))
    cache.n = pos + t
    return model.norm(x) @ model.embed.weight.t()


def apply_repetition_penalty(logits, token_ids, penalty):
    """Penalise each distinct id in ``token_ids`` once, in place.

    CTRL's rule: divide a positive logit by ``penalty`` and multiply a negative
    one. A logit equal to zero stays zero.
    """
    if penalty == 1.0:
        return logits
    for tid in {int(t) for t in token_ids}:
        v = logits[tid]
        logits[tid] = v / penalty if v > 0 else v * penalty
    return logits


def filter_probs(probs, top_p, min_p=0.0):
    """Sorted probabilities after min-p, then nucleus truncation. Renormalised.

    min-p drops every token below ``min_p`` times the top probability, so it runs
    first and top-p selects from the smaller set.
    """
    p, idx = probs.sort(descending=True)
    if min_p > 0:
        keep = p >= min_p * p[0]
        p, idx = p[keep], idx[keep]
    keep = p.cumsum(0) - p < top_p
    return p[keep] / p[keep].sum(), idx[keep]


@torch.no_grad()
def sample_next(logits, recent, temp, top_p, min_p, rep_penalty, gen):
    """One token id. Penalty on the raw logits, then temperature, min-p, top-p."""
    step = logits.float().clone()
    apply_repetition_penalty(step, recent, rep_penalty)
    step = mask_logits(step / max(temp, 1e-5))
    p, idx = filter_probs(torch.softmax(step, -1), top_p, min_p)
    return int(idx[torch.multinomial(p, 1, generator=gen)])


@torch.no_grad()
def generate(model, ids, n_new, temp, top_p, gen, stop_ids=(fmt.END_ID, fmt.EOS_ID),
             min_p=0.0, rep_penalty=1.0, rep_window=64):
    """Yield new token ids. One prefill, then one token per step through the cache.

    The repetition penalty sees the last ``rep_window`` generated tokens only.
    A stop id is not yielded.
    """
    cfg = model.cfg
    device = model.embed.weight.device
    ids = list(ids)[-(cfg.ctx - 1):]
    if not ids:
        return
    cache = KVCache(cfg, device, model.embed.weight.dtype)
    logits = forward_cached(model, torch.tensor([ids], dtype=torch.long, device=device), cache)[0, -1]
    recent = []
    for _ in range(n_new):
        window = recent[-rep_window:] if rep_window > 0 else []
        nxt = sample_next(logits, window, temp, top_p, min_p, rep_penalty, gen)
        if nxt in stop_ids:
            return
        yield nxt
        recent.append(nxt)
        if cache.n >= cfg.ctx:
            return
        logits = forward_cached(
            model, torch.tensor([[nxt]], dtype=torch.long, device=device), cache)[0, -1]


def generate_backend(impl, ctx, ids, n_new, temp, top_p, gen,
                     stop_ids=(fmt.END_ID, fmt.EOS_ID), min_p=0.0,
                     rep_penalty=1.0, rep_window=64):
    """Yield new token ids through a kernel backend. Same rules as ``generate``.

    ``impl`` holds its own KV cache: ``reset()``, ``prefill(ids)``, ``step(id)``,
    and the position count ``n``. One prefill, then one token per step. The
    cache is cleared first, so no prompt sees the previous prompt's keys.
    """
    ids = list(ids)[-(ctx - 1):]
    if not ids:
        return
    impl.reset()
    logits = torch.from_numpy(np.asarray(impl.prefill(ids), dtype=np.float32))
    recent = []
    for _ in range(n_new):
        window = recent[-rep_window:] if rep_window > 0 else []
        nxt = sample_next(logits, window, temp, top_p, min_p, rep_penalty, gen)
        if nxt in stop_ids:
            return
        yield nxt
        recent.append(nxt)
        if impl.n >= ctx:
            return
        logits = torch.from_numpy(np.asarray(impl.step(nxt), dtype=np.float32))
