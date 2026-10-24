"""Token files, the fixed batch order, and the fixed validation subset.

A chunk is ctx + 1 consecutive tokens starting at a multiple of ctx. Chunk i
gives inputs tokens[i*ctx : i*ctx+ctx] and targets shifted by one. Documents
are packed back to back with eos between them. No mask crosses documents.
"""
import hashlib
import json

import numpy as np
import torch

from common import CTX, TOKENS


def open_tokens(split: str) -> np.memmap:
    return np.memmap(TOKENS / f"{split}.bin", dtype=np.uint16, mode="r")


def chunk_count(n_tokens: int, ctx: int = CTX) -> int:
    return (n_tokens - 1) // ctx


def gather(tokens, chunk_ids, ctx: int = CTX) -> torch.Tensor:
    """Return an int64 tensor of shape (len(chunk_ids), ctx + 1)."""
    rows = [tokens[int(c) * ctx: int(c) * ctx + ctx + 1] for c in chunk_ids]
    return torch.from_numpy(np.stack(rows).astype(np.int64))


class Sampler:
    """Batch i is a slice of one seeded permutation of all chunk ids.

    The order depends only on (n_chunks, seed, batch). Run F and run T build
    the same sampler, so they see the same tokens in the same order.
    """

    def __init__(self, n_chunks: int, batch: int, seed: int):
        self.n_chunks, self.batch, self.seed = n_chunks, batch, seed
        self.perm = np.random.default_rng(seed).permutation(n_chunks)

    def steps_available(self) -> int:
        return self.n_chunks // self.batch

    def indexes(self, step: int) -> np.ndarray:
        if step >= self.steps_available():
            raise IndexError(f"step {step} is past one epoch")
        return self.perm[step * self.batch:(step + 1) * self.batch]


def index_hash(sampler: Sampler, steps: int = 1000) -> str:
    """sha256 over the chunk indexes of the first `steps` batches."""
    h = hashlib.sha256()
    for s in range(steps):
        h.update(np.ascontiguousarray(sampler.indexes(s), dtype="<i8").tobytes())
    return h.hexdigest()


class IndexLog:
    """Hash the indexes a run actually consumes, so the log is not a recomputation."""

    def __init__(self, steps: int = 1000):
        self.steps = steps
        self.count = 0
        self._h = hashlib.sha256()

    def add(self, ids: np.ndarray) -> None:
        if self.count < self.steps:
            self._h.update(np.ascontiguousarray(ids, dtype="<i8").tobytes())
            self.count += 1

    def hexdigest(self) -> str:
        return self._h.hexdigest()


def val_subset(n_chunks: int, tokens: int = 2_000_000, ctx: int = CTX) -> np.ndarray:
    """Evenly spaced chunk ids that cover about `tokens` tokens."""
    n = min(n_chunks, tokens // ctx)
    return np.unique(np.linspace(0, n_chunks - 1, n).round().astype(np.int64))


def meta() -> dict:
    return json.loads((TOKENS / "meta.json").read_text())
