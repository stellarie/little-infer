"""Shared helpers: paths, step timing, peak memory."""
import resource
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

DATA = Path(__file__).resolve().parent
ROOT = DATA.parent
RAW = DATA / "raw"
TOKENS = DATA / "tokens"
TOKENIZER_JSON = ROOT / "tokenizer" / "tokenizer.json"
REPO = "littlelearner/LittleCurriculum"
VOCAB_SIZE = 8192
SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>"]


def shard_name(i: int) -> str:
    return f"shard_{i:05d}.parquet"


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb() -> float:
    # ru_maxrss is in KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10


@contextmanager
def timed(label: str):
    """Print wall time, CPU time, mean cores used, and peak RSS."""
    proc = psutil.Process()
    t0 = time.perf_counter()
    c0 = proc.cpu_times()
    yield
    dt = time.perf_counter() - t0
    c1 = proc.cpu_times()
    cpu = (c1.user - c0.user) + (c1.system - c0.system)
    print(
        f"[{label}] wall={dt:.1f}s cpu={cpu:.1f}s cores={cpu / dt:.2f} "
        f"peak_rss={peak_rss_mb():.0f}MiB",
        flush=True,
    )
