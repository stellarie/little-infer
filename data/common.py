"""Shared helpers: paths, step timing, peak memory."""
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import psutil


def corpus_name() -> str:
    """Return the LITTLE_CORPUS name, or "" for the legacy corpus."""
    name = os.environ.get("LITTLE_CORPUS", "")
    if name and not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"LITTLE_CORPUS must match [a-z0-9_]+, got {name!r}")
    return name


CORPUS = corpus_name()
DATA = Path(__file__).resolve().parent
ROOT = DATA.parent
RAW = DATA / "raw"
TOKENS = DATA / "tokens" / CORPUS
TOKENIZER_JSON = ROOT / "tokenizer" / CORPUS / "tokenizer.json"
TOKENIZER_CHAT_JSON = TOKENIZER_JSON.parent / "tokenizer-chat.json"
REPO = "littlelearner/LittleCurriculum"
VOCAB_SIZE = 8192
SPECIALS = ["<|bos|>", "<|eos|>", "<|pad|>"]


def shard_name(i: int) -> str:
    return f"shard_{i:05d}.parquet"


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb() -> float:
    if sys.platform == "win32":
        return _peak_rss_mb_win32()
    return _peak_rss_mb_posix()


def _peak_rss_mb_posix() -> float:
    import resource

    # ru_maxrss is in KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10


def _peak_rss_mb_win32() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


@contextmanager
def timed(label: str):
    """Print wall time, CPU time, mean cores used, and peak RSS or working set."""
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
