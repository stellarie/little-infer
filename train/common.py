"""Paths and constants shared by the E1 scripts."""
import json
import math
import os
import re
from pathlib import Path


def corpus_name() -> str:
    """Return the LITTLE_CORPUS name, or "" for the legacy corpus."""
    name = os.environ.get("LITTLE_CORPUS", "")
    if name and not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"LITTLE_CORPUS must match [a-z0-9_]+, got {name!r}")
    return name


CORPUS = corpus_name()
TRAIN_DIR = Path(__file__).resolve().parent
REPO = TRAIN_DIR.parent
RUNS = TRAIN_DIR / "runs" / CORPUS
TOKENS = REPO / "data" / "tokens" / CORPUS
TOKENIZER_JSON = REPO / "tokenizer" / CORPUS / "tokenizer.json"
GEMM_PY = REPO / "gemm" / "python"

# data/RESULTS.md, held-out shard 00001, eos not counted.
LEGACY_BYTES_PER_TOKEN = 3.812
_bytes_per_token = None

CTX = 512
RUN_IDS = ("F", "T")


def run_dir(run: str, smoke: bool = False) -> Path:
    return RUNS / (f"smoke_{run}" if smoke else run)


def bytes_per_token() -> float:
    """Return the val bytes per token of the active corpus."""
    global _bytes_per_token
    if _bytes_per_token is None:
        if not CORPUS:
            _bytes_per_token = LEGACY_BYTES_PER_TOKEN
        else:
            meta = TOKENS / "meta.json"
            if not meta.is_file():
                raise FileNotFoundError(f"corpus meta file not found: {meta}")
            _bytes_per_token = float(json.loads(meta.read_text())["bytes_per_token"])
    return _bytes_per_token


def bits_per_byte(nats_per_token: float) -> float:
    return nats_per_token / math.log(2) / bytes_per_token()
