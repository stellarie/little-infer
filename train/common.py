"""Paths and constants shared by the E1 scripts."""
import math
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parent
REPO = TRAIN_DIR.parent
RUNS = TRAIN_DIR / "runs"
TOKENS = REPO / "data" / "tokens"
TOKENIZER_JSON = REPO / "tokenizer" / "tokenizer.json"
GEMM_PY = REPO / "gemm" / "python"

# data/RESULTS.md, held-out shard 00001, eos not counted.
BYTES_PER_TOKEN = 3.812

CTX = 512
RUN_IDS = ("F", "T")


def run_dir(run: str, smoke: bool = False) -> Path:
    return RUNS / (f"smoke_{run}" if smoke else run)


def bits_per_byte(nats_per_token: float) -> float:
    return nats_per_token / math.log(2) / BYTES_PER_TOKEN
