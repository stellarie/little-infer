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
RUNS = Path(os.environ["LITTLE_RUNS_DIR"]) if os.environ.get("LITTLE_RUNS_DIR") else TRAIN_DIR / "runs" / CORPUS
TOKENS = Path(os.environ["LITTLE_TOKENS_DIR"]) if os.environ.get("LITTLE_TOKENS_DIR") else REPO / "data" / "tokens" / CORPUS
TOKENIZER_JSON = REPO / "tokenizer" / CORPUS / "tokenizer.json"
GEMM_PY = REPO / "gemm" / "python"

# data/RESULTS.md, held-out shard 00001, eos not counted.
LEGACY_BYTES_PER_TOKEN = 3.812
_bytes_per_token = None

CTX = 512
RUN_IDS = ("F", "T")


def run_dir(run: str, smoke: bool = False) -> Path:
    return RUNS / (f"smoke_{run}" if smoke else run)


def check_run_corpus(path: Path) -> None:
    """Raise ValueError when a checkpoint under ``runs/`` belongs to another corpus.

    The tokenizer comes from ``LITTLE_CORPUS``, so a mismatch loads the wrong
    vocabulary and fails without an error. A path outside ``runs/`` is not checked.
    """
    runs = (TRAIN_DIR / "runs").resolve()
    path = Path(path).resolve()
    if not path.is_relative_to(runs):
        return
    parts = path.relative_to(runs).parts
    # A corpus directory holds run directories. A run directory holds model.pt.
    has_corpus = len(parts) >= 3 and not (runs / parts[0] / "model.pt").exists()
    corpus = parts[0] if has_corpus else ""
    if corpus == CORPUS:
        return
    if corpus:
        raise ValueError(f"checkpoint {path} belongs to corpus {corpus!r}; "
                         f"set LITTLE_CORPUS={corpus}")
    raise ValueError(f"checkpoint {path} belongs to the legacy corpus; unset LITTLE_CORPUS")


def is_chat_run(run: str) -> bool:
    """True for a run with the chat tokenizer and the chat template."""
    return run.upper().startswith(("SFT", "DISTILL"))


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


def save_atomic(obj, path: Path) -> None:
    import torch
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}
