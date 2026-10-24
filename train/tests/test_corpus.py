"""Tests for the LITTLE_CORPUS switch in train/common.py and data/common.py.

The paths resolve at import, so every test runs the module in a subprocess
with a real environment.
"""
import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

TRAIN = Path(__file__).resolve().parents[1]
REPO = TRAIN.parent
DATA = REPO / "data"
PATHS = ("TOKENS", "TOKENIZER_JSON")


def run(code: str, corpus=None, check=True):
    """Run `code` in a fresh interpreter inside train/ and return the process."""
    env = {k: v for k, v in os.environ.items() if k != "LITTLE_CORPUS"}
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    if corpus is not None:
        env["LITTLE_CORPUS"] = corpus
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=TRAIN,
                          env=env, capture_output=True, text=True)
    if check:
        assert proc.returncode == 0, proc.stderr
    return proc


def train_paths(corpus=None) -> dict:
    code = """
        import json, common
        print(json.dumps({k: str(getattr(common, k)) for k in
                          ("TOKENS", "TOKENIZER_JSON", "RUNS")}))
    """
    return json.loads(run(code, corpus).stdout)


def data_paths(corpus=None) -> dict:
    code = f"""
        import json, sys
        sys.path.insert(0, {str(DATA)!r})
        import common
        print(json.dumps({{k: str(getattr(common, k)) for k in
                          ("TOKENS", "TOKENIZER_JSON")}}))
    """
    return json.loads(run(code, corpus).stdout)


@pytest.mark.parametrize("corpus", [None, ""])
def test_default_paths_equal_the_legacy_paths(corpus):
    got = train_paths(corpus)
    assert got["TOKENS"] == str(REPO / "data" / "tokens")
    assert got["TOKENIZER_JSON"] == str(REPO / "tokenizer" / "tokenizer.json")
    assert got["RUNS"] == str(REPO / "train" / "runs")
    assert data_paths(corpus) == {"TOKENS": got["TOKENS"],
                                  "TOKENIZER_JSON": got["TOKENIZER_JSON"]}


def test_wikien_paths_are_namespaced_and_both_common_modules_agree():
    got = train_paths("wikien")
    assert got["TOKENS"] == str(REPO / "data" / "tokens" / "wikien")
    assert got["TOKENIZER_JSON"] == str(REPO / "tokenizer" / "wikien" / "tokenizer.json")
    assert got["RUNS"] == str(REPO / "train" / "runs" / "wikien")
    assert data_paths("wikien") == {"TOKENS": got["TOKENS"],
                                    "TOKENIZER_JSON": got["TOKENIZER_JSON"]}


@pytest.mark.parametrize("bad", ["../x", "a/b", "Wiki", "a b", "wikien-2", "wikien\n", ".."])
def test_invalid_corpus_name_raises_value_error_in_both_modules(bad):
    proc = run("import common", bad, check=False)
    assert proc.returncode != 0 and "ValueError" in proc.stderr
    code = f"import sys; sys.path.insert(0, {str(DATA)!r}); import common"
    proc = run(code, bad, check=False)
    assert proc.returncode != 0 and "ValueError" in proc.stderr


def test_chat_tokenizer_sits_beside_the_corpus_tokenizer():
    code = """
        import chatformat
        print(chatformat.TOKENIZER_CHAT_JSON)
    """
    legacy = run(code).stdout.strip()
    wikien = run(code, "wikien").stdout.strip()
    assert legacy == str(REPO / "tokenizer" / "tokenizer-chat.json")
    assert wikien == str(REPO / "tokenizer" / "wikien" / "tokenizer-chat.json")


def test_legacy_bits_per_byte_keeps_the_3_812_constant():
    code = """
        import math, common
        print(common.bytes_per_token(), common.bits_per_byte(math.log(2) * 3.812))
    """
    bpt, bpb = map(float, run(code).stdout.split())
    assert bpt == 3.812
    assert bpb == pytest.approx(1.0)


def test_bits_per_byte_reads_bytes_per_token_from_corpus_meta(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"bytes_per_token": 4.0}))
    code = f"""
        import math, json, common
        from pathlib import Path
        common.TOKENS = Path({str(tmp_path)!r})
        first = common.bits_per_byte(math.log(2) * 2)
        (common.TOKENS / "meta.json").write_text(json.dumps({{"bytes_per_token": 5.0}}))
        print(first, common.bytes_per_token())
    """
    first, cached = map(float, run(code, "wikien").stdout.split())
    assert first == pytest.approx(0.5)
    assert cached == 4.0  # the first read is cached


def test_missing_meta_raises_at_call_time_and_names_the_path(tmp_path):
    code = f"""
        import common
        from pathlib import Path
        common.TOKENS = Path({str(tmp_path)!r})
        print("imported")
        try:
            common.bytes_per_token()
        except FileNotFoundError as e:
            print(e)
    """
    out = run(code, "wikien").stdout
    assert out.startswith("imported")
    assert str(tmp_path / "meta.json") in out


def test_eval_reports_bits_per_byte_from_the_corpus_meta(tmp_path):
    # Runs eval.main on CPU with a tiny random model and a tiny val file.
    tokens = tmp_path / "tokens"
    tokens.mkdir()
    (tokens / "meta.json").write_text(json.dumps({"bytes_per_token": 4.25}))
    rng = np.random.default_rng(0)
    rng.integers(3, 64, 2048).astype(np.uint16).tofile(tokens / "val.bin")
    code = f"""
        import sys
        from pathlib import Path
        import common
        common.TOKENS = Path({str(tokens)!r})
        import torch
        from model import Config, Decoder
        cfg = Config(vocab_size=64, hidden=32, n_layers=1, n_heads=2, n_kv_heads=1,
                     ffn=64, ctx=512)
        torch.manual_seed(0)
        ck = {{"step": 0, "config": cfg.dict(), "state_dict": Decoder(cfg).state_dict()}}
        torch.save(ck, {str(tmp_path / "model.pt")!r})
        import eval as ev
        sys.argv = ["eval.py", "--run", "F", "--model", {str(tmp_path / "model.pt")!r},
                    "--device", "cpu", "--max-chunks", "3", "--no-save"]
        ev.main()
    """
    out = run(code, "wikien").stdout
    line = next(x for x in out.splitlines() if x.startswith("validation loss"))
    assert "at 4.25 bytes per token" in line
    nats = float(line.split(":")[1].split("nats")[0])
    bpb = float(line.split("nats per token,")[1].split("bits")[0])
    assert bpb == pytest.approx(nats / math.log(2) / 4.25, abs=1e-3)
