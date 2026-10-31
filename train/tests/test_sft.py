import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import chatformat as fmt
import sft
import train as train_script
from engine import get_device
from model import Config, Decoder

TRAIN = Path(__file__).resolve().parents[1]
BASE = dict(vocab_size=8192, hidden=64, n_layers=2, n_heads=4, n_kv_heads=1, ffn=128, ctx=512)


@pytest.fixture(scope="module")
def tok():
    return fmt.load_tokenizer(True)


def write_chat_set(directory: Path, tok, pairs, ctx=512, split="train"):
    rows_ids, rows_mask = [], []
    for user, assistant in pairs:
        ids, mask = fmt.example(tok, user, assistant)
        ids, mask = fmt.pad(ids, mask, ctx)
        rows_ids.append(ids)
        rows_mask.append(mask)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{split}_ids.bin").write_bytes(np.array(rows_ids, dtype="<u2").tobytes())
    (directory / f"{split}_mask.bin").write_bytes(np.array(rows_mask, dtype="u1").tobytes())


def test_cosine_lr_warms_up_then_decays_to_the_floor():
    assert sft.cosine_lr(0, 1000, 3e-4, 3e-5, 100) == pytest.approx(3e-6)
    assert sft.cosine_lr(99, 1000, 3e-4, 3e-5, 100) == pytest.approx(3e-4)
    assert sft.cosine_lr(100, 1000, 3e-4, 3e-5, 100) == pytest.approx(3e-4)
    assert sft.cosine_lr(1000, 1000, 3e-4, 3e-5, 100) == pytest.approx(3e-5)
    vals = [sft.cosine_lr(s, 1000, 3e-4, 3e-5, 100) for s in range(100, 1001, 50)]
    assert all(a >= b for a, b in zip(vals, vals[1:])), vals


def test_masked_loss_reads_only_the_masked_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32)
    targets = torch.randint(0, 32, (2, 5))
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    ce = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1),
                         reduction="none").reshape(2, 5)
    want = float((ce * mask).sum() / mask.sum())
    assert sft.masked_loss(logits, targets, mask) == pytest.approx(want, rel=1e-6)

    changed = targets.clone()
    changed[0, 4] = (changed[0, 4] + 1) % 32
    assert sft.masked_loss(logits, changed, mask) == pytest.approx(want, rel=1e-6)


def test_chat_set_reads_rows_and_rejects_a_short_file(tok, tmp_path):
    write_chat_set(tmp_path, tok, [("hi", "hello"), ("bye", "later")])
    rows = sft.ChatSet(tmp_path, "train")
    assert rows.n == 2 and rows.ids.shape == (2, 512)
    ids, mask = rows.get([1, 0])
    assert ids.shape == (2, 512) and mask.shape == (2, 512)
    assert int(mask.sum()) == sum(1 for v in mask[0] if v) + sum(1 for v in mask[1] if v)

    short = tmp_path / "short_ids.bin"
    short.write_bytes(np.zeros(10, dtype="<u2").tobytes())
    (tmp_path / "short_mask.bin").write_bytes(np.zeros(10, dtype="u1").tobytes())
    with pytest.raises(SystemExit):
        sft.ChatSet(tmp_path, "short")


def test_mixed_batch_is_chat_first_then_pretraining(tok, tmp_path):
    write_chat_set(tmp_path, tok, [("hi", "hello"), ("bye", "later"), ("one", "two")])
    chat_set = sft.ChatSet(tmp_path, "train")
    tokens = np.arange(10 * 513, dtype=np.uint16)
    x, y, m = sft.mixed_batch(chat_set, [0, 1], tokens, [3, 4], ctx=512)
    assert x.shape == (4, 511) and y.shape == (4, 511) and m.shape == (4, 511)
    assert int(m[2:].sum()) == 2 * 511, "pretraining rows supervise every position"
    ids, mask = chat_set.get([0, 1])
    assert int(m[:2].sum()) == int(mask[:, 1:].sum())
    assert x[2, 0] == 3 * 512 and y[2, -1] == 3 * 512 + 511


def test_epoch_order_uses_every_row_once_before_reshuffling():
    order = sft.EpochOrder(10, seed=5)
    assert sorted(order.take(10)) == list(range(10))
    second, third = order.take(3), order.take(7)
    assert sorted(second + third) == list(range(10)), "second epoch is a fresh permutation"


def test_sft_smoke_run_trains_and_saves_a_chat_checkpoint(tok, tmp_path):
    chat_dir = tmp_path / "chat"
    pairs = [(f"question {i}", f"answer {i}") for i in range(6)]
    write_chat_set(chat_dir, tok, pairs, split="train")
    write_chat_set(chat_dir, tok, pairs[:2], split="val")

    pre = tmp_path / "pre.bin"
    rng = np.random.default_rng(0)
    pre.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    model = Decoder(Config(**BASE))
    init = tmp_path / "init.pt"
    torch.save({"step": 0, "config": BASE, "state_dict": model.state_dict()}, init)
    out = tmp_path / "out"
    cmd = [sys.executable, str(TRAIN / "sft.py"), "--init", str(init),
           "--chat-dir", str(chat_dir), "--pretrain", str(pre), "--out", str(out),
           "--smoke", "3", "--device", "cpu", "--batch", "4", "--micro", "2",
           "--val-every", "2", "--ckpt-every", "2", "--log-every", "1",
           "--val-subset-tokens", "4096", "--lr", "1e-3", "--warmup", "1",
           "--lr-floor", "1e-4", "--threads", "1"]
    run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    summary = json.loads((out / "summary.json").read_text())
    assert summary["steps"] == 3
    assert summary["chat_val_final"] is not None
    assert summary["pretrain_val_final"] is not None
    assert summary["chat_target_tokens"] > 0
    assert (out / "log.jsonl").exists()

    ck = torch.load(out / "model.pt", map_location="cpu")
    assert ck["config"]["vocab_size"] == fmt.CHAT_VOCAB
    assert ck["state_dict"]["embed.weight"].shape == (fmt.CHAT_VOCAB, BASE["hidden"])
    assert ck["chat_val_nats"] is not None
    events = [json.loads(line)["event"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert events.count("train") == 3 and events[0] == "config" and events[-1] == "summary"


def test_mix_counts_takes_exact_shares_and_refuses_a_rounded_one():
    assert sft.mix_counts(32, 0.0, 0.75) == (0, 24, 8)
    assert sft.mix_counts(64, 1 / 64, 0.25) == (1, 16, 47)
    with pytest.raises(SystemExit):
        sft.mix_counts(32, 0.015, 0.25)
    with pytest.raises(SystemExit):
        sft.mix_counts(4, 0.0, 1.0)


def test_mixed_batch3_puts_distill_then_chat_then_pretraining(tok, tmp_path):
    write_chat_set(tmp_path / "d", tok, [("dq0", "da0"), ("dq1", "da1")])
    write_chat_set(tmp_path / "c", tok, [("cq0", "ca0"), ("cq1", "ca1")])
    distill = sft.ChatSet(tmp_path / "d", "train")
    chat_set = sft.ChatSet(tmp_path / "c", "train")
    tokens = np.arange(10 * 513, dtype=np.uint16)
    x, y, m = sft.mixed_batch3(distill, [0, 1], chat_set, [0, 1], tokens, [3], ctx=512)
    assert x.shape == (5, 511) and y.shape == (5, 511) and m.shape == (5, 511)
    assert int(m[4:].sum()) == 511, "the pretraining row supervises every position"
    d_ids, d_mask = distill.get([0, 1])
    c_ids, c_mask = chat_set.get([0, 1])
    assert int(m[:2].sum()) == int(d_mask[:, 1:].sum())
    assert int(m[2:4].sum()) == int(c_mask[:, 1:].sum())
    assert x[0, 0] == int(d_ids[0, 0]) and x[2, 0] == int(c_ids[0, 0])
    assert y[4, -1] == 3 * 512 + 511


def test_mixed_batch3_appends_the_second_pretraining_source(tok, tmp_path):
    write_chat_set(tmp_path / "d", tok, [("dq0", "da0"), ("dq1", "da1")])
    write_chat_set(tmp_path / "c", tok, [("cq0", "ca0"), ("cq1", "ca1")])
    distill = sft.ChatSet(tmp_path / "d", "train")
    chat_set = sft.ChatSet(tmp_path / "c", "train")
    tokens = np.arange(10 * 513, dtype=np.uint16)
    wiki = np.arange(10 * 513, dtype=np.uint16) + 1000
    x, y, m = sft.mixed_batch3(distill, [0, 1], chat_set, [0, 1], tokens, [3],
                               ctx=512, tokens2=wiki, pre_rows2=[4, 5])
    assert x.shape == (7, 511) and y.shape == (7, 511) and m.shape == (7, 511)
    assert int(m[5:].sum()) == 2 * 511, "both extra rows supervise every position"
    assert int(x[5, 0]) == 1000 + 4 * 512 and int(x[6, 0]) == 1000 + 5 * 512
    assert int(y[6, -1]) == 1000 + 5 * 512 + 511


def test_sft_distill_run_mixes_three_sets_and_rests(tok, tmp_path):
    pairs = [(f"question {i}", f"answer {i}") for i in range(6)]
    write_chat_set(tmp_path / "d", tok, pairs, split="train")
    write_chat_set(tmp_path / "d", tok, pairs[:2], split="val")
    write_chat_set(tmp_path / "c", tok, pairs, split="train")
    write_chat_set(tmp_path / "c", tok, pairs[:2], split="val")

    pre = tmp_path / "pre.bin"
    rng = np.random.default_rng(0)
    pre.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    init = tmp_path / "init.pt"
    torch.save({"step": 0, "config": BASE,
                "state_dict": Decoder(Config(**BASE)).state_dict()}, init)
    out = tmp_path / "out"
    cmd = [sys.executable, str(TRAIN / "sft.py"), "--init", str(init),
           "--chat-dir", str(tmp_path / "c"), "--distill-dir", str(tmp_path / "d"),
           "--pretrain", str(pre), "--out", str(out),
           "--smoke", "2", "--device", "cpu", "--batch", "4", "--micro", "2",
           "--distill-frac", "0.5", "--chat-frac", "0.25",
           "--val-every", "2", "--ckpt-every", "1", "--log-every", "1",
           "--val-subset-tokens", "4096", "--lr", "1e-3", "--warmup", "1",
           "--lr-floor", "1e-4", "--threads", "1",
           "--pause-every-min", "0.001", "--pause-min", "0.001"]
    run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rows_per_batch"] == {"distill": 2, "chat": 1, "pretrain": 1}
    assert summary["distill_val_final"] is not None
    assert summary["breaks"]["taken"] >= 1
    events = [json.loads(line)["event"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert "pause" in events and events[-1] == "summary"

def test_chat_keep_restricts_the_chat_pool(tok, tmp_path):
    """--chat-keep samples only the listed rows, and the run says so in its config."""
    pairs = [(f"question {i}", f"answer {i}") for i in range(6)]
    write_chat_set(tmp_path / "c", tok, pairs, split="train")
    write_chat_set(tmp_path / "c", tok, pairs[:2], split="val")
    keep = tmp_path / "keep.npy"
    np.save(keep, np.array([0, 2, 4], dtype=np.uint32))

    pre = tmp_path / "pre.bin"
    rng = np.random.default_rng(0)
    pre.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    init = tmp_path / "init.pt"
    torch.save({"step": 0, "config": BASE,
                "state_dict": Decoder(Config(**BASE)).state_dict()}, init)
    out = tmp_path / "out"
    cmd = [sys.executable, str(TRAIN / "sft.py"), "--init", str(init),
           "--chat-dir", str(tmp_path / "c"), "--pretrain", str(pre),
           "--chat-keep", str(keep), "--out", str(out),
           "--smoke", "2", "--device", "cpu", "--batch", "4", "--micro", "2",
           "--pretrain-frac", "0.25", "--val-every", "2", "--ckpt-every", "1",
           "--log-every", "1", "--val-subset-tokens", "4096", "--lr", "1e-3",
           "--warmup", "1", "--lr-floor", "1e-4", "--threads", "1"]
    run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    config = json.loads((out / "log.jsonl").read_text().splitlines()[0])
    assert config["event"] == "config"
    assert config["chat_train"] == 3 and config["chat_keep"] == str(keep)
    assert config["epochs_run"] == 2

def test_sft_rejects_a_pretrain_extra_share_that_is_not_whole_rows(tok, tmp_path):
    pairs = [(f"q{i}", f"a{i}") for i in range(6)]
    write_chat_set(tmp_path / "d", tok, pairs, split="train")
    write_chat_set(tmp_path / "d", tok, pairs[:2], split="val")
    write_chat_set(tmp_path / "c", tok, pairs, split="train")
    write_chat_set(tmp_path / "c", tok, pairs[:2], split="val")
    pre = tmp_path / "pre.bin"
    wiki = tmp_path / "wiki.bin"
    rng = np.random.default_rng(0)
    for path in (pre, wiki):
        path.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    init = tmp_path / "init.pt"
    torch.save({"step": 0, "config": BASE,
                "state_dict": Decoder(Config(**BASE)).state_dict()}, init)
    cmd = [sys.executable, str(TRAIN / "sft.py"), "--init", str(init),
           "--chat-dir", str(tmp_path / "c"), "--distill-dir", str(tmp_path / "d"),
           "--pretrain", str(pre), "--pretrain-extra", str(wiki),
           "--pretrain-extra-frac", "0.5", "--distill-frac", "0.25",
           "--chat-frac", "0.5", "--pretrain-frac", "0.25", "--out", str(tmp_path / "o"),
           "--smoke", "1", "--device", "cpu", "--batch", "4", "--micro", "2",
           "--threads", "1"]
    run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode != 0
    assert "cannot give" in (run.stdout + run.stderr)

def test_distill_run_keeps_the_best_checkpoint_inside_the_limit(tok, tmp_path):
    """best.pt holds the lowest distill loss seen while the forgetting gate held."""
    pairs = [(f"question {i}", f"answer {i}") for i in range(6)]
    write_chat_set(tmp_path / "d", tok, pairs, split="train")
    write_chat_set(tmp_path / "d", tok, pairs[:2], split="val")
    write_chat_set(tmp_path / "c", tok, pairs, split="train")
    write_chat_set(tmp_path / "c", tok, pairs[:2], split="val")
    pre = tmp_path / "pre.bin"
    rng = np.random.default_rng(0)
    pre.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    init = tmp_path / "init.pt"
    torch.save({"step": 0, "config": BASE,
                "state_dict": Decoder(Config(**BASE)).state_dict()}, init)
    out = tmp_path / "out"
    cmd = [sys.executable, str(TRAIN / "sft.py"), "--init", str(init),
           "--chat-dir", str(tmp_path / "c"), "--distill-dir", str(tmp_path / "d"),
           "--pretrain", str(pre), "--out", str(out),
           "--smoke", "3", "--device", "cpu", "--batch", "4", "--micro", "2",
           "--distill-frac", "0.5", "--chat-frac", "0.25", "--val-every", "1",
           "--ckpt-every", "3", "--log-every", "1", "--val-subset-tokens", "4096",
           "--lr", "1e-3", "--warmup", "1", "--lr-floor", "1e-4", "--threads", "1",
           "--forget-limit", "9.0"]
    run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    summary = json.loads((out / "summary.json").read_text())
    assert (out / "best.pt").exists()
    assert summary["best_step"] in (1, 2, 3)
    assert summary["best_distill_nats"] is not None
    events = [json.loads(line)["event"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert "best" in events and "val" in events


@pytest.mark.parametrize("script", [sft, train_script], ids=["sft", "train"])
def test_both_scripts_default_to_cpu_and_the_gemm_kernel(script):
    """Acceptance 5: the own-kernel CPU path is what a bare command runs."""
    base = ["--run", "F"] if script is train_script else []
    args = script.build_parser().parse_args(base)
    assert (args.device, args.matmul) == ("cpu", "gemm")
    forced = script.build_parser().parse_args([*base, "--device", "gpu", "--matmul", "torch"])
    assert (forced.device, forced.matmul) == ("gpu", "torch")


@pytest.mark.parametrize("script", ["sft.py", "train.py"])
def test_gpu_with_the_default_matmul_exits_naming_the_cpu_device(script, tmp_path):
    """Acceptance 6: the new default cannot start a GPU run by accident."""
    base = ["--run", "F"] if script == "train.py" else ["--out", str(tmp_path / "o")]
    run = subprocess.run([sys.executable, str(TRAIN / script), *base, "--device", "gpu"],
                         cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode != 0
    assert "gemm needs --device cpu" in run.stdout + run.stderr
    assert not (tmp_path / "o").exists(), "the guard fires before any run dir exists"


def _gpu_error():
    """The reason get_device("gpu") fails on this host, or None when a GPU exists."""
    try:
        get_device("gpu")
    except RuntimeError as exc:
        return str(exc)
    return None


@pytest.mark.skipif(_gpu_error() is not None, reason="needs a GPU")
def test_gpu_with_torch_matmul_still_trains(tok, tmp_path):
    """Acceptance 6: the GPU path survives the default change."""
    pairs = [(f"question {i}", f"answer {i}") for i in range(6)]
    write_chat_set(tmp_path / "c", tok, pairs, split="train")
    write_chat_set(tmp_path / "c", tok, pairs[:2], split="val")
    pre = tmp_path / "pre.bin"
    rng = np.random.default_rng(0)
    pre.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    init = tmp_path / "init.pt"
    torch.save({"step": 0, "config": BASE,
                "state_dict": Decoder(Config(**BASE)).state_dict()}, init)
    out = tmp_path / "out"
    cmd = [sys.executable, str(TRAIN / "sft.py"), "--init", str(init),
           "--chat-dir", str(tmp_path / "c"), "--pretrain", str(pre), "--out", str(out),
           "--smoke", "2", "--device", "gpu", "--matmul", "torch", "--batch", "4",
           "--micro", "2", "--val-every", "2", "--ckpt-every", "2", "--log-every", "1",
           "--val-subset-tokens", "4096", "--warmup", "1"]
    run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    config = json.loads((out / "log.jsonl").read_text().splitlines()[0])
    assert (config["device"], config["matmul"]) == ("gpu", "torch")
    assert json.loads((out / "summary.json").read_text())["steps"] == 2
