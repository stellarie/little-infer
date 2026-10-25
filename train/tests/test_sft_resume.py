"""Crash and resume for ``sft.py``.

A run of 2N steps must equal N steps, a crash after the checkpoint, and
``--resume`` for N more. The crash is simulated in a child process that
raises right after the step-N ``ckpt.pt`` write, so no production flag exists
only for the test.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import sft
from model import Config, Decoder
from test_sft import BASE, TRAIN, tok, write_chat_set  # noqa: F401

HALF = 2
CRASH = 99
CRASH_RUNNER = """
import sys
sys.path.insert(0, {train!r})
import sft
real = sft.save_atomic
def crash_after_ckpt(obj, path):
    real(obj, path)
    if path.name == "ckpt.pt" and obj["step"] == {half}:
        raise SystemExit({code})
sft.save_atomic = crash_after_ckpt
sys.argv = ["sft.py"] + {argv!r}
sft.main()
"""


def build_fixture(root: Path, tok):
    pairs = [(f"question {i}", f"answer {i}") for i in range(6)]
    for name in ("c", "d"):
        write_chat_set(root / name, tok, pairs, split="train")
        write_chat_set(root / name, tok, pairs[:2], split="val")
    pre = root / "pre.bin"
    rng = np.random.default_rng(0)
    pre.write_bytes(rng.integers(0, 8192, size=96 * 513, dtype=np.uint16).tobytes())
    torch.manual_seed(0)
    init = root / "init.pt"
    torch.save({"step": 0, "config": BASE,
                "state_dict": Decoder(Config(**BASE)).state_dict()}, init)
    return init, pre


def sft_args(root, init, pre, out, steps, matmul, forget, distill=True, lr="1e-3"):
    args = ["--init", str(init), "--chat-dir", str(root / "c"), "--pretrain", str(pre),
            "--out", str(out), "--smoke", str(steps), "--device", "cpu",
            "--matmul", matmul, "--batch", "4", "--micro", "2",
            "--val-every", "1", "--ckpt-every", str(HALF), "--log-every", "1",
            "--val-subset-tokens", "4096", "--lr", lr, "--warmup", "2",
            "--lr-floor", "1e-4", "--threads", "1", "--forget-limit", forget]
    if distill:
        args += ["--distill-dir", str(root / "d"), "--distill-frac", "0.5",
                 "--chat-frac", "0.25"]
    else:
        args += ["--pretrain-frac", "0.25"]
    return args


def run_child(cmd, wipe=None, tries=3):
    """Run ``cmd``; retry when a signal kills it.

    This host crashes native code at random: ``import torch`` alone dies about
    1 time in 7. A signal death is never a result under test, so it gets a rerun
    in a clean run dir (``wipe``). A Python exit code is returned as is.
    """
    for attempt in range(tries):
        run = subprocess.run(cmd, cwd=TRAIN.parent, capture_output=True, text=True)
        if run.returncode >= 0 or attempt == tries - 1:
            return run
        if wipe is not None:
            shutil.rmtree(wipe, ignore_errors=True)


def run_sft(args, wipe=None):
    return run_child([sys.executable, str(TRAIN / "sft.py"), *args], wipe)


def run_until_crash(args, wipe):
    code = CRASH_RUNNER.format(train=str(TRAIN), half=HALF, code=CRASH, argv=args)
    return run_child([sys.executable, "-c", code], wipe)


def log_events(out: Path, event: str):
    rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    return [r for r in rows if r["event"] == event]


@pytest.fixture(scope="module",
                params=[("torch", "9.0", "1e-3"), ("gemm", "9.0", "1e-3"),
                        ("gemm", "-1.0", "1e-3"), ("gemm", "9.0", "2e-1")],
                ids=["torch-gate-open", "gemm-gate-open", "gemm-gate-shut", "gemm-hot"])
def pair(request, tok, tmp_path_factory):
    """One uninterrupted run and one crashed-then-resumed run of the same steps."""
    matmul, forget, lr = request.param
    root = tmp_path_factory.mktemp("resume")
    init, pre = build_fixture(root, tok)
    full, cut = root / "full", root / "cut"
    ran = run_sft(sft_args(root, init, pre, full, 2 * HALF, matmul, forget, lr=lr), full)
    assert ran.returncode == 0, ran.stdout[-3000:] + ran.stderr[-3000:]

    args = sft_args(root, init, pre, cut, 2 * HALF, matmul, forget, lr=lr)
    crashed = run_until_crash(args, cut)
    assert crashed.returncode == CRASH, crashed.stdout[-3000:] + crashed.stderr[-3000:]
    mid = torch.load(cut / "ckpt.pt", map_location="cpu")
    assert mid["step"] == HALF
    assert not (cut / "model.pt").exists(), "the crash must come before the final save"

    resumed = run_sft([*args, "--resume"])
    assert resumed.returncode == 0, resumed.stdout[-3000:] + resumed.stderr[-3000:]
    assert f"resumed {cut / 'ckpt.pt'} at step {HALF}" in resumed.stdout
    return {"full": full, "cut": cut, "forget": forget, "lr": lr,
            "peak_at_stop": mid["lr_peak"]}


def final_ckpt(out: Path):
    return torch.load(out / "ckpt.pt", map_location="cpu")


def test_resume_matches_an_uninterrupted_run(pair):
    """Acceptance 2: final loss and every parameter match within 1e-6."""
    full, cut = pair["full"], pair["cut"]
    last_full = log_events(full, "train")[-1]
    last_cut = log_events(cut, "train")[-1]
    assert last_full["step"] == last_cut["step"] == 2 * HALF
    assert last_cut["loss_last"] == pytest.approx(last_full["loss_last"], abs=1e-6)

    a = torch.load(full / "model.pt", map_location="cpu")["state_dict"]
    b = torch.load(cut / "model.pt", map_location="cpu")["state_dict"]
    assert a.keys() == b.keys()
    for name in a:
        assert torch.allclose(a[name], b[name], rtol=0, atol=1e-6), name
    assert json.loads((cut / "summary.json").read_text())["steps"] == 2 * HALF


def test_resume_restores_the_optimizer_state(pair):
    """Acceptance 3: a lost Adam moment or step count shows in the final state."""
    a, b = final_ckpt(pair["full"])["opt"], final_ckpt(pair["cut"])["opt"]
    assert b["t"] == a["t"] == 2 * HALF
    for key in ("m", "v"):
        for x, y in zip(a[key], b[key]):
            assert torch.allclose(x, y, rtol=0, atol=1e-6)
    assert any(float(x.abs().max()) > 0 for x in b["v"])


def test_resume_restores_the_lr_schedule_step(pair):
    """Acceptance 3: steps after the stop log the learning rate of the full run."""
    full = {r["step"]: r["lr"] for r in log_events(pair["full"], "train")}
    cut = {r["step"]: r["lr"] for r in log_events(pair["cut"], "train")}
    for step in range(HALF + 1, 2 * HALF + 1):
        assert cut[step] == pytest.approx(full[step], rel=1e-9), step
    peak = pair["peak_at_stop"]
    want = sft.cosine_lr(HALF, 2 * HALF, peak, 1e-4, 2)
    restart = sft.cosine_lr(0, 2 * HALF, peak, 1e-4, 2)
    assert cut[HALF + 1] == pytest.approx(want, rel=1e-9)
    assert want != pytest.approx(restart, rel=1e-3), "a restarted schedule would differ"
    cut_ck, full_ck = final_ckpt(pair["cut"]), final_ckpt(pair["full"])
    assert cut_ck["lr_reduced"] is full_ck["lr_reduced"]
    assert cut_ck["lr_peak"] == full_ck["lr_peak"]
    if pair["forget"] == "-1.0":
        assert pair["peak_at_stop"] == 1e-4, "the reduced peak must be what the stop saved"


def test_resume_restores_the_data_rng(pair):
    """Acceptance 3: every order resumes mid-stream, with identical generator state."""
    a, b = final_ckpt(pair["full"])["orders"], final_ckpt(pair["cut"])["orders"]
    assert a.keys() == b.keys()
    assert [n for n in a if a[n] is not None] == ["chat", "pre", "distill"]
    for name in ("chat", "pre", "distill"):
        assert a[name]["i"] == b[name]["i"], name
        assert a[name]["rng"] == b[name]["rng"], name
        assert torch.equal(a[name]["order"], b[name]["order"]), name


def test_resume_restores_best_val_and_rise_tracking(pair):
    """Acceptance 3: best loss, best step, and the rise counter match the full run."""
    a, b = final_ckpt(pair["full"])["track"], final_ckpt(pair["cut"])["track"]
    assert a.keys() == b.keys()
    for key in a:
        assert b[key] == pytest.approx(a[key], abs=1e-6), key
    if pair["lr"] == "2e-1":
        # One rise comes before the stop and one after, so a lost count shows.
        assert b["rises"] == 2 and b["best_step"] == HALF + 1, b
    sa = json.loads((pair["full"] / "summary.json").read_text())
    sb = json.loads((pair["cut"] / "summary.json").read_text())
    assert sb["best_step"] == sa["best_step"]
    assert sb["best_distill_nats"] == pytest.approx(sa["best_distill_nats"], abs=1e-4)
    assert sb["pretrain_val_base"] == sa["pretrain_val_base"], "baseline must not be re-measured"
    assert sb["distill_val_base"] == sa["distill_val_base"]


def test_epoch_order_state_survives_a_checkpoint_round_trip(tmp_path):
    """The restored stream continues across an epoch boundary, not from the seed."""
    live = sft.EpochOrder(7, seed=11)
    live.take(5)
    torch.save(live.state_dict(), tmp_path / "o.pt")
    want = live.take(12)

    other = sft.EpochOrder(7, seed=999)
    other.load_state_dict(torch.load(tmp_path / "o.pt", map_location="cpu"))
    assert other.take(12) == want

    fresh = sft.EpochOrder(7, seed=11)
    fresh.take(5)
    assert fresh.take(12) == want, "determinism baseline"
    unrestored = sft.EpochOrder(7, seed=999)
    assert unrestored.take(12) != want


def test_distill_track_resumes_the_rise_count_and_the_stop_point():
    """Rises counted before the stop still count after it, so the stop fires on time."""
    series = [3.0, 2.5, 2.7, 2.2, 2.4, 2.6]
    full = sft.DistillTrack()
    stop_full = None
    for step, nats in enumerate(series, 1):
        full.update(nats, step, gate_open=True)
        if stop_full is None and full.rises >= 3:
            stop_full = step

    head = sft.DistillTrack()
    for step, nats in enumerate(series[:3], 1):
        head.update(nats, step, gate_open=True)
    tail = sft.DistillTrack()
    tail.load_state_dict(head.state_dict())
    stop_tail = None
    for step, nats in enumerate(series[3:], 4):
        tail.update(nats, step, gate_open=True)
        if stop_tail is None and tail.rises >= 3:
            stop_tail = step
    assert stop_full == stop_tail == 6
    assert tail.state_dict() == full.state_dict()
    assert (tail.best, tail.best_step) == (2.2, 4)


def test_distill_track_ignores_a_best_while_the_forgetting_gate_is_shut():
    track = sft.DistillTrack()
    assert track.update(2.0, 1, gate_open=True)
    assert not track.update(1.0, 2, gate_open=False)
    assert (track.best, track.best_step, track.prev) == (2.0, 1, 1.0)


def test_sft_without_resume_refuses_an_existing_run_dir(tok, tmp_path):
    """Acceptance 4: a second launch exits and leaves the first run untouched."""
    init, pre = build_fixture(tmp_path, tok)
    out = tmp_path / "out"
    args = sft_args(tmp_path, init, pre, out, HALF, "torch", "9.0", distill=False)
    assert run_sft(args, out).returncode == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    again = run_sft(args)
    assert again.returncode != 0
    assert "--resume" in again.stdout + again.stderr
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before

    (out / "log.jsonl").unlink()
    ckpt_only = run_sft(args)
    assert ckpt_only.returncode != 0 and "--resume" in ckpt_only.stdout + ckpt_only.stderr


def test_resume_refuses_a_log_without_a_checkpoint_and_a_changed_schedule(tok, tmp_path):
    init, pre = build_fixture(tmp_path, tok)
    out = tmp_path / "out"
    args = sft_args(tmp_path, init, pre, out, HALF, "torch", "9.0", distill=False)
    assert run_sft(args, out).returncode == 0

    longer = sft_args(tmp_path, init, pre, out, 2 * HALF, "torch", "9.0", distill=False)
    r = run_sft([*longer, "--resume"])
    assert r.returncode != 0 and "schedule must match" in r.stdout + r.stderr

    (out / "ckpt.pt").unlink()
    r = run_sft([*args, "--resume"])
    assert r.returncode != 0 and "nothing to resume" in r.stdout + r.stderr


def test_resume_on_a_fresh_dir_starts_a_new_run(tok, tmp_path):
    init, pre = build_fixture(tmp_path, tok)
    out = tmp_path / "out"
    args = sft_args(tmp_path, init, pre, out, HALF, "torch", "9.0", distill=False)
    r = run_sft([*args, "--resume"], out)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert log_events(out, "config")[0]["start_step"] == 0


def test_resume_from_a_checkpoint_written_before_this_feature(tok, tmp_path):
    """A ckpt.pt without the new keys still loads and replays the data order."""
    init, pre = build_fixture(tmp_path, tok)
    full, cut = tmp_path / "full", tmp_path / "cut"
    assert run_sft(sft_args(tmp_path, init, pre, full, 2 * HALF, "torch", "9.0",
                            distill=False), full).returncode == 0
    args = sft_args(tmp_path, init, pre, cut, 2 * HALF, "torch", "9.0", distill=False)
    assert run_until_crash(args, cut).returncode == CRASH
    ck = torch.load(cut / "ckpt.pt", map_location="cpu")
    old = {k: ck[k] for k in ("step", "config", "state_dict", "opt", "lr_peak",
                              "lr_reduced", "pretrain_val_base")}
    torch.save(old, cut / "ckpt.pt")

    r = run_sft([*args, "--resume"])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    a = torch.load(full / "model.pt", map_location="cpu")["state_dict"]
    b = torch.load(cut / "model.pt", map_location="cpu")["state_dict"]
    for name in a:
        assert torch.allclose(a[name], b[name], rtol=0, atol=1e-6), name
