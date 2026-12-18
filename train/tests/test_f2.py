"""Unit tests for the run F2 planner: mix, LR schedule, step plan, init load.

No training step runs here, so the tests are cheap and need no GPU.
"""
import numpy as np
import pytest
import torch

import f2
from model import Config, Decoder


def test_mix_takes_twelve_curriculum_and_eight_wiki_chunks_per_step():
    sampler = f2.MixSampler(cur_chunks=1000, wiki_chunks=800, seed=7)
    cur_ids, wiki_ids = sampler.indexes(3)
    assert len(cur_ids) == f2.CUR_STREAMS == 12
    assert len(wiki_ids) == f2.WIKI_STREAMS == 8


def test_wiki_stream_is_consumed_exactly_once():
    sampler = f2.MixSampler(cur_chunks=1200, wiki_chunks=800, seed=7)
    assert sampler.steps == 100
    seen = np.concatenate([sampler.indexes(i)[1] for i in range(sampler.steps)])
    assert sorted(seen.tolist()) == list(range(800))


def test_steps_are_bounded_by_the_curriculum_stream():
    assert f2.steps_for_pass(wiki_chunks=800, cur_chunks=1200) == 100
    assert f2.steps_for_pass(wiki_chunks=80_000, cur_chunks=1200) == 100
    with pytest.raises(IndexError):
        f2.MixSampler(cur_chunks=1200, wiki_chunks=800).indexes(100)


def test_lr_warms_up_then_holds_then_decays():
    peak = 3e-4
    assert f2.lr_at(0, 1000, peak) == pytest.approx(peak / 200)
    assert f2.lr_at(199, 1000, peak) == pytest.approx(peak)
    assert f2.lr_at(200, 1000, peak) == pytest.approx(peak)
    assert f2.lr_at(800, 1000, peak) == pytest.approx(peak)
    assert f2.lr_at(900, 1000, peak) == pytest.approx(peak * 0.5)
    assert f2.lr_at(999, 1000, peak) == pytest.approx(peak / 200)


def test_plan_stops_at_one_wiki_pass():
    p = f2.plan(wiki_chunks=98_718, cur_chunks=1_209_536, max_hours=5,
                tok_s=11222, steps=0)
    assert p["steps"] == p["steps_by_pass"] == 12_339
    assert p["wiki_tokens"] == 12_339 * f2.WIKI_STREAMS * f2.CTX
    assert p["curriculum_tokens"] == 12_339 * f2.CUR_STREAMS * f2.CTX
    assert p["planned_hours_at_rate"] == pytest.approx(3.13)


def test_plan_takes_the_hour_cap_when_it_is_shorter():
    p = f2.plan(wiki_chunks=1_000_000, cur_chunks=1_000_000, max_hours=1,
                tok_s=10240, steps=0)
    assert f2.steps_for_hours(1, 10240) == 3600
    assert p["steps"] == 3600


def test_plan_rejects_a_run_longer_than_one_pass():
    with pytest.raises(SystemExit):
        f2.plan(wiki_chunks=800, cur_chunks=1200, max_hours=5, tok_s=11222, steps=101)


def test_load_init_copies_the_weights(tmp_path):
    src, dst = Decoder(Config()), Decoder(Config())
    path = tmp_path / "model.pt"
    torch.save({"step": 123, "config": Config().dict(), "state_dict": src.state_dict()}, path)
    assert f2.load_init(dst, path) == 123
    for a, b in zip(src.parameters(), dst.parameters()):
        assert torch.equal(a, b)


def test_load_init_rejects_a_different_config(tmp_path):
    path = tmp_path / "model.pt"
    cfg = Config().dict()
    cfg["hidden"] = 128
    torch.save({"step": 1, "config": cfg, "state_dict": Decoder(Config()).state_dict()}, path)
    with pytest.raises(SystemExit):
        f2.load_init(Decoder(Config()), path)


def test_breaks_fire_after_the_work_interval():
    ticks = iter([0.0, 10.0, 55.0])
    b = f2.Breaks(55, 300, clock=lambda: next(ticks, 60.0), sleep=lambda s: None)
    assert not b.due()
    assert b.due()


def test_breaks_sleep_then_restart_the_clock():
    slept, now = [], [0.0]
    b = f2.Breaks(55, 300, clock=lambda: now[0], sleep=slept.append)
    now[0] = 55.0
    assert b.due()
    b.take()
    assert slept == [300]
    assert b.taken == 1
    assert not b.due()          # the rest does not count as work
    now[0] = 110.0
    assert b.due()


def test_breaks_are_disabled_at_zero():
    b = f2.Breaks(0, 300, clock=lambda: 1e9, sleep=lambda s: pytest.fail("slept"))
    assert not b.due()


def test_save_atomic_and_cpu_state_shared_from_common(tmp_path):
    import common
    import sft
    import train as tr
    assert f2.save_atomic is common.save_atomic
    assert sft.save_atomic is common.save_atomic
    assert tr.save_atomic is common.save_atomic
    assert f2.cpu_state is common.cpu_state
    assert sft.cpu_state is common.cpu_state
    assert tr.cpu_state is common.cpu_state
    path = tmp_path / "ckpt.pt"
    common.save_atomic({"x": 1}, path)
    assert path.exists() and not path.with_suffix(".pt.tmp").exists()
    assert torch.load(path, map_location="cpu") == {"x": 1}
