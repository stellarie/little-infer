"""Windows compatibility tests for probe/worker.py and probe/bench.py."""
import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench  # noqa: E402
import worker  # noqa: E402


def test_worker_imports_without_resource_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.delitem(sys.modules, "worker", raising=False)
    mod = importlib.import_module("worker")
    assert mod.peak_ram_mb() >= 0


def test_peak_ram_mb_windows_uses_psutil(monkeypatch):
    class FakeProc:
        def memory_info(self):
            return types.SimpleNamespace(rss=2 * 2**20, peak_wset=8 * 2**20)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(worker.psutil, "Process", FakeProc)
    assert worker.peak_ram_mb() == 8.0


def test_peak_ram_mb_linux_divides_by_1024(monkeypatch):
    fake_res = types.SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda who: types.SimpleNamespace(ru_maxrss=2048),
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "resource", fake_res)
    assert worker.peak_ram_mb() == 2.0


def test_crash_site_matches_posix_and_windows_paths():
    posix_err = '  File "/tmp/probe/worker.py", line 42 in run_torch\nSegmentation fault'
    win_err = r'  File "E:\projects\little-infer\probe\worker.py", line 99 in main' + "\n"
    assert bench.crash_site(posix_err, -11) == ("run_torch (worker.py:42)", "segmentation fault, exit code -11")
    assert bench.crash_site(win_err, 1) == ("main (worker.py:99)", "exit, exit code 1")
