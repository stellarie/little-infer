"""Each platform dispatch in data/ picks the Windows code on win32 and the Linux code elsewhere.

Every test patches ``sys.platform``, so it runs on any host.
"""
import importlib
import subprocess
import sys
import types

import pytest

import common
import distill_momo_launch as launch


def fake_resource(maxrss_kib):
    def getrusage(who):
        return types.SimpleNamespace(ru_maxrss=maxrss_kib)

    return types.SimpleNamespace(RUSAGE_SELF=0, getrusage=getrusage)


def fake_process(rss, peak_wset):
    class Process:
        def memory_info(self):
            return types.SimpleNamespace(rss=rss, peak_wset=peak_wset)

    return Process


def test_peak_rss_on_windows_reads_the_peak_working_set_not_resource(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "resource", fake_resource(1))
    monkeypatch.setattr(common.psutil, "Process", fake_process(2**20, 7 * 2**20))
    assert common.peak_rss_mb() == 7.0


def test_peak_rss_on_windows_falls_back_to_rss_without_peak_wset(monkeypatch):
    class Process:
        def memory_info(self):
            return types.SimpleNamespace(rss=3 * 2**20)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(common.psutil, "Process", Process)
    assert common.peak_rss_mb() == 3.0


def test_peak_rss_on_linux_converts_ru_maxrss_from_kib(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "resource", fake_resource(2048))
    monkeypatch.setattr(common.psutil, "Process", fake_process(2**20, 9 * 2**20))
    assert common.peak_rss_mb() == 2.0


def test_common_imports_without_the_resource_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.delitem(sys.modules, "common")
    assert importlib.import_module("common").peak_rss_mb() >= 0


PRINTED = r'C:\momo\llama-server.exe --model "C:\momo\m.gguf" --port 8091' + "\n"


def run_printing(output, calls):
    def run(argv, **kw):
        calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0, stdout=output)

    return run


def test_show_command_on_windows_keeps_backslashes_and_calls_git_bash(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(launch.subprocess, "run", run_printing(PRINTED, calls))
    got = launch.show_command(tmp_path)
    assert got == [r"C:\momo\llama-server.exe", "--model", r"C:\momo\m.gguf", "--port", "8091"]
    argv, kw = calls[0]
    assert argv[1] == "-lc" and "start-momo.sh --show" in argv[2]
    assert kw["cwd"] == tmp_path and kw["env"]["CHERE_INVOKING"] == "1"


def test_show_command_on_linux_splits_like_a_shell(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(launch.subprocess, "run",
                        run_printing("/opt/momo/llama-server --model 'a b.gguf'\n", calls))
    assert launch.show_command(tmp_path) == ["/opt/momo/llama-server", "--model", "a b.gguf"]
    assert calls[0][0] == ["bash", "start-momo.sh", "--show"]


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_show_command_rejects_an_empty_print(monkeypatch, tmp_path, platform):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(launch.subprocess, "run", run_printing("\n", []))
    with pytest.raises(SystemExit, match="printed nothing"):
        launch.show_command(tmp_path)
