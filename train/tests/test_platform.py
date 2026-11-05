"""Each platform dispatch picks the Windows code on win32 and the Linux code elsewhere.

Every test patches ``sys.platform``, so it runs on any host. The Windows
branch must not fall back to the Linux behavior, and the reverse.
"""
import ctypes
import io
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

import engine
import gemm_autograd
import gemm_cost
import monitor

TRAIN = Path(__file__).resolve().parents[1]


def fake_directml(count):
    module = types.ModuleType("torch_directml")
    module.DEVICE = object()
    module.device_count = lambda: count
    module.device = lambda: module.DEVICE
    return module


def test_gpu_device_on_windows_returns_the_directml_device(monkeypatch):
    fake = fake_directml(1)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "torch_directml", fake)
    assert engine.get_device("gpu") is fake.DEVICE


def test_gpu_device_on_windows_without_the_package_names_it_and_suggests_cpu(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "torch_directml", None)
    with pytest.raises(RuntimeError) as err:
        engine.get_device("gpu")
    assert "torch-directml" in str(err.value)
    assert "--device cpu" in str(err.value)


def test_gpu_device_on_windows_without_a_directml_device_suggests_cpu(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "torch_directml", fake_directml(0))
    with pytest.raises(RuntimeError, match="no DirectML device") as err:
        engine.get_device("gpu")
    assert "--device cpu" in str(err.value)


def test_gpu_device_on_windows_ignores_a_visible_cuda_device(monkeypatch):
    fake = fake_directml(1)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "torch_directml", fake)
    monkeypatch.setattr(engine.torch.cuda, "is_available", lambda: True)
    assert engine.get_device("gpu") is fake.DEVICE


def test_cpu_device_does_not_load_torch_directml():
    code = ("import sys; sys.path.insert(0, %r); import engine; "
            "engine.get_device('cpu'); "
            "sys.exit(int('torch_directml' in sys.modules))" % str(TRAIN))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_gpu_device_on_linux_uses_cuda_when_visible(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(engine.torch.cuda, "is_available", lambda: True)
    assert engine.get_device("gpu").type == "cuda"


def test_gpu_device_on_linux_without_a_rocm_gpu_keeps_its_message(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(engine.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="needs a visible ROCm GPU"):
        engine.get_device("gpu")


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_cpu_device_is_the_same_on_every_platform(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    assert engine.get_device("cpu").type == "cpu"


def test_gpu_sampler_is_typeperf_on_windows_and_sysfs_elsewhere(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert type(monitor.make_gpu_sampler()) is monitor.TypeperfGpuSampler
    monkeypatch.setattr(sys, "platform", "linux")
    assert type(monitor.make_gpu_sampler()) is monitor.SysfsGpuSampler


BS = chr(92)
ENGINE = BS.join(["", "", "HOST", "GPU Engine(pid_1_luid_0_phys_0_eng_%d_engtype_%s)", "Utilization Percentage"])
MEMORY = BS.join(["", "", "HOST", "GPU Process Memory(pid_1_luid_0_phys_0)", "Dedicated Usage"])
CSV_HEADER = ",".join(
    f'"{name}"' for name in
    ["(PDH-CSV 4.0)", ENGINE % (0, "3D"), ENGINE % (1, "Compute"), MEMORY]) + chr(10)


class FakePopen:
    """A typeperf process that prints a fixed CSV, then ends."""

    def __init__(self, argv, **kw):
        self.argv = argv
        self.stdout = io.StringIO(
            CSV_HEADER
            + '"10/31/2026 10:00:00.000","10.0","30.0","2000000.0"\n'
            + '"10/31/2026 10:00:01.000","20.0","50.0","6000000.0"\n')
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def test_typeperf_sampler_starts_typeperf_and_reports_the_busiest_engine(monkeypatch):
    started = []

    def popen(argv, **kw):
        started.append(FakePopen(argv, **kw))
        return started[-1]

    monkeypatch.setattr(monitor.subprocess, "Popen", popen)
    gpu = monitor.TypeperfGpuSampler()
    assert not gpu.running
    gpu.start()
    assert gpu.running
    assert started[0].argv[0] == "typeperf"
    assert any(f"pid_{monitor.PROC.pid}_" in path for path in started[0].argv)
    deadline = time.time() + 5
    while time.time() < deadline and len(gpu.rows) < 2:
        time.sleep(0.02)
    pct, mb = gpu.window()
    assert pct == 40.0 and mb == 6.0
    assert gpu.window() == (None, None)
    gpu.stop()
    assert not gpu.running and started[0].terminated


def test_typeperf_sampler_without_typeperf_reports_none(monkeypatch):
    def missing(*args, **kw):
        raise FileNotFoundError("typeperf")

    monkeypatch.setattr(monitor.subprocess, "Popen", missing)
    gpu = monitor.TypeperfGpuSampler()
    gpu.start()
    assert not gpu.running
    assert gpu.window() == (None, None)


def test_cpu_clock_is_the_cycle_counter_on_windows_and_process_time_elsewhere(monkeypatch):
    class Marker:
        kind = "marker"

    monkeypatch.setattr(gemm_cost, "WinCpuClock", Marker)
    monkeypatch.setattr(sys, "platform", "win32")
    assert type(gemm_cost.cpu_clock()) is Marker
    monkeypatch.setattr(sys, "platform", "linux")
    assert type(gemm_cost.cpu_clock()) is gemm_cost.CpuClock


def test_keep_memory_is_false_on_windows_without_loading_libc(monkeypatch):
    def forbidden(*args, **kw):
        raise AssertionError("keep_memory touched ctypes.CDLL on win32")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", forbidden)
    assert gemm_autograd.keep_memory() is False


def test_keep_memory_on_linux_calls_mallopt_twice(monkeypatch):
    calls = []

    class Libc:
        @staticmethod
        def mallopt(option, value):
            calls.append((option, value))
            return 1

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", lambda name: Libc)
    assert gemm_autograd.keep_memory() is True
    assert calls == [(-4, 0), (-1, 1 << 30)]
