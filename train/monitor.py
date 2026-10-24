"""Process CPU cores, system load, and GPU percent for a training window.

GPU counters come from the amdgpu sysfs files once per second, following
probe/worker.py::GpuSampler. sysfs counts the whole device, not one process.
"""
import threading
import time
from pathlib import Path

import psutil

PROC = psutil.Process()
AMD_VENDOR_ID = "0x1002"


class GpuSampler:
    def __init__(self, interval: float = 1.0, root: Path = Path("/sys/class/drm")):
        self.interval = interval
        self.dev = self._find_device(root)
        self.utils, self.mems = [], []
        self._cursor = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _find_device(root: Path):
        """The AMD card with the most VRAM, or None when sysfs has no counters."""
        best, best_vram = None, -1
        for dev in root.glob("card[0-9]*/device"):
            try:
                if (dev / "vendor").read_text().strip() != AMD_VENDOR_ID:
                    continue
                vram = int((dev / "mem_info_vram_total").read_text())
                (dev / "gpu_busy_percent").read_text()
            except (OSError, ValueError):
                continue
            if vram > best_vram:
                best, best_vram = dev, vram
        return best

    def _sample(self):
        try:
            util = float((self.dev / "gpu_busy_percent").read_text())
            mem = float((self.dev / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            return
        with self._lock:
            self.utils.append(util)
            self.mems.append(mem)

    def _read(self):
        while not self._stop.wait(self.interval):
            self._sample()

    @property
    def running(self) -> bool:
        return self._thread is not None

    def start(self):
        if self.dev is None:
            return
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            self._thread = None

    def window(self):
        """Average busy percent and peak VRAM MB since the last call."""
        with self._lock:
            utils = self.utils[self._cursor:]
            mems = self.mems[self._cursor:]
            self._cursor = len(self.utils)
        if not utils:
            return None, None
        return round(sum(utils) / len(utils), 1), round(max(mems) / 1e6, 1)


class Window:
    """Wall time and process CPU cores between two marks."""

    def __init__(self):
        self.mark()

    def mark(self):
        self.t0 = time.perf_counter()
        c = PROC.cpu_times()
        self.cpu0 = c.user + c.system
        psutil.cpu_percent(None)

    def read(self):
        wall = time.perf_counter() - self.t0
        c = PROC.cpu_times()
        cores = (c.user + c.system - self.cpu0) / wall if wall > 0 else 0.0
        return wall, round(cores, 2), psutil.cpu_percent(None)


def rss_mb():
    return round(PROC.memory_info().rss / 1e6, 1)
