"""Process CPU cores, system load, and GPU percent for a training window.

GPU counters come from `typeperf` once per second, following
probe/worker.py::GpuSampler. The busiest engine type of this process counts.
"""
import csv
import re
import subprocess
import threading
import time

import psutil

PROC = psutil.Process()


class GpuSampler:
    def __init__(self):
        pid = PROC.pid
        self.paths = [
            rf"\GPU Engine(pid_{pid}_*)\Utilization Percentage",
            rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage",
        ]
        self.rows, self.header, self.proc = [], None, None
        self._cursor = 0
        self._lock = threading.Lock()

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["typeperf", *self.paths, "-si", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for row in csv.reader(self.proc.stdout):
                if not row:
                    continue
                with self._lock:
                    if self.header is None:
                        self.header = row
                    else:
                        self.rows.append(row)
        except ValueError:
            pass  # stdout closed by stop()

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc.stdout.close()
            self.proc = None

    def window(self):
        """Average busiest-engine percent and peak dedicated MB since the last call."""
        with self._lock:
            header, rows = self.header, self.rows[self._cursor:]
            self._cursor = len(self.rows)
        if not header or not rows:
            return None, None
        eng, mem = {}, []
        for i, name in enumerate(header):
            if "GPU Engine" in name:
                m = re.search(r"engtype_(.*?)\)", name)
                eng.setdefault(m.group(1) if m else "?", []).append(i)
            elif "GPU Process Memory" in name:
                mem.append(i)
        utils, mems = [], []
        for row in rows:
            try:
                utils.append(max(sum(float(row[i]) for i in idx)
                                 for idx in eng.values()))
                mems.append(sum(float(row[i]) for i in mem))
            except (ValueError, IndexError):
                continue
        if not utils:
            return None, None
        return (round(sum(utils) / len(utils), 1),
                round(max(mems) / 1e6, 1) if mems else None)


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
