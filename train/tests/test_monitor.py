"""SysfsGpuSampler reads amdgpu sysfs counters and picks the card with the most VRAM."""
import time

from monitor import SysfsGpuSampler


def card(root, name, vendor, vram, busy, used):
    dev = root / name / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text(vendor + "\n")
    (dev / "mem_info_vram_total").write_text(f"{vram}\n")
    (dev / "gpu_busy_percent").write_text(f"{busy}\n")
    (dev / "mem_info_vram_used").write_text(f"{used}\n")
    return dev


def test_sampler_picks_the_largest_amd_card_and_reports_its_window(tmp_path):
    card(tmp_path, "card0", "0x1002", 512 * 2**20, 3, 1_000_000)
    card(tmp_path, "card1", "0x1002", 8 * 2**30, 40, 3_000_000)
    card(tmp_path, "card2", "0x10de", 24 * 2**30, 99, 9_000_000)
    gpu = SysfsGpuSampler(interval=0.05, root=tmp_path)
    assert gpu.dev.parent.name == "card1"
    gpu.start()
    assert gpu.running
    deadline = time.time() + 5
    while time.time() < deadline and len(gpu.utils) < 3:
        time.sleep(0.02)
    gpu.stop()
    assert not gpu.running
    pct, mb = gpu.window()
    assert pct == 40.0 and mb == 3.0
    assert gpu.window() == (None, None)


def test_sampler_without_an_amd_card_reports_none(tmp_path):
    card(tmp_path, "card0", "0x10de", 24 * 2**30, 99, 9_000_000)
    gpu = SysfsGpuSampler(interval=0.05, root=tmp_path)
    gpu.start()
    gpu.stop()
    assert gpu.dev is None and not gpu.running
    assert gpu.window() == (None, None)
