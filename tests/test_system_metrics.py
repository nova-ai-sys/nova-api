"""Host metrics: one unreadable counter must not hide the rest (Apple Silicon)."""

from __future__ import annotations

import pytest

from api import system_metrics as sm

pytestmark = pytest.mark.asyncio

IOREG = '''+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X, id 0x1, registered, matched, active>
    {
      "model" = "Apple M6"
      "PerformanceStatistics" = {"In use system memory"=2147483648,"Device Utilization %"=37,"Alloc system memory"=4000000000}
    }
'''


async def test_a_failing_clock_speed_does_not_hide_cpu_and_memory(monkeypatch):
    def broken():
        raise SystemError("<built-in function cpu_freq> returned a result with an exception set")

    monkeypatch.setattr(sm.psutil, "cpu_freq", broken)
    data = await sm.collect_metrics()
    assert data["available"] is True
    assert data["error"] is None
    assert data["cpu"]["frequency_mhz"] is None
    assert data["memory"]["total_bytes"] > 0


async def test_one_failing_reading_costs_only_that_reading(monkeypatch):
    def broken():
        raise RuntimeError("no swap here")

    monkeypatch.setattr(sm, "_read_swap", broken)
    data = await sm.collect_metrics()
    assert data["available"] is True
    assert data["swap"] is None
    assert "swap" in data["error"]
    assert data["cpu"] is not None and data["memory"] is not None


async def test_mac_gpu_is_read_from_ioreg():
    (gpu,) = sm._parse_ioreg(IOREG)
    assert gpu["name"] == "Apple M6"
    assert gpu["utilization_percent"] == 37.0
    assert gpu["memory_used_bytes"] == 2147483648
    assert gpu["memory_total_bytes"] == sm.psutil.virtual_memory().total
    assert gpu["temperature_celsius"] is None and gpu["power_watts"] is None


async def test_ioreg_without_a_gpu_gives_nothing():
    assert sm._parse_ioreg("") == []
    assert sm._parse_ioreg('+-o Something  <class X>\n    {\n      "model" = "x"\n    }\n') == []


async def test_mac_shows_the_data_volume_as_the_disk(monkeypatch):
    from collections import namedtuple

    Part = namedtuple("Part", "device mountpoint fstype opts")
    Usage = namedtuple("Usage", "total used free percent")
    parts = [
        Part("/dev/disk3s1s1", "/", "apfs", "ro,local,rootfs"),
        Part("/dev/disk3s6", "/System/Volumes/VM", "apfs", "rw,local"),
        Part("/dev/disk3s5", "/System/Volumes/Data", "apfs", "rw,local"),
        Part("/dev/disk3s3", "/Volumes/Recovery", "apfs", "rw,local"),
        Part("/dev/disk4s1", "/Volumes/Installer", "hfs", "ro,local"),
        Part("/dev/disk5s1", "/Volumes/Backup", "apfs", "rw,local"),
    ]
    monkeypatch.setattr(sm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sm.psutil, "disk_partitions", lambda all=False: parts)
    monkeypatch.setattr(sm.psutil, "disk_usage", lambda path: Usage(1000, 146, 854, 14.6))
    disks = sm._read_disks("/Users/someone/.ollama/models")
    assert [d["mountpoint"] for d in disks] == ["/", "/Volumes/Backup"]
    assert disks[0]["device"] == "/dev/disk3s5"
    assert disks[0]["holds_models"] is True and disks[1]["holds_models"] is False
