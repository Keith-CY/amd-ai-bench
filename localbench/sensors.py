"""Device counters as a time series, one provider per vendor. Read-only; changes no power setting.

Every provider returns {name_with_unit: number}. Counters from different providers describe
different things (an AMD APU reports package power, nvidia-smi reports board power), so they
are never summed or compared across vendors. Outlet power is not available from any of them.
"""

import json
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

UNITS = {"temp": "mC", "power": "uW", "freq": "Hz"}
NVIDIA_FIELDS = {
    "memory.used": ("memory_used_bytes", 2**20),
    "utilization.gpu": ("gpu_busy_percent", 1),
    "power.draw": ("board_power_uW", 10**6),
    "temperature.gpu": ("temp_mC", 1000),
}


def _int(path):
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if re.fullmatch(r"-?\d+", text) else None


def amd_sources():
    sources = {}
    for card in Path("/sys/class/drm").glob("card[0-9]*"):
        root = card / "device"
        try:
            vendor = (root / "vendor").read_text().strip()
        except OSError:
            continue
        if not re.fullmatch(r"card\d+", card.name) or vendor != "0x1002":
            continue
        for name, key in (("mem_info_vram_used", "vram_used_bytes"), ("mem_info_gtt_used", "gtt_used_bytes"), ("gpu_busy_percent", "gpu_busy_percent")):
            if (root / name).is_file():
                sources[f"{card.name}_{key}"] = root / name
    for chip in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            kind = (chip / "name").read_text().strip()
        except OSError:
            continue
        if kind not in ("amdgpu", "k10temp", "zenpower"):
            continue
        for p in chip.iterdir():
            m = re.fullmatch(r"(temp|power|freq)\d+_(?:average|input)", p.name)
            if m:
                sources[f"{kind}_{p.name}_{UNITS[m[1]]}"] = p
    return sources


def amd_sample(sources):
    row = {}
    for key, path in sources.items():
        value = _int(path)
        if value is not None:
            row[key] = value
    return row


def parse_nvidia(text):
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    row = {}
    for index, line in enumerate(l for l in text.splitlines() if l.strip()):
        for (field, (key, scale)), cell in zip(NVIDIA_FIELDS.items(), line.split(",")):
            try:
                row[f"gpu{index}_{key}"] = round(float(cell.strip()) * scale)
            except ValueError:
                pass  # "[N/A]" stays absent rather than becoming zero
    return row


def nvidia_sample(_=None):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        done = subprocess.run([exe, "--query-gpu=" + ",".join(NVIDIA_FIELDS), "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_nvidia(done.stdout) if done.returncode == 0 else {}


def host_sample():
    row = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            m = re.match(r"(MemAvailable|Cached|SwapFree):\s+(\d+) kB", line)
            if m:
                row[m[1] + "_bytes"] = int(m[2]) * 1024
    except OSError:
        pass
    return row


PROVIDERS = {"amd-sysfs": (amd_sources, amd_sample), "nvidia-smi": (lambda: None, nvidia_sample), "none": (lambda: None, lambda _: {})}


@contextmanager
def record(path, provider, interval=1.0, clock=time.perf_counter):
    """Append one JSON line per interval to `path`; `t` is seconds since recording began."""
    prepare, sample = PROVIDERS[provider]
    stop, stats = threading.Event(), {"provider": provider, "interval_seconds": interval, "samples": 0}

    def loop():
        state, origin = prepare(), clock()
        with open(path, "w") as f:
            while True:
                row = {"t": round(clock() - origin, 3), **host_sample(), **sample(state)}
                f.write(json.dumps(row) + "\n")
                f.flush()
                stats["samples"] += 1
                if stop.wait(interval):
                    return

    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    try:
        yield stats
    finally:
        stop.set()
        worker.join(timeout=interval + 15)
