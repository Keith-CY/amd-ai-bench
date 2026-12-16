"""Read kernel counters when available. Do not alter power or cooling."""

import datetime
import json
import re
import threading
from contextlib import contextmanager
from pathlib import Path


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def counters():
    sources = {}
    for card in Path("/sys/class/drm").glob("card[0-9]*"):
        root = card / "device"
        if not re.fullmatch(r"card\d+", card.name) or read(root / "vendor") != "0x1002":
            continue
        for name in ["mem_info_vram_used", "mem_info_gtt_used", "gpu_busy_percent", "mem_busy_percent"]:
            if (root / name).is_file():
                sources[card.name + "_" + name] = root / name
    for chip in Path("/sys/class/hwmon").glob("hwmon*"):
        kind = read(chip / "name")
        if kind not in ("amdgpu", "k10temp", "zenpower"):
            continue
        for p in chip.iterdir():
            if re.fullmatch(r"temp\d+_input|power\d+_(?:average|input)|freq\d+_input", p.name):
                unit = {"temp": "mC", "power": "uW", "freq": "Hz"}[re.match(r"[a-z]+", p.name)[0]]
                sources["_".join([kind, chip.name, p.name, unit])] = p
    return sources


@contextmanager
def record(result, info):
    stop = threading.Event()
    stats = info["telemetry"] = {"interval_seconds": 5, "samples": 0}

    def loop():
        try:
            fields = counters()
            stats["keys"] = sorted(fields)
            with (result / "telemetry.jsonl").open("w") as f:
                while True:
                    row = {"time": datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")}
                    for k, p in fields.items():
                        v = read(p)
                        if v and re.fullmatch(r"-?\d+", v):
                            row[k] = int(v)
                    print(json.dumps(row), file=f, flush=True)
                    stats["samples"] += 1
                    if stop.wait(5):
                        break
        except Exception as e:
            stats["sampling_error"] = type(e).__name__

    worker = threading.Thread(target=loop, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=8)
