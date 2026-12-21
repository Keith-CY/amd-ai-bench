"""Vendor-neutral environment manifest for a benchmark host. Read-only, standard library only.

Prints JSON to stdout. Values that cannot be read are null, never guessed. Host names, serial
numbers, MAC addresses and filesystem UUIDs are not collected.

    python3 -I localbench/run.py env > env.json
"""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCHEMA = "env-manifest/1"
VENDORS = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}


def read(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except OSError:
        return None


def number(path):
    value = read(path)
    return int(value) if value and re.fullmatch(r"-?\d+", value) else None


def run(*args, timeout=20):
    exe = shutil.which(args[0])
    if not exe:
        return None
    try:
        done = subprocess.run([exe, *args[1:]], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def distinct(pattern):
    """Sorted distinct values of one per-CPU sysfs attribute."""
    values = {read(p) for p in Path("/sys/devices/system/cpu").glob(pattern)}
    return sorted(v for v in values if v is not None)


def meminfo():
    rows = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        m = re.match(r"(\w+):\s+(\d+) kB", line)
        if m and m[1] in ("MemTotal", "SwapTotal", "HugePages_Total", "Hugepagesize"):
            rows[m[1] + "_kib"] = int(m[2])
    return rows or None


def cpu():
    info = read("/proc/cpuinfo") or ""
    model = re.search(r"(?m)^model name\s*:\s*(.+)$", info)
    cores = set(re.findall(r"(?m)^physical id\s*:\s*(\d+)\n(?:.*\n)*?core id\s*:\s*(\d+)$", info))
    return {
        "model": model[1].strip() if model else (platform.processor() or None),
        "logical": os.cpu_count(),
        "cores": len(cores) or None,
        "smt": read("/sys/devices/system/cpu/smt/control"),
        "driver": distinct("cpu[0-9]*/cpufreq/scaling_driver"),
        "governor": distinct("cpu[0-9]*/cpufreq/scaling_governor"),
        "energy_performance_preference": distinct("cpu[0-9]*/cpufreq/energy_performance_preference"),
        "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
    }


def cmdline():
    # Keep tuning switches, drop values that identify the installation.
    words = (read("/proc/cmdline") or "").split()
    return [re.sub(r"^(root|resume|BOOT_IMAGE|cryptdevice)=.*", r"\1=<redacted>", w) for w in words] or None


def drm_gpus():
    gpus = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        vendor = read(dev / "vendor")
        driver = dev / "driver"
        name = os.path.basename(os.path.realpath(driver)) if driver.exists() else None
        gpus.append(
            {
                "card": card.name,
                "vendor": VENDORS.get(vendor, vendor),
                "pci_device": read(dev / "device"),
                "driver": name,
                "driver_module_version": read(f"/sys/module/{name}/version") if name else None,
                "vram_total_bytes": number(dev / "mem_info_vram_total"),
                "visible_vram_total_bytes": number(dev / "mem_info_vis_vram_total"),
                "gtt_total_bytes": number(dev / "mem_info_gtt_total"),
                "vram_used_bytes_at_collection": number(dev / "mem_info_vram_used"),
                "busy_percent_at_collection": number(dev / "gpu_busy_percent"),
                "dpm_force_performance_level": read(dev / "power_dpm_force_performance_level"),
            }
        )
    return gpus


def nvidia():
    fields = "name,driver_version,vbios_version,memory.total,memory.used,power.limit,power.default_limit,persistence_mode,compute_mode"
    raw = run("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
    if raw is None:
        return None
    return [dict(zip(fields.split(","), (c.strip() for c in line.split(",")))) for line in raw.splitlines()]


def kfd_targets():
    found = []
    for file in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        for line in (read(file) or "").splitlines():
            if line.startswith("gfx_target_version "):
                found.append(line.split()[-1])
    return sorted(found) or None


def sensors():
    """Which counters exist. Readings belong in the per-run time series, not here."""
    chips = []
    for chip in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        inputs = sorted(
            {re.sub(r"\d+_.*", "", p.name) for p in chip.iterdir() if re.fullmatch(r"(temp|power|freq|fan|in)\d+_input", p.name)}
        )
        chips.append({"name": read(chip / "name"), "kinds": inputs})
    rapl = [
        {"name": read(zone / "name"), "readable_as_this_user": os.access(zone / "energy_uj", os.R_OK)}
        for zone in sorted(Path("/sys/class/powercap").glob("*-rapl:*"))
    ]
    mains = [read(p / "online") for p in Path("/sys/class/power_supply").glob("*") if read(p / "type") == "Mains"]
    return {
        "hwmon": chips,
        "rapl": rapl,
        "ac_online": mains or None,
        "wall_meter": None,  # Fill in by hand: model, accuracy, sample rate. Sensors above are not outlet power.
    }


def storage(path):
    usage = shutil.disk_usage(path)
    line = run("findmnt", "-no", "FSTYPE,SOURCE", "--target", str(path))
    fstype, source = (line.split(None, 1) + [None, None])[:2] if line else (None, None)
    model = None
    block = re.match(r"/dev/(nvme\d+n\d+|sd[a-z]+)", source or "")
    if block:
        model = read(f"/sys/block/{block[1]}/device/model")
    return {"filesystem": fstype, "device_model": model, "total_bytes": usage.total, "free_bytes": usage.free}


def tools():
    first = lambda text: text.splitlines()[0] if text else None
    return {
        "python": platform.python_version(),
        "gcc": first(run("gcc", "--version")),
        "cmake": first(run("cmake", "--version")),
        "vulkaninfo": bool(shutil.which("vulkaninfo")),
        "docker": first(run("docker", "--version")),
        "podman": first(run("podman", "--version")),
        "bwrap": first(run("bwrap", "--version")),
    }


def collect(path):
    release = {}
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        pass
    load = read("/proc/loadavg")
    return {
        "schema": SCHEMA,
        "collected_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "system": {
            "os": release.get("PRETTY_NAME"),
            "kernel": platform.release(),
            "machine": platform.machine(),
            "cmdline": cmdline(),
            "vendor": read("/sys/class/dmi/id/sys_vendor"),
            "product": read("/sys/class/dmi/id/product_name"),
            "bios_version": read("/sys/class/dmi/id/bios_version"),
            "bios_date": read("/sys/class/dmi/id/bios_date"),
            "platform_profile": read("/sys/firmware/acpi/platform_profile"),
            "transparent_hugepage": read("/sys/kernel/mm/transparent_hugepage/enabled"),
            "swappiness": number("/proc/sys/vm/swappiness"),
            "in_container": Path("/.dockerenv").exists() or Path("/run/.containerenv").exists(),
        },
        "cpu": cpu(),
        "memory": meminfo(),
        "gpus": drm_gpus(),
        "nvidia_smi": nvidia(),
        "amd_kfd_gfx_target_version": kfd_targets(),
        "ttm_pages_limit": number("/sys/module/ttm/parameters/pages_limit"),
        "sensors": sensors(),
        "storage": storage(path),
        "tools": tools(),
        "quiet_check": {
            "loadavg_1m": float(load.split()[0]) if load else None,
            "note": "A busy GPU or high load at collection time means another job is running.",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", default=str(Path.home()), help="directory whose filesystem holds the model cache")
    args = parser.parse_args()
    json.dump(collect(Path(args.path)), sys.stdout, indent=2, ensure_ascii=False)
    print()
