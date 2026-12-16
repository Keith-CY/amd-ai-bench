"""Radeon 8050S, Windows x64. Uses only the Python standard library and curl.exe."""

import csv
import ctypes
import datetime
import hashlib
import json
import math
import os
import platform
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parent
# The embedded interpreter and -I omit the script's directory.
sys.path.insert(0, str(BASE))
import llama_windows
import telemetry
import tps_check

OFFLINE = False
os.chdir(BASE)
CACHE = BASE / "downloads"
MODEL_ID = "amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32"
RESULT = BASE / "results"
HIP = "hipep_0.5.4_windows.zip"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write(p, obj):
    tmp = p.with_suffix(p.suffix + ".writing")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


CURL = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe")
# Pinned official release files, including exact lengths and SHA-256 from GitHub.
RELEASES = {
    "clpeak": {
        "tag": "3.1.1",
        "exe": "clpeak.exe",
        "name": "clpeak-3.1.1-windows-AMD64.zip",
        "url": "https://github.com/krrishnarraj/clpeak/releases/download/3.1.1/clpeak-3.1.1-windows-AMD64.zip",
        "size": 14662726,
        "sha256": "30ab92526cd5b5605ad4dccfae7cdba856dcb40f5e3637f54e5054d4ebffbf90",
    },
    "hip": {
        "tag": "v0.5.4",
        "exe": "model_benchmark.exe",
        "name": "hipep_0.5.4_windows.zip",
        "url": "https://github.com/ROCm/hip-ep/releases/download/v0.5.4/hipep_0.5.4_windows.zip",
        "size": 340149039,
        "sha256": "589b9487695fb1e9556dc8623e7db977f51e7b497b7db1856209775bbed5c17b",
    },
}


def get_https(url, output=None):
    require(not OFFLINE, "Offline runs require a complete cache. Run 5-HIP.cmd first.")
    host = urllib.parse.urlsplit(url).hostname
    require(
        host in ("github.com", "huggingface.co", "stable.repo.amd.com") and url.startswith("https://"),
        "Invalid URL",
    )
    args = [
        CURL,
        "-q",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--fail",
        "--location",
        "--retry",
        "2",
        "--connect-timeout",
        "40",
        "--speed-time",
        "100",
        "--speed-limit",
        "20",
        "--user-agent",
        "Max390-hardware-check/3.0",
    ]
    if output is None:
        print("Reading model manifest", host, flush=True)
        args += ["--silent", "--show-error", "--max-time", "90", "-H", "Accept: application/json"]
    else:
        args += ["--progress-bar", "-C", "-", "-o", str(output)]
    # Do not store temporary CDN URLs or proxy details in the report.
    cp = subprocess.run(args + [url], stdout=subprocess.PIPE if output is None else subprocess.DEVNULL)
    if cp.returncode:
        msg = {
            5: "Proxy lookup failed",
            6: "DNS lookup failed",
            7: "Connection failed",
            18: "Incomplete transfer",
            22: "Server returned HTTP error",
            23: "Local write failed",
            28: "Transfer timed out",
            33: "Server does not support resuming",
            35: "TLS handshake failed",
            60: "Windows certificate check failed. Check the clock and trusted certificates.",
            77: "Cannot read certificate store",
        }.get(cp.returncode, "Transfer interrupted")
        raise RuntimeError(f"{host}  curl.exe ({cp.returncode}) {msg}")
    return cp.stdout


def http_json(url):
    return json.loads(get_https(url))


def sha(p, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(b"blob " + str(p.stat().st_size).encode() + b"\0")
    with p.open("rb") as inp:
        for buf in iter(lambda: inp.read(4 * 1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def download(url, file, digest, size):
    require(re.fullmatch(r"(?:[0-9a-f]{64}|[0-9a-f]{40})", digest), "Missing source hash")
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_name(file.name + ".part")
    require(file.resolve().is_relative_to(BASE), "Download path is outside the benchmark folder.")
    if not file.exists() and (not tmp.exists() or tmp.stat().st_size != size):
        print("Downloading", file.name, f"{size / 1e9:.3f} GB")
        get_https(url, tmp)
    p = file if file.exists() else tmp
    print("Checking", file.name)
    require(
        p.stat().st_size == size and sha(p, len(digest) == 40) == digest,
        "Checksum failed. Move the affected file aside and retry " + str(p),
    )
    if p == tmp:
        p.replace(file)


def package(component):
    meta = RELEASES[component]
    tag, exe, name = meta["tag"], meta["exe"], meta["name"]
    # A browser-downloaded zip in the script directory can be used offline, after verification.
    archive = BASE / name if (BASE / name).is_file() else CACHE / name
    download(meta["url"], archive, meta["sha256"], meta["size"])
    # Extract from the checked zip for each run, never execute a stale cached installation.
    target = EXTRACT_ROOT / component
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
    choices = [f for f in target.rglob("*") if f.is_file() and f.name.lower() == exe]
    require(len(choices) == 1, "Expected exactly one archive entry for " + exe)
    return choices[0], {"archive": name, "sha256": meta["sha256"], "release": tag}


def plan_model(meta):
    rev = meta["sha"]
    require(re.fullmatch("[0-9a-f]{40}", rev), "Invalid model revision.")
    plan = []
    for item in meta["siblings"]:
        name = item["rfilename"]
        path = PurePosixPath(name)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and not any(x in name for x in ("\\", ":", "%")),
            "Invalid model path.",
        )
        if path.name.startswith(".") or path.suffix.lower() in (
            ".md",
            ".py",
            ".sh",
            ".ps1",
            ".exe",
            ".dll",
            ".cmd",
            ".bat",
            ".pyd",
        ):
            continue
        lfs = item.get("lfs") or {}
        digest = lfs.get("sha256") or item.get("blobId", "")
        size = item.get("size", lfs.get("size"))
        require(
            isinstance(size, int)
            and size >= 0
            and digest
            and (len(digest) == 64 or (not lfs and len(digest) == 40)),
            "Incomplete model metadata " + name,
        )
        plan.append((name, digest, size))
    require(
        any(a[0] == "genai_config.json" for a in plan),
        "Missing root genai_config.json. Check the model layout.",
    )
    return rev, plan


def model():
    meta = CACHE / "model-info.json"
    if meta.exists():
        info = json.loads(meta.read_text("utf8"))
    else:
        info = http_json("https://huggingface.co/api/models/" + MODEL_ID + "?blobs=true")
        plan_model(info)
        write(meta, {"sha": info["sha"], "siblings": info["siblings"]})
    rev, plan = plan_model(info)
    folder = BASE / "Qwen4-AMD-INT4"
    folder.mkdir(exist_ok=True)
    missing = 0
    for name, digest, size in plan:
        f = folder / name
        part = f.with_name(f.name + ".part")
        if not f.exists():
            missing += max(0, size - (part.stat().st_size if part.exists() else 0))
    print(
        f"Total weights {sum(e[2] for e in plan) / 1e9:.2f} GB, remaining download {missing / 1e9:.2f} GB"
    )
    require(shutil.disk_usage(folder).free > missing + 2 * 10**9, "Free disk space and retry.")
    require(missing < 52_000_000_000, "Unexpected model size. Download cancelled.")
    for name, digest, size in plan:
        url = (
            "https://huggingface.co/"
            + MODEL_ID
            + "/resolve/"
            + rev
            + "/"
            + urllib.parse.quote(name, safe="/")
        )
        download(url, folder / name, digest, size)
    return folder, rev


def gpu_config(folder, run):
    # Do not overwrite upstream config. Use hard links for weights in a separate view.
    cfg = json.loads((folder / "genai_config.json").read_text("utf-8-sig"))
    opts = cfg["model"]["decoder"].setdefault("session_options", {})
    ep = opts.get("provider_options") or []
    if any(
        "AMDGPU" in ent and str((ent.get("AMDGPU") or {}).get("profile", "hip")).lower() == "hip"
        for ent in ep
    ):
        return folder
    opts["provider_options"] = [{"AMDGPU": {"profile": "hip"}}]
    for f in folder.rglob("*"):
        if not f.is_file() or f == folder / "genai_config.json" or f.name.endswith(".part"):
            continue
        dest = run / f.relative_to(folder)
        dest.parent.mkdir(exist_ok=True, parents=True)
        os.link(f, dest)
    write(run / "genai_config.json", cfg)
    return run


def execute(args, out, env=None, timeout=1500):
    print("Running", Path(args[0]).name, out.stem, flush=True)
    env = env or os.environ
    begin = time.monotonic()
    with out.open("wb") as f:
        proc = subprocess.Popen(
            [str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
        )
        timer = threading.Timer(timeout, proc.kill)
        timer.daemon = True
        timer.start()
        try:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                print(line.decode("utf8", "replace").rstrip(), flush=True)
            rc = proc.wait()
        finally:
            timer.cancel()
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return rc, round(time.monotonic() - begin, 2)


def hardware(result, info):
    exe, info["clpeak"] = package("clpeak")
    rc, _ = execute([exe, "--list-devices", "--vulkan"], result / "gpu-list.txt")
    require(rc == 0, "Cannot list Vulkan devices.")
    listing = (result / "gpu-list.txt").read_text("utf8", errors="replace")
    require(re.search("Vulkan", listing, re.I), "Check the AMD Vulkan driver first.")
    annotated = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", listing)
    pairs = [
        (m.group(0).replace(" ", "").lower(), line)
        for line in annotated.splitlines()
        for m in re.finditer(r"(?i)\bvulkan *: *[0-9]+\b", line)
    ]
    matches = {d for d, line in pairs if re.search(r"8050\s*S|gfx1151", line, re.I)}
    if len(matches) == 1:
        device = matches.pop()
    elif len(set(x for x, y in pairs)) == 1 and re.search("8050\\s*S|gfx1151", annotated, re.I):
        device = pairs[0][0]
    elif not pairs and re.search("8050\\s*S", annotated, re.I):
        device = "all-vulkan"
    else:
        raise RuntimeError(
            "Cannot identify a unique Vulkan device. Skipping microbenchmarks. Review gpu-list.txt."
        )
    info["device"] = device
    choose = ["--vulkan"] if device == "all-vulkan" else ["--devices", device]
    rc, t = execute([exe, *choose, "-o", result / "gpu.clpeak.json"], result / "gpu-benchmark.txt")
    info["gpu_status"] = {"exit": rc, "wall_seconds": t}
    require(rc == 0 and (result / "gpu.clpeak.json").is_file(), "No GPU metrics. See gpu-benchmark.txt.")

    data = json.loads((result / "gpu.clpeak.json").read_text("utf-8-sig"))
    info["gpu_peaks"] = gpu_peaks(data)
    print("Vulkan", info["gpu_peaks"])


def gpu_peaks(data):
    matches = [
        d
        for d in data["devices"]
        if d["backend"].lower() == "vulkan" and re.search(r"8050\s*S|gfx1151", d["name"], re.I)
    ]
    require(len(matches) == 1, "clpeak Expected one entry for 8050S.")
    peaks = {}
    for job in matches[0]["tests"]:
        scale = {"FLOPS": (1e12, "TFLOPS"), "B/s": (1e9, "GB/s"), "OPS": (1e12, "TOPS")}.get(
            job.get("unit")
        )
        if scale is None:
            continue
        values = [m.get("value") for m in job.get("metrics", [])]
        values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
        if values:
            peaks[job["id"]] = dict(value=round(max(values) / scale[0], 5), unit=scale[1])
    require(
        "global_memory_bandwidth" in peaks and "single_precision_compute" in peaks,
        "clpeak missing valid memory bandwidth or FP32 metrics.",
    )
    return peaks


def inventory(info):
    if os.name != "nt":
        return
    cmd = """$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
[ordered]@{
  windows=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber)
  memory=@(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,ConfiguredClockSpeed,Speed)
  cpu=@((Get-CimInstance Win32_Processor).Name)
  gpu=@(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion)
  ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
} | ConvertTo-Json -Depth 4 -Compress"""
    try:
        data = subprocess.check_output(
            [str(telemetry.POWERSHELL), "-NoProfile", "-NonInteractive", "-Command", cmd],
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        info["hardware"] = json.loads(data.decode("utf-8-sig"))
        print("Hardware", info["hardware"])
    except Exception:
        print("Cannot read hardware details. Continuing.")
    try:
        power = Path(os.environ["SystemRoot"]) / "System32/powercfg.exe"
        data = subprocess.check_output([str(power), "/getactivescheme"], timeout=10)
        info["power_scheme_guid"] = re.search(
            rb"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", data
        )[0].decode()
    except Exception:
        pass


def protect(text):
    for src, replacement in [(str(BASE), "<TEST>"), (os.environ.get("USERPROFILE"), "<HOME>")]:
        if not src or len(src) < 4:
            continue
        for x in (src.replace(chr(92), chr(92) * 2), src, src.replace(chr(92), "/")):
            text = re.sub(re.escape(x), lambda _: replacement, text, flags=re.I)
    return text


BACKENDS = {
    "all": ("Vulkan", "ROCm"),
    "llama": ("Vulkan", "ROCm"),
    "vulkan": ("Vulkan",),
    "rocm": ("ROCm",),
}
HIP_MODES = ("all", "hip", "short", "quick")
MICROS = ("pp512", "pp4096", "tg128", "tg128_d4096")


def expected(mode):
    names = set()
    if mode in ("gpu", "all"):
        names.add("clpeak")
    if mode in HIP_MODES:
        plans = (mode,) if mode in ("short", "quick") else ("main", "b2", "b4")
        names.update(row[0] for plan in plans for row in tps_check.PLANS[plan])
    for backend in BACKENDS.get(mode, ()):
        names.update(backend + "-" + name for name in MICROS)
        names.update(
            f"llama-{backend}-{kind}-{n}" for kind in llama_windows.MODES for n, _ in llama_windows.LENGTHS
        )
    return names


def assess(info):
    wanted = expected(info["mode"])
    done = {"clpeak"} if info.get("gpu_peaks") else set()
    done.update(x["name"] for x in info["tests"] if x["status"] == "ok" and x.get("decode_tps", 0) > 0)
    done.update(k + "-" + name for k, m in info.get("micro", {}).items() for name, v in m.items() if v > 0)
    info["missing"] = sorted(wanted - done)
    info["progress"] = f"{len(wanted & done)}/{len(wanted)}"
    if not info["missing"] and not info["errors"]:
        return "completed"
    return "partial" if wanted & done else "failed"


def comparisons(info):
    valid = {row["name"]: row for row in info["tests"] if row["status"] == "ok"}
    values = {}
    if "03-before" in valid and "05-after" in valid:
        values["HIP after vs before (%)"] = 100 * (
            valid["05-after"]["decode_tps"] / valid["03-before"]["decode_tps"] - 1
        )
    if "04-sustained" in valid:
        v = [sample["decode_tps"] for sample in valid["04-sustained"]["samples"]]
        values["HIP last 10 vs first 10 (%)"] = 100 * (
            statistics.median(v[-10:]) / statistics.median(v[:10]) - 1
        )
    for row in valid.values():
        if row["mode"] == "plain":
            continue
        base = valid.get(f"{row['engine']}-plain-{row['prompt']}")
        if base:
            row["speedup_vs_plain"] = row["decode_tps"] / base["decode_tps"]
            values[row["name"] + " / plain (x)"] = row["speedup_vs_plain"]
    return {name: round(value, 4) for name, value in values.items()}


def bundle(result, info):
    info["comparisons"] = comparisons(info)
    write(result / "run.json", info)
    lines = [
        f"Radeon 8050S   v3   {info['mode']}   {info['status']}   {info['progress']}",
        "Rates in tokens/s, TTFT in ms. HIP batch rates include all sequences.",
        "HIP input_to_first includes the first output. It is not a standalone prefill measurement.",
    ]
    for name, metric in info.get("gpu_peaks", {}).items():
        lines.append(f"Vulkan {name}: {metric['value']} {metric['unit']}")
    for backend, bench in info.get("micro", {}).items():
        lines.append(backend + "  " + "  ".join(f"{key} {val:.2f}" for key, val in bench.items()))
    fields = [
        "name",
        "status",
        "engine",
        "mode",
        "prompt",
        "output_limit",
        "batch",
        "repetitions",
        "device",
        "ttft_ms",
        "decode_tps",
        "stream_tps",
        "prefill_tps",
        "input_to_first_tps",
        "acceptance_pct",
        "speedup_vs_plain",
    ]
    with (result / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        for row in info["tests"]:
            writer.writerow(row)
            metrics = "  ".join(f"{k} {row[k]:.2f}" for k in fields[9:-1] if k in row)
            lines.append(f"{row['name']}  {row['status']}  {metrics}")
    lines.extend(f"{name}: {v}" for name, v in info["comparisons"].items())
    if "telemetry" in info:
        lines.append("Optional Windows telemetry: " + str(info["telemetry"]))
    if info.get("missing"):
        lines.append("Missing: " + ", ".join(info["missing"]))
    if info["errors"]:
        lines += ["", "Errors", *info["errors"]]
    (result / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    out = BASE / ("Results-8050S-" + result.name + ".zip")
    allowed = {
        "summary.txt",
        "metrics.csv",
        "run.json",
        "gpu-benchmark.txt",
        "gpu-list.txt",
        "gpu.clpeak.json",
        "telemetry.jsonl",
    }
    allowed.add("llama-ROCm-first-devices.txt")
    allowed.update(f"hip-{plan}.{ext}" for plan in tps_check.PLANS for ext in ("txt", "json"))
    allowed.update(
        f"llama-{api}-{stage}.txt"
        for api in llama_windows.ENGINES
        for stage in ("devices", "micro", "depth", *llama_windows.MODES)
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(allowed):
            p = result / name
            if p.is_file() and not p.is_symlink():
                z.writestr(name, protect(p.read_text("utf8", errors="replace")))
    print("\n" + "\n".join(lines))
    print("\nLocal archive ready. Nothing uploaded.\n", out)
    return out


def suite(mode="gpu"):
    global EXTRACT_ROOT, OFFLINE
    require(mode in ("gpu", *HIP_MODES, *BACKENDS), "Unknown mode")
    OFFLINE = mode in ("short", "quick")
    try:
        with tempfile.TemporaryDirectory(
            dir=BASE, prefix="bench-tools-", ignore_cleanup_errors=True
        ) as temp:
            EXTRACT_ROOT = Path(temp)
            return run_suite(mode)
    finally:
        OFFLINE = False


def run_suite(mode):
    CACHE.mkdir(exist_ok=True)
    result = RESULT / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))
    result.mkdir(parents=True)
    info = dict(
        protocol=3, mode=mode, os=platform.version(), start=now(), tests=[], status="incomplete", errors=[]
    )
    write(result / "run.json", info)
    b = sys.modules[__name__]
    tasks = []
    if mode in ("all", "gpu"):
        tasks.append(("Vulkan / clpeak", hardware))
    if mode in HIP_MODES:
        tasks.append(("Qwen4 / HIP EP", lambda r, i: tps_check.test_hip(b, r, i)))
    if mode in BACKENDS:
        tasks.append(("Qwen4 / llama.cpp", lambda r, i: llama_windows.test_llama(b, r, i, BACKENDS[mode])))
    try:
        inventory(info)
        with telemetry.record(result, info):
            for label, fn in tasks:
                print("\n===", label, "===")
                try:
                    fn(result, info)
                except Exception as exc:
                    err = label + " " + type(exc).__name__ + " " + str(exc)[:750]
                    info["errors"].append(err)
                    print("incomplete", err)
                write(result / "run.json", info)
        info["status"] = assess(info)
    except KeyboardInterrupt:
        assess(info)
        info["status"] = "interrupted"
        print("Interrupted. Saving available results.")
    except Exception as exc:
        info["errors"].append(f"Run error {exc}")
        info["status"] = assess(info)
    finally:
        info["end"] = now()
        out = bundle(result, info)
    return out, info


def main():
    require(
        os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64") and sys.maxsize > 2**32,
        "Run on Windows x64 only.",
    )
    mode = sys.argv[1] if len(sys.argv) > 1 else "gpu"
    if mode == "check":
        tps_check.show_previous(BASE)
        mode = {"1": "short", "2": "quick"}.get(
            input(
                "Enter 1 for the short test or 2 for the short and long tests. Press Enter to quit > "
            ).strip()
        )
        if not mode:
            return 0
    # The v2 runner predates the named mutex. Check for its active native benchmark.
    try:
        proc = subprocess.run(
            [
                str(telemetry.POWERSHELL),
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "if (Get-Process -Name model_benchmark -ErrorAction SilentlyContinue) { exit 23 }",
            ],
            capture_output=True,
            timeout=12,
        )
        require(proc.returncode != 23, "Detected model_benchmark in progress. Wait for it to finish.")
    except (OSError, subprocess.TimeoutExpired):
        print("Cannot check older processes. Run only one suite at a time.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    ctypes.set_last_error(0)
    mutex = kernel.CreateMutexW(None, 0, r"Local\RadeonBench8050S-v3")
    require(mutex, "Cannot create the lock.")
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(mutex)
        raise RuntimeError("A benchmark is already running.")
    awake = kernel.SetThreadExecutionState
    awake.argtypes = [ctypes.c_uint]
    awake.restype = ctypes.c_uint
    held = awake(0x80000001)
    try:
        _, info = suite(mode)
        return 0 if info["status"] == "completed" else 1
    finally:
        if held:
            awake(0x80000000)
        kernel.CloseHandle(mutex)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        print("incomplete", type(e).__name__, str(e)[:850])
        sys.exit(1)
