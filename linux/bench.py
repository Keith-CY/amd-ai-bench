"""GEEKOM Ubuntu runner. Same benchmark protocol as Keith-CY/radeon-bench v3.1."""

import csv
import datetime
import fcntl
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

CODE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("RADEON_BENCH_HOME", Path.home() / "geekom-8050s-v31")).expanduser().resolve()
# The embedded interpreter and -I omit the script's directory.
sys.path.insert(0, str(CODE))
import inference

import telemetry
import tps_check

OFFLINE = True
CACHE = BASE / "downloads"
MODEL_ID = "amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32"
RESULT = BASE / "results"
ONNX_REV = "ddd740721c058a6cb261f39b37251c7f224fc874"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write(p, obj):
    tmp = p.with_suffix(p.suffix + ".writing")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


CURL = "/usr/bin/curl"
RELEASES = {
    "hip": {
        "tag": "v0.5.4",
        "exe": "libonnxruntime-genai.so",
        "name": "hipep_0.5.4_linux.zip",
        "size": 556572138,
        "url": "https://github.com/ROCm/hip-ep/releases/download/v0.5.4/hipep_0.5.4_linux.zip",
        "sha256": "8de6037bab4128217ba8852df1d720ded787e6d6fa9c1a711733ae3b423884a7",
    },
    "clpeak": {
        "tag": "3.1.1",
        "exe": "clpeak",
        "name": "clpeak-3.1.1-linux-x86_64.zip",
        "size": 12740256,
        "url": "https://github.com/krrishnarraj/clpeak/releases/download/3.1.1/clpeak-3.1.1-linux-x86_64.zip",
        "sha256": "22c06d184983e1954a68528f1e4a8d06c56fbcd1a90aac459f967c26e038fb12",
    },
}


def get_https(url, output=None):
    require(not OFFLINE, "Missing offline asset. Stage the model and runtime first.")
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
        args += ["--silent", "--show-error", "-C", "-", "-o", str(output)]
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
            60: "HTTPS certificate check failed. Check the clock and trusted certificates.",
            77: "Cannot read certificate store",
        }.get(cp.returncode, "Transfer interrupted")
        raise RuntimeError(f"{host}  curl ({cp.returncode}) {msg}")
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
    require(not file.is_symlink() and not tmp.is_symlink(), "Refusing a linked download destination")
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


def unpack(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        # Verified upstream zip files may store symlinks to versioned libraries.
        import stat

        links = []
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                dst = target / member.filename
                require(dst.resolve().is_relative_to(target.resolve()), "Invalid archive path")
                attr = member.external_attr >> 16
                if stat.S_ISLNK(attr):
                    links.append((dst, z.read(member).decode()))
                else:
                    z.extract(member, target)
                    if not member.is_dir() and ("bin" in dst.parts or attr & 0o111 or dst.name == "clpeak"):
                        dst.chmod(0o755)
        for dst, link in links:
            require(
                not Path(link).is_absolute()
                and (dst.parent / link).resolve().is_relative_to(target.resolve()),
                "Archive link outside destination",
            )
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.symlink_to(link)
    else:
        import tarfile

        with tarfile.open(archive, "r:gz") as t:
            t.extractall(target, filter="data")


def package(component):
    meta = RELEASES[component]
    archive = CACHE / meta["name"]
    download(meta["url"], archive, meta["sha256"], meta["size"])
    target = EXTRACT_ROOT / component
    unpack(archive, target)
    candidates = [f for f in target.rglob(meta["exe"]) if f.is_file()]
    if component == "hip" and not candidates:
        candidates = [f for f in target.rglob(meta["exe"] + ".*") if f.is_file()]
    if component == "hip":
        candidates = sorted(candidates, key=lambda x: (x.parent.name != "lib", len(x.parts), len(x.name)))
        if candidates:
            candidates = candidates[:1]
    require(len(candidates) == 1, "Cannot verify " + meta["exe"])
    exe = candidates[0]
    return exe, {"archive": archive.name, "sha256": meta["sha256"], "release": meta["tag"]}


def acquire_runtime():
    # Official AMD 10.0.0 user-local files. Never install a kernel driver or global SDK.
    name = "therock-dist-linux-gfx1151-10.0.0.tar.gz"
    url = "https://stable.repo.amd.com/rocm/core/tarball/" + name
    root = BASE / "runtime-10.0.0-gfx1151"
    stamp = root / ".manifest.json"
    if stamp.is_file():
        m = json.loads(stamp.read_text())
        require(
            m.get("local_sha256") == "4feabd9f2da72352df37f6d714a54847d3fe913c0341fbe2a6542c1164024baf",
            "Unexpected cached ROCm build",
        )
        dest = root / m["root"]
        require(
            dest.resolve().is_relative_to(root.resolve()) and (dest / "lib").is_dir(),
            "ROCm invalid installation record",
        )
        return dest, m
    require(not OFFLINE, "ROCm cache missing. Run assets.py fetch first.")
    require(not root.exists(), "ROCm incomplete directory. Check " + str(root))
    require(shutil.disk_usage(BASE).free > 13_000_000_000, "Insufficient space for the local ROCm runtime")
    tmp = CACHE / (name + ".part")
    final = CACHE / name
    require(not tmp.is_symlink() and not final.is_symlink(), "Refusing a linked runtime archive")
    if not final.exists():
        print("Downloading AMD ROCm 10.0.0, scoped to this benchmark", flush=True)
        get_https(url, tmp)
        tmp.replace(final)
    digest = sha(final)
    require(
        digest == "4feabd9f2da72352df37f6d714a54847d3fe913c0341fbe2a6542c1164024baf",
        "Unexpected ROCm archive digest",
    )
    meta = {"url": url, "local_sha256": digest, "bytes": final.stat().st_size}
    with tempfile.TemporaryDirectory(dir=BASE) as work:
        stage = Path(work) / "runtime"
        unpack(final, stage)
        roots = {
            f.parent.parent
            for f in stage.rglob("libamdhip64.so*")
            if f.parent.name == "lib" and f.is_file()
        }
        roots = sorted(roots, key=lambda x: len(x.parts))
        require(roots, "AMD Runtime missing libamdhip64")
        path = roots[0]
        require(any((path / "lib").glob("libhipblas.so*")), "AMD Runtime missing hipBLAS")
        meta["root"] = str(path.relative_to(stage))
        write(stage / ".manifest.json", meta)
        stage.replace(root)
    return root / meta["root"], meta


def test_link(binary, env):
    proc = subprocess.run(["ldd", str(binary)], env=env, capture_output=True, text=True, timeout=20)
    missing = [s.strip() for s in (proc.stdout + proc.stderr).splitlines() if "not found" in s]
    require(
        proc.returncode == 0 and not missing,
        "Missing shared library " + binary.name + " " + " ".join(missing)[:500],
    )


def runtime_env(kind, exe, env, meta):
    root = EXTRACT_ROOT / kind
    libs = [exe.parent]
    bins = [exe.parent]
    if kind in ("hip", "ROCm"):
        require(os.access("/dev/kfd", os.R_OK | os.W_OK), "Access denied for /dev/kfd")
        rt, m = acquire_runtime()
        meta["runtime"] = m
        libs.extend([rt / "lib", rt / "lib64", rt / "lib" / "llvm" / "lib"])
        bins.extend([rt / "bin", rt / "lib" / "llvm" / "bin"])
        env.update(THEROCK_DIST=str(rt), ROCM_PATH=str(rt), HIP_PATH=str(rt))
        if kind == "hip":
            bins[:0] = [exe.parent.parent / "bin"]
            libs[:0] = [exe.parent.parent / "lib"]
            hipgpu = next(root.rglob("libhipgpu.so"), None)
            if hipgpu:
                libs.insert(0, hipgpu.parent)
                env["MORPHIZEN_EP_LIB"] = str(hipgpu)
        for k in (
            "HSA_OVERRIDE_GFX_VERSION",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        ):
            env.pop(k, None)
    env["PATH"] = os.pathsep.join(
        [str(p) for p in bins if p.is_dir()] + ["/usr/local/bin", "/usr/bin", "/bin"]
    )
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(str(p) for p in libs if p.is_dir()))
    env["LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]
    if kind == "ROCm":
        for so in root.rglob("libggml-hip.so*"):
            if so.is_file():
                test_link(so, env)
                break
    return env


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
    meta = CACHE / ("model-info-" + ONNX_REV + ".json")
    if meta.exists():
        info = json.loads(meta.read_text("utf8"))
    else:
        info = http_json(
            "https://huggingface.co/api/models/" + MODEL_ID + "/revision/" + ONNX_REV + "?blobs=true"
        )
        plan_model(info)
        write(meta, {"sha": info["sha"], "siblings": info["siblings"]})
    rev, plan = plan_model(info)
    require(rev == ONNX_REV, "AMD ONNX revision differs from Windows revision")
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
    matches = {d for d, line in pairs if re.search(r"8050\s*S|gfx1151|RADV STRIX_HALO", line, re.I)}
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
        if d["backend"].lower() == "vulkan"
        and re.search(r"8050\s*S|gfx1151|RADV STRIX_HALO", d["name"], re.I)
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


def sysread(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def inventory(info):
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in (sysread("/proc/cpuinfo") or "").splitlines()
            if line.startswith("model name")
        ),
        "",
    )
    devs = [
        p / "device"
        for p in Path("/sys/class/drm").glob("card[0-9]*")
        if re.fullmatch(r"card[0-9]+", p.name) and sysread(p / "device/vendor") == "0x1002"
    ]
    kfd = Path("/sys/class/kfd/kfd/topology/nodes")
    core = [
        line
        for file in kfd.glob("*/properties")
        for line in (sysread(file) or "").splitlines()
        if line.startswith("gfx_target_version ")
    ]
    osrel = platform.freedesktop_os_release().get("PRETTY_NAME")
    info["hardware"] = {
        "cpu": cpu,
        "amd_drm": [
            {
                k: sysread(p / k)
                for k in (
                    "device",
                    "vendor",
                    "mem_info_vram_total",
                    "mem_info_gtt_total",
                    "power_dpm_force_performance_level",
                )
            }
            for p in devs
        ],
        "gfx_target_version": core,
        "os": osrel,
        "kernel": platform.release(),
        "free_bytes": shutil.disk_usage(BASE).free,
        "meminfo": [
            l
            for l in (sysread("/proc/meminfo") or "").splitlines()
            if l.startswith(("MemTotal", "SwapTotal"))
        ],
        "profile": sysread("/sys/firmware/acpi/platform_profile"),
        "governor": sysread("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
    }
    print("Hardware", info["hardware"], flush=True)
    require(
        re.search(r"Ryzen AI MAX.*\b390\b", cpu, re.I) and len(devs) == 1,
        "Expected exactly one Ryzen AI Max 390 integrated GPU. Check hardware",
    )
    require(
        any(os.access(p, os.R_OK | os.W_OK) for p in Path("/dev/dri").glob("renderD*")),
        "Cannot access renderD",
    )
    if core:
        require(
            any(s.split()[-1] == "110501" for s in core), "Current gfx version mismatch. Check the device"
        )
    if info["mode"] in ("hip", "all", "rocm", "llama", "devices", "stream"):
        require(os.access("/dev/kfd", os.R_OK | os.W_OK), "Missing /dev/kfd access")


def protect(text):
    for src, replacement in [(str(BASE), "<TEST>"), (os.environ.get("HOME"), "<HOME>")]:
        if not src or len(src) < 4:
            continue
        for x in (src.replace(chr(92), chr(92) * 2), src, src.replace(chr(92), "/")):
            text = re.sub(re.escape(x), lambda _: replacement, text, flags=re.I)
    return text


BACKENDS = {
    "devices": ("Vulkan", "ROCm"),
    "all": ("Vulkan", "ROCm"),
    "llama": ("Vulkan", "ROCm"),
    "vulkan": ("Vulkan",),
    "rocm": ("ROCm",),
}
HIP_MODES = ("all", "hip", "short", "quick")
MICROS = ("pp512", "pp4096", "tg128", "tg128_d4096")


def expected(mode):
    if mode == "devices":
        return {"device-Vulkan", "device-ROCm"}
    names = set()
    if mode in ("gpu", "all"):
        names.add("clpeak")
    if mode in HIP_MODES:
        plans = (mode,) if mode in ("short", "quick") else ("main", "b2", "b4")
        names.update(row[0] for plan in plans for row in tps_check.PLANS[plan])
    for backend in BACKENDS.get(mode, ()):
        names.update(backend + "-" + name for name in MICROS)
        names.update(
            f"llama-{backend}-{kind}-{n}" for kind in inference.MODES for n, _ in inference.LENGTHS
        )
    return names


def assess(info):
    wanted = expected(info["mode"])
    done = {"clpeak"} if info.get("gpu_peaks") else set()
    done.update("device-" + d for d in info.get("devices_ready", []))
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


# Windows report from 2026-12-15. Values rounded as displayed in the source report.
WINDOWS = {
    "llama-ROCm-plain-512": [45.9, 0.495, 3.27, 1047],
    "llama-ROCm-mtp-512": [68.78, 0.505, 2.34, 1047.9],
    "llama-ROCm-dflash2-512": [49.64, 0.517, 3.08, 1007.1],
    "llama-Vulkan-plain-512": [42.81, 0.525, 3.48, 983.2],
    "llama-Vulkan-mtp-512": [64.53, 0.551, 2.52, 936.8],
    "llama-Vulkan-dflash2-512": [36.5, 0.556, 4.03, 948.4],
    "llama-ROCm-plain-2048": [44.93, 1.812, 7.49, 1133.3],
    "llama-ROCm-mtp-2048": [61.97, 1.796, 5.89, 1156.4],
    "llama-ROCm-dflash2-2048": [37.51, 1.867, 8.66, 1101.9],
    "llama-Vulkan-plain-2048": [41.94, 2.021, 8.1, 1020.4],
    "llama-Vulkan-mtp-2048": [52.15, 2.14, 7.06, 960.1],
    "llama-Vulkan-dflash2-2048": [35.56, 2.052, 9.22, 1002.3],
    "llama-ROCm-plain-16384": [41.22, 15.843, 18.93, 1035.4],
    "llama-ROCm-mtp-16384": [59.89, 15.768, 17.99, 1040.2],
    "llama-ROCm-dflash2-16384": [54.76, 16.095, 18.42, 1019.4],
    "llama-Vulkan-plain-16384": [42.67, 28.308, 31.28, 579],
    "llama-Vulkan-mtp-16384": [61.32, 30.557, 32.63, 536.4],
    "llama-Vulkan-dflash2-16384": [36.47, 28.629, 32.2, 572.6],
    "01-short": [59.1, 1.69, 5.98, 0],
    "02-long": [56.31, 8.81, 11.05, 0],
    "03-before": [58.57, 1.64, 6, 0],
    "04-sustained": [59.07, 2.36, 11.06, 0],
    "05-after": [59.3, 0.91, 5.22, 0],
    "06-batch1": [57.87, 0.92, 5.32, 0],
    "07-batch2": [61.52, 30.38, 38.73, 0],
    "08-batch4": [74.83, 61.79, 75.26, 0],
}
WIN_MICRO = {"Vulkan": [865.14, 1004.29, 44.17, 41.13], "ROCm": [1154.42, 1158.33, 44.87, 44.65]}


def cross_system(result, info, lines):
    lines.extend(
        [
            "",
            "Windows 11 → Ubuntu   same Radeon 8050S   Windows baseline rounded as reported",
            "Higher decode is better. Lower first token and wall times are better. Model loading is excluded.",
        ]
    )
    with (result / "compare.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["group", "measurement", "Windows", "Ubuntu", "change_pct", "better_if"])

        def add(group, metric, win, val, prefer="higher"):
            if not (win and val):
                return
            diff = 100 * (val / win - 1)
            out.writerow([group, metric, win, round(val, 5), round(diff, 3), prefer])
            return f"{win:.2f} → {val:.2f} ({diff:+.1f}%)"

        for key, win in [
            ("global_memory_bandwidth", 226.83),
            ("single_precision_compute", 22.32),
            ("half_precision_compute", 21.87),
        ]:
            data = info.get("gpu_peaks", {}).get(key)
            if data:
                lines.append(
                    key
                    + " "
                    + data["unit"]
                    + " "
                    + add("clpeak", key + " " + data["unit"], win, data["value"])
                )
        for backend, stats in info.get("micro", {}).items():
            for key, win in zip(MICROS, WIN_MICRO[backend]):
                if key in stats:
                    lines.append(
                        backend
                        + " "
                        + key
                        + " tok/s  "
                        + add(backend + "-" + key, "tokens_per_s", win, stats[key])
                    )
        for t in info["tests"]:
            if t.get("status") != "ok" or not t.get("samples") or t["name"] not in WINDOWS:
                continue
            n = t["name"]
            if t.get("device") == "unreported":
                lines.append(n + " Device not verified. Differences omitted.")
                continue
            d, fst, total, p = WINDOWS[n]
            speed = add(n, "decode_tok_s", d, t["decode_tps"])
            first = t["ttft_ms"] / 1000
            add(n, "ttft_s", fst, first, "lower")
            add(n, "prefill_tok_s", p, t.get("prefill_tps"))
            times = []
            for s in t["samples"]:
                sec = s.get("decode_seconds")
                if sec is None and s.get("stream_tps"):
                    sec = (s["generated_per_sequence"] - 1) / s["stream_tps"]
                if sec is not None:
                    times.append(s["ttft_ms"] / 1000 + sec)
            desc = f"{n:27s} Decode {speed} tok/s  First token {fst:.3f} → {first:.3f} s"
            if len(times) == t["repetitions"]:
                desc += "  Wall time " + add(n, "total_s", total, statistics.median(times), "lower") + " s"
            lines.append(desc)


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
        lines.append("Linux telemetry: " + str(info["telemetry"]))
    if info.get("missing"):
        lines.append("Missing: " + ", ".join(info["missing"]))
    if info["errors"]:
        lines += ["", "Errors", *info["errors"]]
    cross_system(result, info, lines)
    (result / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    out = BASE / ("Ubuntu-8050S-" + result.name + ".zip")
    allowed = {
        "compare.csv",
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
        for api in inference.ENGINES
        for stage in ("devices", "micro", "depth", *inference.MODES)
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(allowed):
            p = result / name
            if p.is_file() and not p.is_symlink():
                z.writestr(name, protect(p.read_text("utf8", errors="replace")))
    print("\n" + "\n".join(lines))
    print("\nLocal archive ready. Nothing uploaded.\n", out)
    (BASE / "last-result").write_text(out.name + "\n")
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
        OFFLINE = True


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
    if mode in BACKENDS:
        tasks.append(("Qwen4 / llama.cpp", lambda r, i: inference.test_llama(b, r, i, BACKENDS[mode])))
    try:
        if mode in HIP_MODES:
            tasks.append(("Qwen4 / HIP EP", lambda r, i: tps_check.test_hip(b, r, i)))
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
        sys.platform.startswith("linux") and platform.machine() == "x86_64" and sys.version_info >= (3, 12),
        "requires Linux x86_64 and Python 3.12+",
    )
    require(os.getuid() != 0, "Run as a regular user.")
    os.umask(0o077)
    BASE.mkdir(exist_ok=True, parents=True)
    from assets import device_lock

    with device_lock():
        return run_exclusive()


def run_exclusive():
    mode = sys.argv[1] if len(sys.argv) > 1 else "devices"
    require(mode in ("gpu", *HIP_MODES, *BACKENDS), "Unknown benchmark mode")
    with (BASE / ".bench.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another benchmark is active. Please wait.")
        (BASE / "last-result").unlink(missing_ok=True)
        _, info = suite(mode)
        return 0 if info["status"] == "completed" else 1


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
