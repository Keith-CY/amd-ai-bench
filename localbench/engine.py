"""Fetch, verify, launch and inspect a pinned llama-server. Linux only; binds loopback only.

Every file is checked against the registry SHA-256 before use. What the server log says it
actually did (layers on the GPU, buffers per device, features it switched off) is returned as
evidence, because a requested setting is not proof of an effective one.
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("LOCALBENCH_HOME", Path.home() / "localbench")).expanduser()
KEEP_ENV = ("HOME", "USER", "LANG", "XDG_RUNTIME_DIR")


class CellFailure(RuntimeError):
    """A cell could not be measured. `kind` is one of client.FAILURES."""

    def __init__(self, kind, detail=""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind, self.detail = kind, detail


def sha256(path):
    """SHA-256 of a file, remembered by size and mtime so 30 GB weights are hashed once."""
    path = Path(path)
    stat = path.stat()
    stamps_file = HOME / "sha256-stamps.json"
    stamps = json.loads(stamps_file.read_text()) if stamps_file.is_file() else {}
    key = str(path.resolve())
    hit = stamps.get(key)
    if hit and hit[:2] == [stat.st_size, stat.st_mtime_ns]:
        return hit[2]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    HOME.mkdir(parents=True, exist_ok=True)
    stamps[key] = [stat.st_size, stat.st_mtime_ns, digest.hexdigest()]
    stamps_file.write_text(json.dumps(stamps, indent=1))
    return digest.hexdigest()


def obtain(entry, url, target, search=(), offline=False):
    """Return a verified local copy of one pinned file: an existing one from `search`, or a download."""
    names = [entry.get("path"), entry.get("name")]
    candidates = [target]
    for folder in map(Path, search):
        for name in filter(None, names):
            candidates += [folder / name, folder / Path(name).name]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size == entry["size"]:
            if sha256(candidate) != entry["sha256"]:
                raise CellFailure("untested", f"SHA-256 mismatch for {candidate}")
            return candidate
    if offline:
        raise CellFailure("untested", f"{names[0] or names[1]} is not staged and --offline is set")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < entry["size"] + 8 * 2**30:
        raise CellFailure("untested", "not enough free disk space for " + target.name)
    part = target.with_name(target.name + ".part")
    print(f"Downloading {target.name} ({entry['size'] / 1e9:.2f} GB)", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "localbench"}), timeout=60) as r, part.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 22)
    if part.stat().st_size != entry["size"] or sha256(part) != entry["sha256"]:
        part.unlink()
        raise CellFailure("untested", f"download of {target.name} failed verification")
    part.replace(target)
    return target


def engine_binary(engine, build, search=(), offline=False):
    """Extract the pinned release once and return the llama-server path."""
    root = HOME / "engines" / build["sha256"][:16]
    done = root / ".complete"
    if not done.is_file():
        archives = [build, *build.get("runtime_archives", [])]
        paths = [obtain(a, a["url"], HOME / "downloads" / a["name"], search, offline) for a in archives]
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        for path in paths:
            with tarfile.open(path) as tar:
                tar.extractall(root, filter="data")
        done.write_text(build["sha256"])
    found = [p for p in root.rglob(engine["server"]) if p.is_file() and os.access(p, os.X_OK)]
    if len(found) != 1:
        raise CellFailure("untested", f"expected one {engine['server']} in the release, found {len(found)}")
    return found[0]


def model_files(model_id, mod, search=(), offline=False, with_draft=False):
    """Verified paths of the weight shards (first shard first), plus the draft when asked."""
    base = f"https://huggingface.co/{mod['repo']}/resolve/{mod['revision']}/"
    entries = mod["files"] + ([mod["draft"]] if with_draft else [])
    paths = [obtain(e, base + e["path"], HOME / "models" / model_id / e["path"], search, offline) for e in entries]
    shards = paths[: len(mod["files"])]
    if len({p.parent for p in shards}) != 1:
        raise CellFailure("untested", "weight shards must sit in one directory")
    return shards[0], (paths[-1] if with_draft else None)


def runtime_env(exe, backend, rocm_runtime=None):
    """A minimal environment: no inherited LLAMA_/GGML_/device-selection variables."""
    env = {k: v for k, v in os.environ.items() if k in KEEP_ENV}
    libs, bins = [exe.parent], [exe.parent]
    if backend == "rocm":
        if not os.access("/dev/kfd", os.R_OK | os.W_OK):
            raise CellFailure("unsupported", "no read/write access to /dev/kfd")
        rt = Path(rocm_runtime or "")
        if not (rt / "lib").is_dir():
            raise CellFailure("untested", "pass --rocm-runtime DIR (the extracted ROCm distribution)")
        libs += [rt / "lib", rt / "lib64", rt / "lib" / "llvm" / "lib"]
        bins += [rt / "bin"]
        env.update(THEROCK_DIST=str(rt), ROCM_PATH=str(rt), HIP_PATH=str(rt))
    env["PATH"] = os.pathsep.join([*(str(p) for p in bins if p.is_dir()), "/usr/bin", "/bin"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(str(p) for p in libs if p.is_dir())
    return env


def list_devices(exe, env):
    done = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, env=env, cwd=exe.parent, timeout=180)
    return done.stdout + "\n" + done.stderr


def evidence(log, device):
    """What the server reported about placement and disabled features. Missing facts stay None."""
    main = re.split(r"(?i)loading draft model", log, maxsplit=1)[0]
    layers = re.search(r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU\b", main)
    buffers = {}
    for name, mib in re.findall(r"load_tensors:\s+(\S+) model buffer size\s*=\s*([0-9.]+) MiB", main):
        buffers[name] = buffers.get(name, 0) + float(mib)
    slot = re.search(r"n_slots = (\d+), n_ctx_slot = (\d+)", log)
    fused = sorted({re.sub(r"layer \d+", "layer N", m) for m in re.findall(r"resolve_fused_ops: ([^\r\n]+)", log)})
    out = {
        "device": device,
        "device_named_in_log": bool(re.search(r"using device " + re.escape(device) + r"\b", log)),
        "layers_on_gpu": int(layers[1]) if layers else None,
        "layers_total": int(layers[2]) if layers else None,
        "model_buffer_mib": buffers or None,
        "slots": int(slot[1]) if slot else None,
        "slot_context": int(slot[2]) if slot else None,
        "fused_ops": fused,
        "feature_on_cpu": any("assigned to device CPU" in m for m in fused),
        "feature_disabled": any("set to disabled" in m for m in fused),
    }
    if re.search(r"(?i)out of memory|failed to allocate|ErrorOutOfDeviceMemory", log):
        out["verdict"] = "out_of_memory"
    elif layers and int(layers[1]) < int(layers[2]) or re.search(r"(?i)no usable GPU|falling back to CPU", main):
        out["verdict"] = "unexpected_fallback"
    elif layers and out["device_named_in_log"]:
        out["verdict"] = "full_offload_with_caveats" if out["feature_on_cpu"] or out["feature_disabled"] else "full_offload"
    else:
        out["verdict"] = "unknown"
    return out


@contextlib.contextmanager
def exclusive(extra_locks=()):
    """Hold the benchmark locks so jobs sharing the GPU wait for each other."""
    import fcntl

    HOME.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        for path in [HOME / ".lock", *(p for p in map(Path, extra_locks) if p.parent.is_dir())]:
            handle = stack.enter_context(open(path, "a"))
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    print(f"Waiting for {path}", flush=True)
                    time.sleep(5)
        yield


@contextlib.contextmanager
def launch(exe, args, env, log_path, port, startup_timeout=600):
    """Start the server, wait until it is healthy, and stop this process afterwards."""
    begin = time.perf_counter()
    with open(log_path, "wb") as log:
        proc = subprocess.Popen([str(exe), *args], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=exe.parent)
    try:
        while True:
            if proc.poll() is not None:
                text = Path(log_path).read_text(errors="replace")
                kind = "out_of_memory" if re.search(r"(?i)out of memory|failed to allocate|ErrorOutOfDeviceMemory", text) else "unsupported"
                raise CellFailure(kind, f"server exited with {proc.returncode} during startup")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except (OSError, ValueError):
                pass
            if time.perf_counter() - begin > startup_timeout:
                raise CellFailure("startup_timeout", f"not healthy after {startup_timeout} s")
            time.sleep(0.5)
        yield {"startup_seconds": round(time.perf_counter() - begin, 2)}
    finally:
        proc.terminate()
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(30)
