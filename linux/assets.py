"""Pinned gguf files and an exclusive lock shared with the original Ubuntu jobs."""

import contextlib
import fcntl
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as b
import inference as api

PINS = json.loads((b.CODE / "pins.json").read_text(encoding="utf8"))
QUANTS = {"Q4": "UD-Q4_K_M", "Q8": "Q8_0"}
DRAFT = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"


@contextlib.contextmanager
def device_lock(stop=None):
    if sys.platform != "linux" or sys.version_info < (3, 12) or os.getuid() == 0:
        raise RuntimeError("Use Linux, Python 3.12+ and a regular user account.")
    os.umask(0o077)
    b.BASE.mkdir(parents=True, exist_ok=True)
    with (b.BASE / ".launch.lock").open("a") as lock:
        print("Waiting for the benchmark GPU lock.", flush=True)
        while True:
            if stop and stop.exists():
                raise InterruptedError("Stop requested in queue.")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(2)
        yield


def models(quant, verified=None):
    """Return the two main shards and one shared draft in launcher order."""
    if verified is None:
        verified = {}
    files = PINS[quant]
    shards = sorted(f for f in files if f.startswith(QUANTS[quant] + "/"))
    b.require(len(shards) == 2 and PINS["Q4"][DRAFT] == PINS["Q8"][DRAFT], "Invalid model manifest.")
    paths = []
    for rel in [*shards, DRAFT]:
        p = b.BASE / "Qwen4-GGUF" / rel
        b.require(
            p.is_file() and p.resolve().is_relative_to(b.BASE),
            "Cache missing or outside benchmark home: " + rel,
        )
        if p not in verified:
            print("Checking", p.name, flush=True)
            verified[p] = b.sha(p)
        b.require(verified[p] == files[rel], "SHA-256 mismatch for " + rel)
        paths.append(p)
    return paths


def stage():
    """Explicit, online step for a new installation. Never called by the benchmark."""
    b.OFFLINE = False
    try:
        b.CACHE.mkdir(exist_ok=True)
        doc = b.http_json(f"https://huggingface.co/api/models/{api.REPO}/revision/{api.REV}?blobs=true")
        b.require(doc["sha"] == api.REV, "Unexpected model revision.")
        idx = {entry["rfilename"]: entry for entry in doc["siblings"]}
        plan = []
        for name, sha in {**PINS["Q4"], **PINS["Q8"]}.items():
            data = idx[name]["lfs"]
            size = data["size"]
            b.require(data["sha256"] == sha and 0 < size < 42_000_000_000, "Metadata mismatch for " + name)
            plan.append((name, sha, size))
        root = b.BASE / "Qwen4-GGUF"
        need = sum(size for rel, _, size in plan if not (root / rel).exists())
        reserve = 5 if (b.BASE / "runtime-10.0.0-gfx1151").is_dir() else 18
        b.require(shutil.disk_usage(b.BASE).free > need + reserve * 2**30, "Insufficient free disk space.")
        spec = api.ENGINES["ROCm"]
        b.download(spec["url"], b.CACHE / spec["name"], spec["sha256"], spec["size"])
        b.acquire_runtime()
        for name, sha, size in plan:
            b.download(
                f"https://huggingface.co/{api.REPO}/resolve/{api.REV}/{name}", root / name, sha, size
            )
    finally:
        b.OFFLINE = True


@contextlib.contextmanager
def runtime(folder, info, backend="ROCm"):
    """Resolve a verified local binary once, then reuse it across isolated model loads."""
    b.OFFLINE = True
    b.inventory(info)
    b.require(shutil.disk_usage(b.BASE).free > 4 * 2**30, "Keep at least 4 GiB free.")
    verified = {}
    model_sets = {q: models(q, verified) for q in QUANTS}
    b.RELEASES.update(api.ENGINES)
    with tempfile.TemporaryDirectory(dir=b.BASE, prefix="llama-local-") as td:
        b.EXTRACT_ROOT = Path(td)
        exe, meta = b.package(backend)
        clean = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_", "GGML_"))}
        env = b.runtime_env(backend, exe, clean, meta)
        device = api.resolve_device(b, folder, backend, exe, env, meta)
        info.update(engine=meta, revision=api.REV, weights=PINS, args=api.COMMON, device=device)

        def server(quant, mode, ctx, label):
            return api.local_server(
                exe, env, model_sets[quant], device, mode, folder / (label + ".txt"), ctx
            )

        yield server


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "check"])
    args = parser.parse_args()
    with device_lock():
        if args.action == "fetch":
            stage()
        with tempfile.TemporaryDirectory(dir=b.BASE) as scratch:
            with runtime(Path(scratch), {"mode": "stream"}):
                print("Ready. Verified models, engine and GPU enumeration.")
