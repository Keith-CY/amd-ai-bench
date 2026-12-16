"""Resolve the BLAS dependencies omitted by b13304's Windows ROCm ZIP.

Nothing is installed globally. The target is a fresh, per-run directory
that already contains llama.cpp and its three matching ROCm core DLLs.
"""

import shutil
import subprocess
import tarfile
from pathlib import PurePosixPath

ARCHIVE = "therock-dist-windows-gfx1151-10.0.0.tar.gz"
URL = "https://stable.repo.amd.com/rocm/core/tarball/" + ARCHIVE
SIZE = 1684865477
SHA256 = "1293927b06b3b8d4bd7e0265823fb998bc9e0d83c68f33dcfa5d32663b30ce38"
RUNTIME = frozenset(
    ("hipblas.dll", "rocsolver.dll", "rocblas.dll", "libhipblaslt.dll", "origami.dll", "hipInfo.exe")
)
LIBRARIES = ("rocblas", "hipblaslt")


def selected(name):
    parts = PurePosixPath(name).parts
    if ".." in parts or ":" in name or "\\" in name or not parts or parts[0] != "bin":
        return None
    if len(parts) == 2 and parts[1] in RUNTIME:
        return parts[1:]
    if (
        len(parts) == 5
        and parts[1] in LIBRARIES
        and parts[2:4] == ("library", "gfx1151")
        and parts[-1].endswith((".co", ".dat", ".hsaco", ".zlib"))
    ):
        return parts[1:]
    return None


def extract(archive, folder):
    found = set()
    counts = dict.fromkeys(LIBRARIES, 0)
    with tarfile.open(archive, "r|gz", bufsize=256 * 1024) as tf:
        for member in tf:
            rel = selected(member.name)
            if not rel:
                continue
            if not member.isfile() or member.size <= 0:
                raise ValueError("Unexpected ROCm archive entry")
            dst = folder.joinpath(*rel)
            if not dst.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Invalid runtime path")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as stream, dst.open("xb") as out:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
            if len(rel) == 1:
                found.add(rel[0])
            else:
                counts[rel[0]] += 1
            if found == RUNTIME and sum(counts.values()) == 250:
                break
    if found != RUNTIME or sum(counts.values()) != 250 or not all(counts.values()):
        raise RuntimeError(f"Incomplete ROCm runtime. Missing {sorted(RUNTIME - found)}, kernels {counts}")
    return counts


def supply(b, folder, env, meta):
    archive = b.CACHE / ARCHIVE
    meta["runtime"] = {"archive": ARCHIVE, "sha256": SHA256, "arch": "gfx1151"}
    reserve = 1_500_000_000 + (0 if archive.is_file() else SIZE)
    b.require(shutil.disk_usage(folder).free > reserve, "Insufficient disk space. Reserve 8 GB and retry.")
    print(
        "ROCm did not list a GPU. Fetching AMD gfx1151 math libraries (1.68 GB). Reusing cached GGUF files.",
        flush=True,
    )
    b.download(URL, archive, SHA256, SIZE)
    print("Extracting HIP BLAS dependencies and gfx1151 kernels to a temporary directory...", flush=True)
    meta["runtime"]["kernel_files"] = extract(archive, folder)
    # Ensure that libraries adjacent to llama-server use their matching kernel files.
    # Do not inherit paths to another installation. This is the child environment only.
    for k in ("ROCBLAS_TENSILE_LIBPATH", "HIPBLASLT_TENSILE_LIBPATH", "HIPBLASLT_EXT_OP_LIBRARY_PATH"):
        env.pop(k, None)
    env["HIP_PLATFORM"] = "amd"
    try:
        probe = subprocess.run(
            [str(folder / "hipInfo.exe")], env=env, cwd=folder, capture_output=True, timeout=45
        )
        output = (probe.stdout + probe.stderr).decode("utf8", "replace")
        meta["runtime"]["hip_info_exit"] = probe.returncode
        meta["runtime"]["gfx1151_reported"] = "gfx1151" in output.lower()
        meta["runtime"]["diagnostics"] = [
            line.strip()[:170]
            for line in output.splitlines()
            if any(
                p in line.lower()
                for p in ("8050s", "gfx1151", "hiperror", "hipgetdevicecount", "insufficient driver")
            )
        ][:8]
    except (OSError, subprocess.TimeoutExpired) as exc:
        meta["runtime"]["hip_info_error"] = type(exc).__name__
