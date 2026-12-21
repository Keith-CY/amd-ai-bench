"""Hardware profiles, pinned engines and models, and the baseline server configuration.

Nothing here touches a GPU or the network. A cell is one (profile, backend, model, parameters)
combination; its digest ties every request record to the exact binary, weights and switches.
"""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Baseline of the fixed-configuration comparison. Change a value and the digest changes with it.
BASELINE = {
    "slots": 1,
    "slot_context": 18432,
    "gpu_layers": 999,
    "batch": 2048,
    "ubatch": 512,
    "flash_attention": "on",
    "kv_type_k": "f16",
    "kv_type_v": "f16",
    "speculation": "none",
    "prompt_cache": False,
    "context_shift": False,
}
SAMPLING = {"temperature": 0, "seed": 8050, "thinking": False}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def registry(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def profile(profile_id):
    check(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", profile_id), "Invalid profile id")
    path = ROOT / "profiles" / (profile_id + ".json")
    check(path.is_file(), f"Unknown hardware profile {profile_id}")
    doc = json.loads(path.read_text(encoding="utf8"))
    check(doc.get("schema") == "hardware-profile/1" and doc.get("id") == profile_id, "Invalid profile file")
    re.compile(doc["gpu"]["device_match"])
    return doc


def engine_build(prof, backend, engine="llama.cpp-b13304"):
    """Return (engine entry, build entry) for one backend of a profile."""
    check(backend in prof["backends"], f"Profile {prof['id']} has no backend {backend}")
    entry = registry("engines.json")["engines"][engine]
    return entry, entry["builds"][prof["backends"][backend]["build"]]


def model(model_id):
    models = registry("models.json")["models"]
    check(model_id in models, f"Unknown model {model_id}")
    return models[model_id]


def choose_device(listing, prefix, pattern):
    """Pick the one device line of `llama-server --list-devices` that matches the profile."""
    lines = re.findall(r"(?im)^\s*(" + re.escape(prefix) + r"\d+)\s*:\s*([^\r\n]+)", listing)
    found = [name for name, desc in lines if re.search(pattern, desc, re.I)]
    check(len(found) == 1, f"Expected exactly one {prefix} device matching the profile, found {len(found)}")
    return found[0]


def memory_fit(mod, prof):
    """Static pre-check on weight size only. A measured load decides; this only sorts obvious cases."""
    limit = prof["gpu"].get("memory_gib")
    need = sum(f["size"] for f in mod["files"]) / 2**30
    if limit is None:
        return {"verdict": "unknown", "weights_gib": round(need, 2), "memory_gib": None}
    verdict = "exceeds" if need > limit else "tight" if need > 0.85 * limit else "plausible"
    return {"verdict": verdict, "weights_gib": round(need, 2), "memory_gib": limit}


def server_args(model_path, device, threads, port, params=None, draft_path=None):
    """llama-server arguments for one cell. Flags verified against b13304."""
    p = {**BASELINE, **(params or {})}
    check(set(p) == set(BASELINE), "Unknown server parameter")
    args = [
        "-m", str(model_path),
        "-dev", device,
        "-ngl", str(p["gpu_layers"]),
        "-np", str(p["slots"]),
        "-c", str(p["slot_context"] * p["slots"]),
        "-t", str(threads),
        "-b", str(p["batch"]),
        "-ub", str(p["ubatch"]),
        "-fa", p["flash_attention"],
        "-ctk", p["kv_type_k"],
        "-ctv", p["kv_type_v"],
        "--spec-type", p["speculation"],
        "--fit", "off",
        "--no-mmproj",
        "--no-webui",
        "--verbosity", "4",
        "--log-colors", "off",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]  # fmt: skip
    if p["speculation"] != "none":
        check(draft_path is not None, "Speculation needs a draft model")
        args += ["-md", str(draft_path), "--spec-draft-device", device]
    if not p["prompt_cache"]:
        args += ["--cache-ram", "0", "--no-cache-prompt"]
    if not p["context_shift"]:
        args += ["--no-context-shift"]
    return args


def cell(profile_id, backend, model_id, params=None):
    """Describe one benchmark cell and derive its digest."""
    prof = profile(profile_id)
    engine, build = engine_build(prof, backend)
    mod = model(model_id)
    merged = {**BASELINE, **(params or {})}
    check(set(merged) == set(BASELINE), "Unknown server parameter")
    identity = {
        "profile": prof["id"],
        "backend": backend,
        "engine_tag": engine["source_tag"],
        "engine_sha256": build["sha256"],
        "model": model_id,
        "revision": mod["revision"],
        "weights_sha256": [f["sha256"] for f in mod["files"]],
        "draft_sha256": mod["draft"]["sha256"] if merged["speculation"] != "none" else None,
        "threads": prof["threads"],
        "server": merged,
        "sampling": SAMPLING,
    }
    blob = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return {
        "config_digest": hashlib.sha256(blob).hexdigest()[:16],
        "identity": identity,
        "device_prefix": build["device_prefix"],
        "device_match": prof["gpu"]["device_match"],
        "memory_fit": memory_fit(mod, prof),
        "profile_status": prof["status"],
    }
