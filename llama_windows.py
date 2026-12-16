"""Windows llama.cpp control runs. No model text, request secrets or raw HTTP traffic leave localhost."""

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager

import rocm_windows

ENGINES = {
    "ROCm": {
        "tag": "b13304",
        "exe": "llama-server.exe",
        "name": "llama-b13304-bin-win-rocm-10.0-x64.zip",
        "size": 442195282,
        "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13304/llama-b13304-bin-win-rocm-10.0-x64.zip",
        "sha256": "29cb8930d7acc9282fc495779c6499a2ee7255d8fb9557dce14914db85e13428",
    },
    "Vulkan": {
        "tag": "b13304",
        "exe": "llama-server.exe",
        "name": "llama-b13304-bin-win-vulkan-x64.zip",
        "size": 30533185,
        "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13304/llama-b13304-bin-win-vulkan-x64.zip",
        "sha256": "d1921e88a33f0d43b6a81cfd2703cecb46fa418c3a126834a6bcf7314f21f1ef",
    },
}
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
WEIGHTS = [
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf",
]
MODES = {"plain": ("none", 0, 0), "mtp": ("draft-mtp", 2, 3), "dflash2": ("draft-dflash2", 3, 7)}
LENGTHS = [(512, 128), (2048, 256), (16384, 128)]
COMMON = [
    "-t",
    "8",
    "-b",
    "2048",
    "-ub",
    "512",
    "-fa",
    "on",
    "-ngl",
    "999",
    "-ctk",
    "f16",
    "-ctv",
    "f16",
    "-lzm",
    "auto",
]
N_REPS = 3


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def weight_plan(meta):
    check(meta.get("sha") == REV, "GGUF revision mismatch")
    entries = {r["rfilename"]: r for r in meta["siblings"]}
    plan = []
    for name in WEIGHTS:
        row = entries.get(name, {})
        lfs = row.get("lfs") or {}
        size = lfs.get("size", row.get("size"))
        digest = lfs.get("sha256", "")
        check(
            isinstance(size, int) and 0 < size < 26_000_000_000 and re.fullmatch("[0-9a-f]{64}", digest),
            f"Missing valid GGUF metadata {name}",
        )
        plan.append((name, digest, size))
    check(sum(x[2] for x in plan) < 40_000_000_000, "GGUF Unexpected total file size")
    return plan


def weights(b, info):
    folder = b.BASE / "Qwen4-GGUF"
    folder.mkdir(exist_ok=True)
    stamp = b.CACHE / ("gguf-" + REV + ".json")
    if stamp.is_file():
        meta = json.loads(stamp.read_text("utf8"))
    else:
        meta = b.http_json(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true")
        weight_plan(meta)
        b.write(
            stamp,
            {"sha": meta["sha"], "siblings": [r for r in meta["siblings"] if r["rfilename"] in WEIGHTS]},
        )
    plan = weight_plan(meta)
    missing = 0
    for name, _, size in plan:
        p = folder / name
        if not p.exists():
            part = p.with_name(p.name + ".part")
            missing += max(0, size - (part.stat().st_size if part.is_file() else 0))
    print(
        f"GGUF main model and two drafts total {sum(x[2] for x in plan) / 1e9:.2f} GB, remaining download {missing / 1e9:.2f} GB"
    )
    check(
        shutil.disk_usage(folder).free > missing + 3_000_000_000,
        "Insufficient disk space for GGUF weights. Previous results retained",
    )
    info["gguf"] = {"repo": REPO, "revision": REV, "sha256": {n: h for n, h, _ in plan}}
    models = []
    for i, (name, digest, size) in enumerate(plan):
        try:
            b.download(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", folder / name, digest, size)
            models.append(folder / name)
        except Exception as exc:
            if i < 2:
                raise
            models.append(None)
            info["errors"].append(f"{name}: {exc}")
    return models


def choose_device(listing, backend):
    pattern = r"(?im)^\s*(" + re.escape(backend) + r"\d+)\s*:\s*([^\r\n]+)"
    found = [
        (name, desc) for name, desc in re.findall(pattern, listing) if re.search(r"8050\s*S", desc, re.I)
    ]
    check(len(found) == 1, f"{backend} Cannot identify a unique Radeon 8050S. Check device log")
    return found[0][0]


def read_bench(raw, expected, device):
    match = re.search(r"\[\s*\{", raw)
    check(match, "No JSON found in llama-bench output")
    rows = json.JSONDecoder().raw_decode(raw[match.start() :])[0]
    data = {}
    for row in rows:
        key = (row["n_prompt"], row["n_gen"], row.get("n_depth", 0))
        if key not in expected:
            continue
        speed = float(row["avg_ts"])
        check(math.isfinite(speed) and speed > 0, "Invalid llama-bench rate")
        check(int(row.get("n_gpu_layers", 0)) != 0, "Missing GPU layers")
        evidence = str(row.get("devices", "")) + " " + str(row.get("backends", ""))
        check(
            device.lower() in evidence.lower() or device.rstrip("0123456789").lower() in evidence.lower(),
            "llama-bench results missing GPU backend",
        )
        data[expected[key]] = speed
    check(set(data) == set(expected.values()), "Missing llama-bench test")
    return data


def command(args, env, result, stem, timeout=1200):
    proc = subprocess.run(
        [str(a) for a in args], env=env, capture_output=True, timeout=timeout, cwd=args[0].parent
    )
    stdout = proc.stdout.decode("utf-8-sig", "replace")
    stderr = proc.stderr.decode("utf8", "replace")
    (result / (stem + ".txt")).write_text(stdout + "\n" + stderr, encoding="utf8")
    check(proc.returncode == 0, f"{stem} exit status {proc.returncode}")
    return stdout, stderr


def micro(result, backend, exe, env, model, device, info, b):
    bench = exe.with_name("llama-bench.exe")
    args = [bench, "-m", model, "-dev", device, *COMMON, "-r", "5", "-o", "json"]
    jobs = [
        (
            "micro",
            ["-p", "512,4096", "-n", "128", "-d", "0"],
            {(512, 0, 0): "pp512", (4096, 0, 0): "pp4096", (0, 128, 0): "tg128"},
        ),
        ("depth", ["-p", "0", "-n", "128", "-d", "4096"], {(0, 128, 4096): "tg128_d4096"}),
    ]
    for suffix, extra, expected in jobs:
        name = "llama-" + backend + "-" + suffix
        try:
            print("Running", name, flush=True)
            out, _ = command(args + extra, env, result, name)
            stats = read_bench(out, expected, device)
            print(backend, stats)
            info.setdefault("micro", {}).setdefault(backend, {}).update(stats)
        except Exception as exc:
            info["errors"].append(f"{name}: {exc}")
            print(info["errors"][-1])
        b.write(result / "run.json", info)


@contextmanager
def local_server(exe, env, models, device, mode, log):
    with socket.socket(socket.AF_INET) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret = secrets.token_urlsafe(28)
    base = f"http://127.0.0.1:{port}"
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + secret}

    # No proxy and no redirects, even for localhost.
    class LocalOnly(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())

    def request(endpoint, payload=None, timeout=360):
        body = json.dumps(payload).encode() if payload is not None else None
        try:
            return client.open(urllib.request.Request(base + endpoint, body, headers), timeout=timeout)
        except urllib.error.HTTPError as err:
            with err:
                raise RuntimeError(f"{endpoint} HTTP {err.code}") from None

    kind, index, maximum = MODES[mode]
    args = [
        exe,
        "-m",
        models[0],
        "-dev",
        device,
        *COMMON,
        "-c",
        "18432",
        "-np",
        "1",
        "--no-webui",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--fit",
        "off",
        "--cache-ram",
        "0",
        "--no-cache-prompt",
        "--no-mmproj",
        "--spec-type",
        kind,
    ]
    if mode != "plain":
        check(models[index] is not None, "Draft model missing")
        args += [
            "-md",
            models[index],
            "--spec-draft-n-max",
            str(maximum),
            "--spec-draft-ngl",
            "999",
            "--spec-draft-device",
            device,
        ]
    with log.open("wb") as stream:
        proc = subprocess.Popen(
            [str(x) for x in args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=dict(env, LLAMA_API_KEY=secret),
            cwd=exe.parent,
        )
        try:
            deadline = time.monotonic() + 420
            while time.monotonic() < deadline:
                check(proc.poll() is None, f"llama-server failed to start. See {log.name}")
                try:
                    with request("/health", timeout=3) as rsp:
                        if json.load(rsp).get("status") == "ok":
                            break
                except (OSError, ValueError, RuntimeError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("llama-server startup timeout")
            stream.flush()
            startup = log.read_text("utf8", errors="replace")
            check(
                not re.search(r"offloaded 0/|no usable GPU|no GPU found", startup, re.I),
                "Detected GPU offload failed",
            )
            yield request
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            stream.flush()
            # Log only a whitelist of diagnostics. Never save model text or API keys in the ZIP.
            stream.close()
            raw = log.read_text("utf8", errors="replace").replace(secret, "<local>")
            useful = [
                line[:650]
                for line in raw.splitlines()
                if re.search(
                    r"(?i)offload|device [0-9]|buffer size|speculative|draft acceptance|error|failed|unsupported|warning|gfx1151",
                    line,
                )
            ]
            log.write_text("\n".join(useful[:250]), encoding="utf8")


def make_prompts(request):
    """The input is natural text, including the task. Store hashes, not responses."""

    def tok(text):
        with request("/tokenize", {"content": text, "add_special": False}) as response:
            return json.load(response)["tokens"]

    prefix = tok("<|im_start|>user\nReview these benchmark records.\n")
    suffix = tok(
        "\nWrite a detailed Python script to compute median rates per run, validate samples, and test the result. Include code and a worked example.<|im_end|>\n<|im_start|>assistant\n"
    )
    body = tok(
        "".join(
            f"Run {i}: prompt {512 * (1 + i % 8)} tokens, output 256 tokens, elapsed {3100 + (i * 37) % 500} ms.\n"
            for i in range(1300)
        )
    )
    prompts = {}
    for length in (512, 2048, 16384):
        ids = prefix + body[: length - len(prefix) - len(suffix)] + suffix
        check(len(ids) == length and all(isinstance(x, int) and x >= 0 for x in ids), "Invalid tokens")
        prompts[length] = ids
    return prompts


def completion(request, ids, limit, mode):
    payload = dict(
        prompt=ids,
        stream=True,
        return_tokens=True,
        temperature=0,
        seed=8050,
        n_predict=limit,
        cache_prompt=False,
        ignore_eos=True,
    )
    started = time.perf_counter()
    first = last = final = None
    returned = 0
    with request("/completion", payload) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            body = raw[5:].strip()
            if body == b"[DONE]":
                break
            event = json.loads(body)
            check("error" not in event, "llama-server generation error")
            if not event.get("stop") and (event.get("tokens") or event.get("content")):
                last = time.perf_counter()
                if first is None:
                    first = last
                returned += len(event.get("tokens") or [])
            if event.get("stop"):
                final = event
                break
    check(first is not None and final, "Missing first token or final event")
    t = final["timings"]
    check(not final.get("truncated") and t.get("cache_n", 0) == 0, "Prompt truncated or cached")
    check(t["prompt_n"] == len(ids) and t["predicted_n"] == limit, "Unexpected input or output length")
    draft, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
    check(0 <= accepted <= draft, "Invalid draft counts")
    check(draft > 0 if mode != "plain" else draft == 0, "Draft settings inconsistent with counters")
    row = dict(
        decode_tps=t["predicted_per_second"],
        prefill_tps=t["prompt_per_second"],
        ttft_ms=1000 * (first - started),
        generated_per_sequence=t["predicted_n"],
        draft_n=draft,
        accepted=accepted,
    )
    if returned == limit and last > first:
        row["stream_tps"] = (limit - 1) / (last - first)
    for key in ("decode_tps", "ttft_ms", "prefill_tps"):
        check(math.isfinite(row[key]) and row[key] > 0, f"{key} invalid")
    return row


def run_mode(b, result, info, backend, exe, env, models, device, mode):
    base = f"llama-{backend}-{mode}"
    print(f"Starting {base}", flush=True)
    with local_server(exe, env, models, device, mode, result / (base + ".txt")) as request:
        prompts = make_prompts(request)
        fingerprint = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
        check(info.setdefault("prompt_sha256", fingerprint) == fingerprint, "Backend input token mismatch")
        warm = completion(request, prompts[512], 32, mode)
        print(
            f"  Warmup complete {warm['decode_tps']:.2f} tokens/s, draft {warm['draft_n']} tokens",
            flush=True,
        )
        for n, limit in LENGTHS:
            row = dict(
                name=f"{base}-{n}",
                engine="llama-" + backend,
                mode=mode,
                prompt=n,
                output_limit=limit,
                repetitions=N_REPS,
                batch=1,
                device=device,
                samples=[],
                start=b.now(),
                status="running",
            )
            info["tests"].append(row)
            try:
                for rep in range(N_REPS):
                    sample = completion(request, prompts[n], limit, mode)
                    sample["end"] = b.now()
                    row["samples"].append(sample)
                    b.write(result / "run.json", info)
                    print(
                        f"  {n}/{limit}  {rep + 1}/{N_REPS}  TTFT {sample['ttft_ms']:.1f} ms  "
                        f"Prefill {sample['prefill_tps']:.2f}  Decode {sample['decode_tps']:.2f} tokens/s",
                        flush=True,
                    )
                for key in ("decode_tps", "ttft_ms", "prefill_tps", "stream_tps"):
                    if all(key in s for s in row["samples"]):
                        row[key] = statistics.median(s[key] for s in row["samples"])
                if mode != "plain":
                    row["acceptance_pct"] = (
                        100
                        * sum(s["accepted"] for s in row["samples"])
                        / sum(s["draft_n"] for s in row["samples"])
                    )
                row.update(status="ok", end=b.now())
            except Exception:
                row.update(status="failed", end=b.now())
                raise
            finally:
                b.write(result / "run.json", info)


def resolve_device(b, result, backend, exe, env, meta):
    listing = "llama-" + backend + "-devices"
    try:
        out, err = command([exe, "--list-devices"], env, result, listing, 60)
        return choose_device(out + "\n" + err, backend)
    except RuntimeError as exc:
        if backend != "ROCm":
            raise
        log = result / (listing + ".txt")
        if log.exists():
            # Keep the initial diagnostic before retrying in the same private directory.
            text = log.read_text("utf8", errors="replace")
            if re.search(r"(?im)^\s*ROCm\d+\s*:", text):
                raise  # Wrong/ambiguous device: runtime already loaded.
            log.replace(result / "llama-ROCm-first-devices.txt")
        meta["initial_probe"] = str(exc)
    rocm_windows.supply(b, exe.parent, env, meta)
    out, err = command([exe, "--list-devices"], env, result, listing, 60)
    try:
        return choose_device(out + "\n" + err, backend)
    except RuntimeError as exc:
        raise RuntimeError(
            "Could not identify a unique 8050S with the gfx1151 math libraries. "
            "Keep the ZIP and review run.json, the device logs, the ROCm runtime and the AMD driver."
        ) from exc


def test_llama(b, result, info, backends):
    b.RELEASES.update(ENGINES)
    info["llama"] = {
        "args": COMMON,
        "modes": MODES,
        "context": 18432,
        "seed": 8050,
        "temperature": 0,
        "cache_prompt": False,
        "micro_reps": 5,
    }
    # Probe both backends before transferring any model files.
    ready = {}
    for backend in backends:
        try:
            exe, meta = b.package(backend)
            info["llama"][backend] = meta
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_", "GGML_"))}
            env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
            device = resolve_device(b, result, backend, exe, env, meta)
            meta["device"] = device
            ready[backend] = (exe, env, device)
        except Exception as exc:
            info["errors"].append(f"{backend} device detection failed: {exc}")
            print(info["errors"][-1])
        b.write(result / "run.json", info)
    if not ready:
        return
    models = weights(b, info)
    for backend, (exe, env, device) in ready.items():
        micro(result, backend, exe, env, models[0], device, info, b)
        for mode in MODES:
            try:
                run_mode(b, result, info, backend, exe, env, models, device, mode)
            except Exception as exc:
                info["errors"].append(f"{backend} {mode}: {exc}")
                print(info["errors"][-1])
            b.write(result / "run.json", info)
