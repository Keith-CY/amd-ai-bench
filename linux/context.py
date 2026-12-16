"""A · ascending prompt, fixed-input decode, context-conditioned decode and slot-cache pairs."""

import collections
import csv
import datetime
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import statistics
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assets
import bench as b
import inference as i
from inference import check

import telemetry

N = (512, 2048, 8192, 16384, 32768, 65536, 131072, 262144)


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
    offset = 1300
    while len(body) < max(N):
        next_ids = tok(
            "".join(
                f"Run {j}: prompt {512 * (1 + j % 8)} tokens, output 256 tokens, elapsed {3100 + (j * 37) % 500} ms.\n"
                for j in range(offset, offset + 1300)
            )
        )
        check(len(next_ids) > 1000, "Too few tokens")
        body.extend(next_ids)
        offset += 1300
    prompts = {}
    for length in N:
        ids = prefix + body[: length - len(prefix) - len(suffix)] + suffix
        check(len(ids) == length and all(isinstance(x, int) and x >= 0 for x in ids), "Invalid tokens")
        prompts[length] = ids
    return prompts


REPS = 3
PAIRS = (8192, 32768, 131072, 262144)
PROFILES = {"rocm": [("ROCm", "mtp")], "plain": [("ROCm", "plain")], "scan": [("ROCm", "mtp")]}
PREVIOUS = "5770fe328b34955f6092213dbd0bf9d70f98056fc421bd365a520b9847d1c889"


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def plan(scan=False):
    # (stage, allocated slot length, prompt length, generation length, pass, cache policy)
    def job(n, out, rep, kind="cold", stage="repeat"):
        return (stage, max(18432, n + 2048), n, out, rep, kind)

    for n in N:
        yield job(n, 128, 1, stage="scan")
    if scan:
        return
    for n in N:
        for rep in range(1, REPS + 1):
            if rep > 1:
                yield job(n, 128, rep)
            yield job(n, 1024, rep)
            if n == 2048:
                for out in (512, 2048, 4096, 8192):
                    yield job(n, out, rep)
            if n in PAIRS:
                yield job(n, 512, rep, "prime")
                yield job(n, 512, rep, "reuse")


def complete(request, ids, limit, mode, reuse=False):
    payload = dict(
        prompt=ids,
        stream=True,
        return_tokens=True,
        temperature=0,
        seed=8050,
        id_slot=0,
        n_predict=limit,
        cache_prompt=reuse,
        ignore_eos=True,
    )
    first = last = final = None
    tokens = []
    started = time.perf_counter()
    with request("/completion", payload) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            body = raw[5:].strip()
            if body == b"[DONE]":
                break
            event = json.loads(body)
            check("error" not in event, "Generation error")
            if event.get("stop"):
                final = event
                break
            if event.get("tokens") or event.get("content"):
                last = time.perf_counter()
                if first is None:
                    first = last
                tokens.extend(event.get("tokens") or [])
    end = time.perf_counter()
    check(first is not None and final, "Missing first token or final event")
    t = final["timings"]
    done = t["prompt_n"]
    cached = t.get("cache_n", final.get("n_prompt_tokens_cache", 0))
    pred = t["predicted_n"]
    check(not final.get("truncated"), "Truncated input. Discarding sample")
    check(
        cached >= 0 and done >= 0 and done + cached == len(ids) and pred == limit,
        f"Unexpected lengths. Input {done}+{cached}/{len(ids)}, output {pred}/{limit}",
    )
    check(reuse or cached == 0, f"Unexpected cache hit of {cached} cached token. Discarding sample")
    draft, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
    check(0 <= accepted <= draft, "Invalid draft statistics")
    check(draft > 0 if mode != "plain" else draft == 0, "Draft counts inconsistent with mode")
    row = dict(
        prompt_n=done,
        cache_n=cached,
        cache_pct=100 * cached / len(ids),
        generated=pred,
        ttft_s=first - started,
        wall_s=end - started,
        prefill_tps=t.get("prompt_per_second"),
        decode_tps=t["predicted_per_second"],
        draft_n=draft,
        accepted=accepted,
        acceptance_pct=100 * accepted / draft if draft else None,
        stream_tokens=len(tokens),
        reply_sha256=fingerprint(tokens) if len(tokens) == pred else None,
    )
    if len(tokens) == pred and last > first:
        row["stream_tps"] = (pred - 1) / (last - first)
    for k in ("ttft_s", "wall_s", "decode_tps"):
        check(math.isfinite(row[k]) and row[k] > 0, "Invalid measurement " + k)
    if not (row["prefill_tps"] and math.isfinite(row["prefill_tps"]) and row["prefill_tps"] > 0):
        check(reuse and done <= 1, "Invalid prefill rate")
        row["prefill_tps"] = None
    return row


def proc_memory(pid):
    d = {}
    for fn, fields in [
        ("/proc/meminfo", {"MemAvailable": "available_gib", "SwapFree": "swap_free_gib"}),
        (f"/proc/{pid}/status", {"VmRSS": "rss_gib", "VmSwap": "swap_gib", "VmHWM": "rss_hwm_gib"}),
        (f"/proc/{pid}/smaps_rollup", {"Pss": "pss_gib"}),
    ]:
        s = b.sysread(fn) or ""
        for k, name in fields.items():
            m = re.search(r"^" + k + r":\s+(\d+)\s+kB", s, re.M)
            if m:
                d[name] = round(int(m[1]) / 2**20, 5)
    return d


class Monitor:
    def __init__(self, request, folder, label):
        self.pid = request.pid
        self.label = label
        self.file = folder / "telemetry.jsonl"
        self.paths = telemetry.counters()
        self.stop = threading.Event()
        self.values = []
        self.start = time.monotonic()

    def sample(self):
        data = proc_memory(self.pid)
        for key, p in self.paths.items():
            value = telemetry.read(p)
            if value is None or not re.fullmatch(r"-?\d+", value):
                continue
            value = int(value)
            if key.endswith("vram_used"):
                data["vram_gib"] = round(value / 2**30, 5)
            elif key.endswith("gtt_used"):
                data["gtt_gib"] = round(value / 2**30, 5)
            else:
                data[key] = value
        self.values.append(data)
        with self.file.open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(sample=self.label, at=b.now(), **data)) + "\n")
        return data

    def run(self):
        next_print = 60
        while not self.stop.wait(2):
            curr = self.sample()
            elapsed = time.monotonic() - self.start
            if elapsed >= next_print:
                print(
                    f"  {self.label}  Elapsed {int(elapsed)} s  VRAM {curr.get('vram_gib', '?')} GiB  MemAvailable {curr.get('available_gib', '?')} GiB",
                    flush=True,
                )
                next_print += 60

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.thread.join()
        self.sample()

    def peaks(self):
        data = {}
        for k in [
            "vram_gib",
            "gtt_gib",
            "rss_gib",
            "pss_gib",
            "swap_gib",
            "available_gib",
            "swap_free_gib",
        ]:
            vals = [x[k] for x in self.values if k in x]
            if vals:
                low = k in ["available_gib", "swap_free_gib"]
                data[("min_" if low else "peak_") + k] = min(vals) if low else max(vals)
        return data


KEY = ("backend", "mode", "n_ctx", "input", "output", "policy")
METRIC = (
    "prompt_n",
    "cache_n",
    "cache_pct",
    "ttft_s",
    "prefill_tps",
    "decode_tps",
    "wall_s",
    "stream_tps",
    "acceptance_pct",
    "ttft_saved_s",
    "wall_saved_s",
    "ttft_speedup",
    "peak_vram_gib",
    "peak_gtt_gib",
    "peak_rss_gib",
    "peak_pss_gib",
    "peak_swap_gib",
    "min_available_gib",
    "min_swap_free_gib",
)


def aggregate(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in KEY)].append(r)
    for key, group in sorted(groups.items()):
        row = dict(zip(KEY, key))
        row["valid_n"] = len(group)
        for k in METRIC:
            values = [r[k] for r in group if r.get(k) is not None]
            if values:
                op = max if k.startswith("peak_") else min if k.startswith("min_") else statistics.median
                row[k] = round(op(values), 6)
        for k in ["ttft_s", "wall_s", "decode_tps"]:
            row[k + "_min"] = round(min(r[k] for r in group), 6)
            row[k + "_max"] = round(max(r[k] for r in group), 6)
        yield row


def table(path, rows):
    tmp = path.with_suffix(".part")
    keys = list(dict.fromkeys(k for row in rows for k in row)) or list(KEY)
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def snapshot(folder, info):
    rows = info["samples"]
    table(folder / "samples.csv", rows)
    med = list(aggregate(rows))
    table(folder / "metrics.csv", med)
    b.write(folder / "run.json", info)
    lines = [
        "Radeon 8050S / Qwen4-35B-A3B / " + info["main_quant"],
        f"{info['status']}   valid {len(rows)}/{info['expected']}   {info['start']} to {b.now()}",
        "Actual input includes the template. 1K = 1024 tokens. Fixed output length with EOS ignored. Rates and times are medians. Peaks are sampled maxima.",
        "Cold and prime disable prompt caching. Reuse repeats the preceding prime input in the same slot. Hits use cache_n.",
        "TTFT and wall time include local HTTP overhead and exclude startup, tokenization and warmup. Memory counters overlap. Do not sum them.",
        "Single-user code generation on synthetic records. This measures capacity and performance only.",
        "backend mode input/output policy n  TTFT(s)  PP(tok/s)  TG(tok/s)  total(s)  cache(%)  VRAM(GiB)",
    ]
    for r in med:
        fields = " ".join(
            str(round(r[k], 3)) if r.get(k) is not None else "-"
            for k in ("ttft_s", "prefill_tps", "decode_tps", "wall_s", "cache_pct", "peak_vram_gib")
        )
        lines.append(
            f"{r['backend']} {r['mode']} {r['input']}/{r['output']} {r['policy']} {r['valid_n']}  {fields}"
        )
    lines.extend(info["errors"])
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")


def info_error(info, label, error):
    msg = b.protect(f"{label} {type(error).__name__} {str(error)[:450]}")
    info["errors"].append(msg)
    print("failed", msg, flush=True)


def run_profile(folder, info, models, backend, mode, schedule):
    exe, meta = b.package(backend)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("LLAMA_", "GGML_"))}
    env = b.runtime_env(backend, exe, env, meta)
    device = i.resolve_device(b, folder, backend, exe, env, meta)
    meta["device"] = device
    info["engines"][backend] = meta
    prompts = None
    previous = None
    ceiling = None
    for (stage, ctx), jobs in itertools.groupby(schedule, lambda job: job[:2]):
        key = f"{backend}-{mode}-{stage}-{ctx}"
        if ceiling and ctx >= ceiling and stage == "scan":
            print("Earlier step failed. Retaining successful results", flush=True)
            continue
        print(f"[{b.now()}] {key}  Starting llama-server", flush=True)
        log = folder / (key + ".txt")
        try:
            with i.local_server(exe, env, models, device, mode, log, ctx) as request:
                with request("/props", timeout=60) as f:
                    props = json.load(f)
                actual = props.get("default_generation_settings", {}).get("n_ctx")
                if actual is not None:
                    check(isinstance(actual, int) and actual >= ctx, f"Insufficient context {actual}/{ctx}")
                info["servers"][key] = dict(gpu=request.gpu_evidence, requested=ctx, reported=actual)
                if prompts is None:
                    prompts = make_prompts(request)
                    base = fingerprint({n: prompts[n] for n in (512, 2048, 16384)})
                    check(base == PREVIOUS, "Short prompt fingerprint differs from baseline")
                    sha = {n: fingerprint(p) for n, p in prompts.items()}
                    check(info.setdefault("prompt_sha256", sha) == sha, "Prompt fingerprint changed")
                warm = complete(request, prompts[512], 32, mode)
                print(f"Warmup complete,Decode {warm['decode_tps']:.2f} tok/s", flush=True)
                for _, _, n, out, rep, policy in jobs:
                    if ceiling and n > ceiling - 2048 and ctx > ceiling:
                        continue
                    tag = f"{backend}-{mode}-{n}-{out}-{rep}-{policy}"
                    reuse = policy == "reuse"
                    if reuse and (
                        not previous
                        or previous["policy"] != "prime"
                        or (previous["input"], previous["rep"]) != (n, rep)
                    ):
                        continue
                    print(f"[{b.now()}] {len(info['samples']) + 1}/{info['expected']}  {tag}", flush=True)
                    row = dict(
                        backend=backend,
                        mode=mode,
                        n_ctx=ctx,
                        input=n,
                        output=out,
                        policy=policy,
                        rep=rep,
                        stage=stage,
                        start=b.now(),
                        server=key,
                    )
                    try:
                        check(n + out < ctx, "No space left for output")
                        with Monitor(request, folder, tag) as monitor:
                            result = complete(request, prompts[n], out, mode, reuse)
                        row.update(result, **monitor.peaks(), end=b.now())
                        if reuse:
                            row.update(
                                ttft_saved_s=previous["ttft_s"] - row["ttft_s"],
                                wall_saved_s=previous["wall_s"] - row["wall_s"],
                                ttft_speedup=previous["ttft_s"] / row["ttft_s"],
                            )
                            if row["reply_sha256"] and previous["reply_sha256"]:
                                row["reply_match"] = row["reply_sha256"] == previous["reply_sha256"]
                        info["samples"].append(row)
                        previous = row
                        print(
                            f"  {n}/{out} {policy}  TTFT {row['ttft_s']:.3f}s  PP {round(row.get('prefill_tps') or 0, 2)}  TG {row['decode_tps']:.2f} tok/s  total {row['wall_s']:.2f}s  reused {row['cache_n']}  VRAM {row.get('peak_vram_gib', '?')} GiB",
                            flush=True,
                        )
                        print("SAMPLE " + json.dumps(row, separators=(",", ":")), flush=True)
                    except Exception as exc:
                        previous = None
                        info_error(info, tag, exc)
                        if not Path(f"/proc/{request.pid}").exists() or isinstance(
                            exc, (OSError, TimeoutError)
                        ):
                            raise
                    finally:
                        snapshot(folder, info)
        except Exception as exc:
            info_error(info, key, exc)
            if (
                ctx == 18432
                and stage == "scan"
                and not any(s["backend"] == backend for s in info["samples"])
            ):
                return
            if stage == "scan":
                ceiling = ctx
            elif ceiling is not None and ctx >= ceiling:
                break
        finally:
            snapshot(folder, info)


def main(profile, quant):
    profiles = PROFILES[profile]
    schedule = list(plan(profile == "scan"))
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    name = "Context-" + quant + "-8050S-" + stamp
    folder = b.BASE / "results" / name
    folder.mkdir(mode=0o700, parents=True)
    info = dict(
        main_quant=assets.QUANTS[quant],
        draft_quant="Q8_0",
        mode="stream",
        profile=profile,
        start=b.now(),
        status="running",
        samples=[],
        servers={},
        engines={},
        errors=[],
        protocol="A-256k-v1",
        expected=len(schedule) * len(profiles),
        plan=schedule,
        profiles=profiles,
        args=i.COMMON,
        temperature=0,
        seed=8050,
        ignore_eos=True,
        cache_ram=0,
        parallel=1,
        ctx_shift=False,
        poll_seconds=2,
        reference_sha256=PREVIOUS,
    )
    print(
        "A-256K / " + quant + " / expected",
        info["expected"],
        "measured requests. Checkpointing after every observation.",
        flush=True,
    )
    try:
        b.inventory(info)
        b.RELEASES.update(i.ENGINES)
        models = assets.models(quant)
        info["gguf"] = {"repo": i.REPO, "revision": i.REV, "sha256": assets.PINS[quant]}
        with tempfile.TemporaryDirectory(dir=b.BASE, prefix="ctx-runtime-") as td:
            b.EXTRACT_ROOT = Path(td)
            for backend, mode in profiles:
                try:
                    run_profile(folder, info, models, backend, mode, schedule)
                except Exception as exc:
                    info_error(info, backend + " " + mode, exc)
    except Exception as exc:
        info_error(info, "Setup", exc)
    finally:
        info["status"] = (
            "complete"
            if len(info["samples"]) == info["expected"]
            else ("partial" if info["samples"] else "failed")
        )
        info["end"] = b.now()
        snapshot(folder, info)
        dst = b.BASE / (name + ".zip")
        with zipfile.ZipFile(dst, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix in (".json", ".jsonl", ".txt", ".csv"):
                    z.writestr(f.name, b.protect(f.read_text("utf8", errors="replace")))
            for mod in ("bench", "inference", "telemetry", "tps_check", "context", "assets"):
                z.write(b.CODE / (mod + ".py"), "source/" + mod + ".py")
            z.write(b.CODE / "pins.json", "source/pins.json")
        print(dst)
        print((folder / "summary.txt").read_text("utf8"), flush=True)
    return 0 if info["status"] == "complete" else 2


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quant", choices=assets.QUANTS)
    parser.add_argument("--profile", choices=("rocm", "plain", "scan"), default="rocm")
    args = parser.parse_args()
    with assets.device_lock():
        raise SystemExit(main(args.profile, args.quant))
