"""Command line for the hardware-neutral benchmark core.

    python3 -I localbench/run.py env                      environment manifest of this host
    python3 -I localbench/run.py plan --profile P --backend B --model M --models-dir DIR
    python3 -I localbench/run.py load --port N --mode closed --concurrency 4 --duration 180 --out DIR
    python3 -I localbench/run.py load --port N --mode open --rate 0.3 --duration 600 --out DIR
    python3 -I localbench/run.py single --profile P --backend B --model M --out DIR
    python3 -I localbench/run.py sweep --profile P --backend B --model M --out DIR
    python3 -I localbench/run.py report DIR               recompute the summary from stored records

`single` fetches and verifies the pinned engine and weights, launches the server, proves where
the model was placed and runs the fixed single-user requests.

`load` measures a server that is already running, on any vendor. It writes requests.jsonl,
telemetry.jsonl and summary.json and stores no reply text.
"""

import argparse
import json
import secrets
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import client
import config
import engine
import env
import load
import metrics
import sensors

PROTOCOL = "localbench/0.1"
# Example interactive standard for the 2048 / 256 request. A product assumption, not a finding.
INTERACTIVE = {"time_to_first_output_token": 3.0, "inter_token_latency": 0.080, "request_latency": 25.0}
WORDS = "alpha bench median sample token vector result record window buffer latency queue".split()


def call(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def filler(port, tokens, salt=0):
    """Text that the server tokenizer counts as exactly `tokens` tokens, before the chat template."""
    text = " ".join(f"{WORDS[(i + salt) % len(WORDS)]} {(i * 7919 + salt) % 10000}" for i in range(tokens))
    ids = call(port, "/tokenize", {"content": text})["tokens"][:tokens]
    if len(ids) < tokens:
        raise RuntimeError("Could not build a prompt of the requested length")
    return call(port, "/detokenize", {"tokens": ids})["content"]


def cmd_plan(a):
    cell = config.cell(a.profile, a.backend, a.model, {"slots": a.slots, "slot_context": a.slot_context})
    mod = config.model(a.model)
    first = Path(a.models_dir) / mod["files"][0]["path"]
    cell["server_args"] = config.server_args(first, cell["device_prefix"] + "0", cell["identity"]["threads"], a.port, cell["identity"]["server"])
    cell["note"] = "Device index 0 is a placeholder. Resolve it with --list-devices and device_match before a measured run."
    json.dump(cell, sys.stdout, indent=2)
    print()


def cmd_load(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    body = filler(a.port, a.input_tokens)
    nonce = secrets.token_hex(4)

    def send(index, due):
        # A distinct first line per request keeps any prefix cache from matching.
        messages = [{"role": "user", "content": f"Request {nonce}-{index}.\n{body}\nContinue the list."}]
        payload = client.chat_payload(messages, a.output_tokens, config.SAMPLING, ignore_eos=True)
        return client.stream_chat("127.0.0.1", a.port, payload, timeout=a.timeout, scheduled=due)

    send(-1, None)  # one unrecorded request so the first measured one does not pay first-use costs
    run = {"protocol": PROTOCOL, "run_id": time.strftime("%Y%m%d-%H%M%S-") + nonce, "mode": a.mode, "config_digest": a.config_digest, "input_tokens_before_template": a.input_tokens, "max_tokens": a.output_tokens, "seed": a.seed}
    with sensors.record(out / "telemetry.jsonl", a.telemetry, a.telemetry_interval) as sensor:
        if a.mode == "closed":
            run.update(concurrency=a.concurrency, duration=a.duration, warmup=a.warmup)
            records = load.closed_loop(send, a.concurrency, a.duration, a.warmup)
            window = None
        else:
            arrivals = load.poisson_arrivals(a.rate, a.duration, a.seed)
            run.update(rate=a.rate, duration=a.duration, planned_requests=len(arrivals))
            records = load.open_loop(send, arrivals, drain_timeout=a.timeout)
            window = a.duration
    run["telemetry"] = sensor
    with (out / "requests.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps({"run_id": run["run_id"], **r}) + "\n")
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    report(out, window)


# Input / output tokens of the fixed single-user requests. Input includes the chat template.
TIERS = ((512, 128), (2048, 256), (2048, 1024), (16384, 128))


def ask(port, messages, limit, timeout=3600, slot=0):
    payload = client.chat_payload(messages, limit, config.SAMPLING, ignore_eos=True, slot=slot)
    return client.stream_chat("127.0.0.1", port, payload, timeout=timeout)


def exact_prompt(port, target, overhead, salt=0):
    """Messages whose length after the chat template is exactly `target` tokens."""
    size = target - overhead
    for _ in range(6):
        messages = [{"role": "user", "content": filler(port, size, salt)}]
        got = ask(port, messages, 1).get("input_sequence_length")
        if got == target:
            return messages
        if not isinstance(got, int):
            break
        size -= got - target
    raise engine.CellFailure("untested", f"could not build a prompt of exactly {target} tokens")


def judge(record, inp, out):
    """Turn a transport-level success into a protocol-level one, or name why it is not."""
    if not record["ok"]:
        return record
    server = record.get("server") or {}
    problem = None
    if server.get("cache_n"):
        problem = "cache_contamination"
    elif record["output_sequence_length"] != out or record["finish_reason"] != "length":
        problem = "truncated"
    elif record["input_sequence_length"] != inp or server.get("prompt_n", inp) != inp:
        problem = "answer_check_failed"
    if problem:
        record.update(ok=False, failure=problem)
    return record


def cmd_single(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cell = config.cell(a.profile, a.backend, a.model)
    prof, mod = config.profile(a.profile), config.model(a.model)
    eng, build = config.engine_build(prof, a.backend)
    run = {"protocol": PROTOCOL, "run_id": time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4), "mode": "single", "config_digest": cell["config_digest"], "cell": cell["identity"], "tiers": [list(t) for t in TIERS], "repetitions": a.reps, "status": "complete", "failure": None}
    run["environment"] = env.collect(engine.HOME if engine.HOME.is_dir() else Path.home())
    records = []
    try:
        with engine.exclusive(a.lock):
            exe = engine.engine_binary(eng, build, a.search, a.offline)
            child_env = engine.runtime_env(exe, a.backend, a.rocm_runtime)
            device = config.choose_device(engine.list_devices(exe, child_env), cell["device_prefix"], cell["device_match"])
            weights, _ = engine.model_files(a.model, mod, a.search, a.offline)
            args = config.server_args(weights, device, cell["identity"]["threads"], a.port, cell["identity"]["server"])
            with engine.launch(exe, args, child_env, out / "server.log", a.port, a.startup_timeout) as started:
                run["startup_seconds_warm_or_cold_unknown"] = started["startup_seconds"]
                run["evidence"] = proof = engine.evidence((out / "server.log").read_text(errors="replace"), device)
                if proof["verdict"] in ("unexpected_fallback", "out_of_memory"):
                    raise engine.CellFailure(proof["verdict"], "see evidence")
                probe = ask(a.port, [{"role": "user", "content": filler(a.port, 64)}], 1)
                if not probe["ok"]:
                    raise engine.CellFailure(probe["failure"], "probe request failed")
                overhead = probe["input_sequence_length"] - 64
                warm = exact_prompt(a.port, 512, overhead, salt=5)
                for _ in range(2):  # warm-up on a different prompt, never recorded
                    ask(a.port, warm, 32)
                prompts = {inp: exact_prompt(a.port, inp, overhead) for inp in sorted({t[0] for t in TIERS})}
                with sensors.record(out / "telemetry.jsonl", prof["telemetry"], a.telemetry_interval) as sensor:
                    origin = time.perf_counter()
                    for rep in range(1, a.reps + 1):
                        shift = (rep - 1) % len(TIERS)
                        for inp, limit in TIERS[shift:] + TIERS[:shift]:  # rotate so no tier always runs first
                            r = judge(ask(a.port, prompts[inp], limit), inp, limit)
                            r["start"], r["end"] = r["start"] - origin, r["end"] - origin
                            r.update(run_id=run["run_id"], tier=f"{inp}/{limit}", rep=rep, order=len(records))
                            records.append(r)
                            print(f"rep {rep} {inp}/{limit} {'ok' if r['ok'] else r['failure']} {r.get('request_latency', 0):.2f}s", flush=True)
                run["telemetry"] = sensor
    except (engine.CellFailure, ValueError) as exc:
        # A cell that cannot run is a result. It is recorded, never replaced by another backend.
        run.update(status="failed", failure=getattr(exc, "kind", "untested"), failure_detail=str(exc))
    with (out / "requests.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
    report(out)
    return 0 if run["status"] == "complete" else 1


LEVELS = (1, 2, 4, 8, 16, 32)
SWEEP_REQUEST = (2048, 256)


def cmd_sweep(a):
    """Closed-loop concurrency scan. One server launch per level, with as many slots as clients."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    prof, mod = config.profile(a.profile), config.model(a.model)
    eng, build = config.engine_build(prof, a.backend)
    inp, limit = SWEEP_REQUEST
    run = {"protocol": PROTOCOL, "run_id": time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4), "mode": "sweep", "profile": a.profile, "backend": a.backend, "model": a.model, "request": [inp, limit], "duration": a.duration, "warmup": a.warmup, "levels": {}, "status": "complete", "failure": None}
    run["environment"] = env.collect(engine.HOME if engine.HOME.is_dir() else Path.home())
    records = []
    try:
        with engine.exclusive(a.lock):
            exe = engine.engine_binary(eng, build, a.search, a.offline)
            child_env = engine.runtime_env(exe, a.backend, a.rocm_runtime)
            base = config.cell(a.profile, a.backend, a.model)
            device = config.choose_device(engine.list_devices(exe, child_env), base["device_prefix"], base["device_match"])
            weights, _ = engine.model_files(a.model, mod, a.search, a.offline)
            for level in a.levels:
                cell = config.cell(a.profile, a.backend, a.model, {"slots": level, "slot_context": a.slot_context})
                entry = run["levels"][str(level)] = {"config_digest": cell["config_digest"], "server": cell["identity"]["server"], "status": "complete", "failure": None}
                log = out / f"server-c{level}.log"
                args = config.server_args(weights, device, cell["identity"]["threads"], a.port, cell["identity"]["server"])
                try:
                    with engine.launch(exe, args, child_env, log, a.port, a.startup_timeout):
                        entry["evidence"] = proof = engine.evidence(log.read_text(errors="replace"), device)
                        if proof["verdict"] in ("unexpected_fallback", "out_of_memory"):
                            raise engine.CellFailure(proof["verdict"], "see evidence")
                        probe = ask(a.port, [{"role": "user", "content": filler(a.port, 64)}], 1)
                        if not probe["ok"]:
                            raise engine.CellFailure(probe["failure"], "probe request failed")
                        prompt = exact_prompt(a.port, inp, probe["input_sequence_length"] - 64)
                        send = lambda index, due: judge(ask(a.port, prompt, limit, a.timeout, slot=None), inp, limit)
                        with sensors.record(out / f"telemetry-c{level}.jsonl", prof["telemetry"], a.telemetry_interval) as sensor:
                            rows = load.closed_loop(send, level, a.duration, a.warmup)
                        entry["telemetry"] = sensor
                except engine.CellFailure as exc:
                    # Higher levels need more memory than this one, so the scan stops at the first failure.
                    entry.update(status="failed", failure=exc.kind, failure_detail=str(exc))
                    print(f"concurrency {level} failed: {exc}", flush=True)
                    break
                for r in rows:
                    r.update(run_id=run["run_id"], concurrency=level)
                records += rows
                print(f"concurrency {level}: {sum(r['ok'] and not r['warmup'] for r in rows)} valid measured requests", flush=True)
    except (engine.CellFailure, ValueError) as exc:
        run.update(status="failed", failure=getattr(exc, "kind", "untested"), failure_detail=str(exc))
    with (out / "requests.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n")
    report(out)
    return 0 if run["status"] == "complete" else 1


def peaks(path):
    """Extremes of the memory counters over the run. Sampled, so short spikes can be missed."""
    path, high, low = Path(path), {}, {}
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        for key, value in json.loads(line).items():
            if key.endswith(("vram_used_bytes", "gtt_used_bytes", "memory_used_bytes")):
                high[key] = max(high.get(key, 0), value)
            elif key in ("MemAvailable_bytes", "SwapFree_bytes"):
                low[key] = min(low.get(key, value), value)
    return {"max": high, "min": low}


ENERGY = {"status": "untested", "reason": "no outlet power meter; sensor readings are in telemetry.jsonl and are not whole-system power"}


def report(folder, window=None):
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    records = [json.loads(l) for l in (folder / "requests.jsonl").read_text().splitlines()]
    doc = {"run": {k: v for k, v in run.items() if k != "environment"}}
    if run["mode"] == "single":
        doc["tiers"] = {}
        for tier in dict.fromkeys(r["tier"] for r in records):
            rows = [r for r in records if r["tier"] == tier]
            agg = metrics.aggregate(rows)
            good = [r for r in rows if r["ok"]]
            doc["tiers"][tier] = {
                "request_count": agg["request_count"],
                "failures": agg["failures"],
                **{k: agg[k] for k in ("time_to_first_token", "request_latency", "inter_token_latency", "output_token_throughput_per_user")},
                "server_prefill_tokens_per_second": metrics.summary((r.get("server") or {}).get("prompt_per_second") for r in good),
                "server_decode_tokens_per_second": metrics.summary((r.get("server") or {}).get("predicted_per_second") for r in good),
            }
    elif run["mode"] == "sweep":
        doc["levels"] = {}
        for level, entry in run["levels"].items():
            rows = [r for r in records if r["concurrency"] == int(level)]
            doc["levels"][level] = row = {"status": entry["status"], "failure": entry["failure"], "config_digest": entry["config_digest"]}
            if rows:
                agg = metrics.aggregate(rows)
                row["aggregate"] = {k: agg[k] for k in ("request_count", "error_request_count", "failures", "benchmark_duration", "request_throughput", "output_token_throughput", "time_to_first_token", "inter_token_latency", "request_latency", "output_token_throughput_per_user")}
                row["interactive_example"] = metrics.goodput(rows, INTERACTIVE)
                row["memory"] = peaks(folder / f"telemetry-c{level}.jsonl")
    else:
        if window is None and run["mode"] == "open":
            window = run["duration"]
        doc["aggregate"] = metrics.aggregate(records)
        doc["interactive_example"] = metrics.goodput(records, INTERACTIVE, window, from_arrival=run["mode"] == "open")
        if run["mode"] == "open":
            doc["backlog_by_third"] = load.backlog(records, run["duration"])
    doc["memory"] = peaks(folder / "telemetry.jsonl")
    doc["energy"] = ENERGY
    (folder / "summary.json").write_text(json.dumps(doc, indent=2) + "\n")
    json.dump(doc, sys.stdout, indent=2)
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("env")
    e.add_argument("--path", default=str(Path.home()))
    p = sub.add_parser("plan")
    p.add_argument("--profile", required=True)
    p.add_argument("--backend", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--models-dir", default="MODELS")
    p.add_argument("--slots", type=int, default=config.BASELINE["slots"])
    p.add_argument("--slot-context", type=int, default=config.BASELINE["slot_context"])
    p.add_argument("--port", type=int, default=18080)
    l = sub.add_parser("load")
    l.add_argument("--port", type=int, required=True)
    l.add_argument("--mode", choices=["closed", "open"], required=True)
    l.add_argument("--out", required=True)
    l.add_argument("--concurrency", type=int, default=1)
    l.add_argument("--rate", type=float, help="open loop: mean arrivals per second")
    l.add_argument("--duration", type=float, default=180)
    l.add_argument("--warmup", type=float, default=60)
    l.add_argument("--input-tokens", type=int, default=2048)
    l.add_argument("--output-tokens", type=int, default=256)
    l.add_argument("--timeout", type=float, default=600)
    l.add_argument("--seed", type=int, default=8050)
    l.add_argument("--telemetry", choices=sorted(sensors.PROVIDERS), default="none")
    l.add_argument("--telemetry-interval", type=float, default=1.0)
    l.add_argument("--config-digest", default=None, help="digest printed by `plan` for the server under test")
    g = sub.add_parser("single")
    g.add_argument("--profile", required=True)
    g.add_argument("--backend", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--reps", type=int, default=5)
    g.add_argument("--port", type=int, default=18080)
    g.add_argument("--search", action="append", default=[], help="directory with already downloaded archives or weights; repeatable")
    g.add_argument("--rocm-runtime", help="extracted ROCm distribution, needed by the rocm backend")
    g.add_argument("--lock", action="append", default=[], help="extra lock file shared with other GPU jobs; repeatable")
    g.add_argument("--offline", action="store_true", help="fail instead of downloading")
    g.add_argument("--startup-timeout", type=float, default=600)
    g.add_argument("--telemetry-interval", type=float, default=1.0)
    w = sub.add_parser("sweep")
    for flag in ("--profile", "--backend", "--model", "--out"):
        w.add_argument(flag, required=True)
    w.add_argument("--levels", type=lambda v: [int(x) for x in v.split(",")], default=list(LEVELS))
    w.add_argument("--slot-context", type=int, default=4096)
    w.add_argument("--duration", type=float, default=180)
    w.add_argument("--warmup", type=float, default=60)
    w.add_argument("--timeout", type=float, default=900)
    w.add_argument("--port", type=int, default=18080)
    w.add_argument("--search", action="append", default=[])
    w.add_argument("--rocm-runtime")
    w.add_argument("--lock", action="append", default=[])
    w.add_argument("--offline", action="store_true")
    w.add_argument("--startup-timeout", type=float, default=600)
    w.add_argument("--telemetry-interval", type=float, default=1.0)
    r = sub.add_parser("report")
    r.add_argument("folder")
    a = parser.parse_args()
    if a.command == "env":
        json.dump(env.collect(Path(a.path)), sys.stdout, indent=2, ensure_ascii=False)
        print()
    elif a.command == "plan":
        cmd_plan(a)
    elif a.command == "load":
        if a.mode == "open" and not a.rate:
            parser.error("--rate is required for open loop")
        cmd_load(a)
    elif a.command == "single":
        sys.exit(cmd_single(a))
    elif a.command == "sweep":
        sys.exit(cmd_sweep(a))
    else:
        report(a.folder)


if __name__ == "__main__":
    main()
