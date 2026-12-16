"""Paired plain vs three-token MTP on four real-world task types."""

import argparse
import hashlib
import json
import math
import re
import secrets
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assets
import bench as b
import scenario_report as report
from inference import check
from workloads import CTX, WARMUP, fingerprint, make_tasks

PROTOCOL = "qwen4-workloads-v1"
SOURCES = (
    "assets.py",
    "bench.py",
    "inference.py",
    "pins.json",
    "scenarios.py",
    "scenario_report.py",
    "telemetry.py",
    "tps_check.py",
    "workloads.py",
)
CONFIGS = (("Q4", "plain"), ("Q4", "mtp"), ("Q8", "mtp"), ("Q8", "plain"))


def schedule(rounds):
    # Alternate off/on order per quantization and rotate the first quantization.
    for rep in range(1, rounds + 1):
        configs = [CONFIGS, CONFIGS[::-1], CONFIGS[2:] + CONFIGS[:2]][rep - 1]
        for quant, mode in configs:
            yield rep, quant, mode


def request_chat(request, messages, limit):
    payload = dict(
        model="Qwen4-35B-A3B",
        messages=messages,
        stream=False,
        max_tokens=limit,
        temperature=0,
        seed=8050,
        id_slot=0,
        cache_prompt=False,
        ignore_eos=False,
        chat_template_kwargs={"enable_thinking": False},
    )
    start = time.perf_counter()
    with request("/v1/chat/completions", payload, timeout=3600) as response:
        data = json.load(response)
    return data, time.perf_counter() - start


def rate(timing, stage, count):
    value = timing.get(stage + "_per_second")
    if value is None:
        elapsed = timing.get(stage + "_ms", 0)
        check(elapsed > 0, f"Missing {stage} timing in llama-server response")
        value = count * 1000 / elapsed
    check(math.isfinite(value) and value > 0, f"Invalid {stage} rate")
    return value


def extract(data, wall, mode, limit):
    choice = data["choices"][0]
    finish = choice["finish_reason"]
    msg = choice["message"]
    text = msg.get("content") or ""
    check(finish in ("stop", "length") and text.strip(), "Empty or unfinished reply")
    check(
        not (msg.get("reasoning_content") or msg.get("reasoning") or "<think>" in text),
        "Reasoning was not disabled",
    )
    inp, out = (data["usage"][k] for k in ("prompt_tokens", "completion_tokens"))
    timing = data.get("timings") or {}
    check(
        not data.get("truncated") and 0 < out <= limit and 0 < inp <= CTX - limit,
        "Prompt or answer outside the requested window",
    )
    check(
        timing.get("cache_n") == 0 and timing.get("prompt_n") == inp, "Cache hit or prompt count mismatch"
    )
    check(timing.get("predicted_n") == out, "Output count mismatch")
    check(math.isfinite(wall) and wall > 0, "Invalid request time")
    draft = timing.get("draft_n", 0)
    accepted = timing.get("draft_n_accepted", 0 if not draft else None)
    check(type(draft) is int and type(accepted) is int and 0 <= accepted <= draft, "Invalid draft counts")
    check((draft > 0) == (mode == "mtp"), "Draft counters do not match requested mode")
    return dict(
        input=inp,
        output=out,
        finish=finish,
        wall_s=wall,
        cache_n=0,
        prefill_tps=rate(timing, "prompt", inp),
        decode_tps=rate(timing, "predicted", out),
        draft_n=draft,
        accepted=accepted,
        acceptance_pct=100 * accepted / draft if draft else None,
        response_sha256=hashlib.sha256(text.encode("utf8")).hexdigest(),
    )


def persist(folder, info, rows):
    info["received"] = len(rows)
    info["updated"] = b.now()
    b.write(folder / "observations.json", rows)
    b.write(folder / "run.json", info)


def validate_resume(rows, tasks, rounds):
    expected = {(q, m, t["id"], r): t for r, q, m in schedule(rounds) for t in tasks}
    done = set()
    sizes = {}
    for row in rows:
        k = report.key(row)
        check(k in expected and k not in done, "Unknown or duplicate checkpoint row")
        task = expected[k]
        check(
            all(row[f] == task[f] for f in ("prompt_sha256", "limit", "lang", "scene", "target")),
            "Checkpoint has a different prompt or settings",
        )
        check(sizes.setdefault(row["id"], row["input"]) == row["input"], "Prompt length changed")
        done.add(k)
    return done, sizes


def execute(folder, info, rows, stop, setup=assets.runtime):
    tasks = None
    done, sizes = set(), {}
    with setup(folder, info) as server:
        for rep, quant, mode in schedule(info["rounds"]):
            if stop.exists():
                raise InterruptedError("Stopped between requests")
            if tasks is not None and all((quant, mode, t["id"], rep) in done for t in tasks):
                continue
            label = f"r{rep}-{quant}-{mode}"
            print(f"Loading {label} on ROCm", flush=True)
            with server(quant, mode, CTX, label) as request:
                with request("/props", timeout=60) as f:
                    ctx = json.load(f).get("default_generation_settings", {}).get("n_ctx")
                check(ctx is None or ctx >= CTX, "Insufficient server context")
                info["loads"].append(dict(block=label, gpu=request.gpu_evidence, ctx=ctx))
                if tasks is None:

                    def tokenize(text):
                        with request("/tokenize", dict(content=text, add_special=False), timeout=180) as f:
                            return len(json.load(f)["tokens"])

                    tasks = make_tasks(tokenize)
                    check(len(tasks) == 16 and len({t["id"] for t in tasks}) == 16, "Task plan mismatch")
                    check(
                        info.setdefault("tasks_sha256", fingerprint(tasks)) == fingerprint(tasks),
                        "Prompts differ from the checkpoint",
                    )
                    b.write(folder / "prompts.json", tasks)
                    done, sizes = validate_resume(rows, tasks, info["rounds"])
                data, elapsed = request_chat(request, WARMUP, 128)
                extract(data, elapsed, mode, 128)
                persist(folder, info, rows)
                ordered = tasks[(rep - 1) * 5 :] + tasks[: (rep - 1) * 5]
                for task in ordered:
                    k = quant, mode, task["id"], rep
                    if k in done:
                        continue
                    if stop.exists():
                        raise InterruptedError("Stopped between requests")
                    data, elapsed = request_chat(request, task["messages"], task["limit"])
                    row = {k: v for k, v in task.items() if k != "messages"}
                    row.update(rep=rep, quant=quant, mode=mode)
                    row.update(extract(data, elapsed, mode, task["limit"]))
                    n = row["input"]
                    check(
                        n == sizes.setdefault(task["id"], n), "Input lengths differ across configurations"
                    )
                    if task["target"]:
                        check(
                            abs(n - task["target"]) < max(256, task["target"] * 0.035),
                            "Summary size outside tolerance",
                        )
                    rows.append(row)
                    done.add(k)
                    persist(folder, info, rows)
                    print(
                        f"[{len(rows):3}/{info['expected']}] {label:12} {task['id']:10} "
                        f"{n}/{row['output']}  {row['decode_tps']:.2f} t/s  "
                        f"accepted {row['accepted']}/{row['draft_n']}  {row['finish']}",
                        flush=True,
                    )
    check(
        len(rows) == info["expected"] and len(report.pairs(rows)) * 2 == len(rows), "Incomplete experiment"
    )


def run(job, rounds, setup=assets.runtime):
    check(bool(re.fullmatch(r"task-[A-Za-z0-9]{8,24}", job)), "Invalid job ID")
    folder = b.BASE / "results" / job
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    check(not folder.is_symlink() and folder.resolve().is_relative_to(b.BASE), "Invalid result directory")
    stop = b.BASE / (job + ".stop")
    state = folder / "run.json"
    rows_path = folder / "observations.json"
    config = dict(
        protocol=PROTOCOL,
        rounds=rounds,
        expected=64 * rounds,
        seed=8050,
        temperature=0,
        thinking=False,
        ignore_eos=False,
        ctx=CTX,
        parallel=1,
        cache_prompt=False,
        mode="stream",
        mtp_max=3,
        backend="ROCm",
        source_sha256={s: b.sha(b.CODE / s) for s in SOURCES},
    )
    if state.exists():
        info = json.loads(state.read_text())
        check(all(info.get(k) == v for k, v in config.items()), "Protocol or code changed. Use a new job.")
        rows = json.loads(rows_path.read_text())
    else:
        info = dict(**config, start=b.now(), loads=[])
        rows = []
    info.update(status="running", error="")
    persist(folder, info, rows)
    try:
        if len(rows) == info["expected"]:
            tasks = json.loads((folder / "prompts.json").read_text(encoding="utf8"))
            check(fingerprint(tasks) == info["tasks_sha256"], "Saved prompts changed")
            validate_resume(rows, tasks, rounds)
        else:
            execute(folder, info, rows, stop, setup)
        check(len(report.pairs(rows)) * 2 == info["expected"], "Unpaired observations")
        info["status"] = "complete"
    except (KeyboardInterrupt, InterruptedError):
        info.update(status="stopped", error="Stopped by request. Saved completed observations.")
    except Exception as exc:
        info.update(
            status="partial" if rows else "failed",
            error=b.protect(f"{type(exc).__name__}: {str(exc)[:450]}"),
        )
    persist(folder, info, rows)
    print(report.build(folder, info, rows), flush=True)
    dst = b.BASE / (job + ".zip")
    tmp = dst.with_suffix(".zip.writing")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in (
            "observations.json",
            "run.json",
            "summary.csv",
            "paired.csv",
            "requests.csv",
            "by_prompt.csv",
            "report.html",
            "summary.txt",
            "prompts.json",
        ):
            if (folder / file).is_file():
                z.write(folder / file, file)
        for name in SOURCES:
            z.write(b.CODE / name, "source/" + name)
    tmp.replace(dst)
    print("ARCHIVE", dst.name, b.sha(dst), flush=True)
    return 0 if info["status"] == "complete" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--job", default="task-" + secrets.token_hex(6), help="Use the same ID to continue a run"
    )
    parser.add_argument("--rounds", type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    print("Job:", args.job, flush=True)
    check(bool(re.fullmatch(r"task-[A-Za-z0-9]{8,24}", args.job)), "Invalid job ID")
    marker = b.BASE / (args.job + ".stop")
    try:
        with assets.device_lock(marker):
            raise SystemExit(run(args.job, args.rounds))
    except InterruptedError:
        print("Stopped before the GPU became available.")
        raise SystemExit(2)
