"""Re-run the two paired quality suites. No model replies written to disk."""

import argparse
import collections
import json
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import assets
import bench
import cases
import prepare
import stress
from inference import check
from scenarios import request_chat


def public_tasks():
    path = prepare.CACHE / "questions.jsonl"
    if not path.is_file():
        raise FileNotFoundError("Run linux/quality/prepare.py first.")
    manifest = json.loads((prepare.CACHE / "manifest.json").read_text())
    check(
        manifest["protocol"] == cases.PROTOCOL
        and manifest["datasets"] == prepare.SOURCES
        and bench.sha(path) == manifest["questions_sha256"],
        "Dataset hash mismatch",
    )
    tasks = prepare.validate([json.loads(s) for s in path.read_text(encoding="utf8").splitlines()])
    check([t["id"] for t in tasks] == [t["id"] for t in manifest["samples"]], "Question order changed")
    return tasks


def measure(request, task, ctx):
    data, wall = request_chat(request, [dict(role="user", content=task["question"])], task["limit"])
    choice, usage = data["choices"][0], data["usage"]
    message = choice["message"]
    text = (message.get("content") or "").strip()
    timings = data.get("timings", {})
    n = usage["prompt_tokens"]
    check(0 < n <= ctx - task["limit"] and not data.get("truncated"), "Truncated or invalid question")
    check(
        not message.get("reasoning_content") and not message.get("reasoning") and "<think>" not in text,
        "Unexpected reasoning trace",
    )
    if "nominal_k" in task:
        target = 1024 * task["nominal_k"]
        check(abs(n - target) < max(190, target * 0.02), "Unexpected retrieval length")
    check(timings.get("cache_n") == 0, "Cached input")
    return text, dict(
        input=n,
        output=usage["completion_tokens"],
        finish=choice["finish_reason"],
        wall_s=wall,
        cache=timings["cache_n"],
        draft=timings.get("draft_n"),
        accepted=timings.get("draft_n_accepted"),
    )


def evaluate(suite):
    grader = cases if suite == "public" else stress
    folder = bench.BASE / "results" / (suite + "-" + secrets.token_hex(6))
    folder.mkdir(parents=True, mode=0o700)
    print("Results:", folder)
    info = dict(
        mode="stream",
        suite=suite,
        protocol=grader.PROTOCOL,
        status="running",
        thinking=False,
        seed=8050,
        temperature=0,
        mtp_max=3,
        parallel=1,
        loads=[],
    )
    stages = [("Q4", "main"), ("Q8", "main")]
    tasks = {"main": public_tasks() if suite == "public" else stress.small(), "long": []}
    if suite == "stress":
        stages.extend([("Q8", "long"), ("Q4", "long")])
    sizes, rows = {}, []
    with assets.runtime(folder, info) as server:
        for quant, stage in stages:
            ctx = 264192 if stage == "long" else 67584
            label = quant + "-" + stage
            with server(quant, "mtp", ctx, label) as request:
                with request("/props", timeout=60) as f:
                    actual = json.load(f).get("default_generation_settings", {}).get("n_ctx")
                check(actual is None or actual >= ctx, "Insufficient context")
                info["loads"].append(dict(block=label, gpu=request.gpu_evidence, ctx=actual))
                warm, stats = measure(
                    request,
                    dict(question="Return exactly the single word OK without extra text.", limit=96),
                    ctx,
                )
                check(warm and stats["finish"] == "stop", "Failed warmup")

                def tokens(s):
                    with request("/tokenize", dict(content=s, add_special=False), timeout=240) as f:
                        return len(json.load(f)["tokens"])

                group = tasks[stage]
                if suite == "stress" and len(group) in (0, 80):
                    group.extend(
                        stress.longcase(j, tokens) for j in (range(8, 10) if stage == "long" else range(8))
                    )
                for task in group:
                    answer, row = measure(request, task, ctx)
                    code = task["id"]
                    check(sizes.setdefault(code, row["input"]) == row["input"], "Input length changed")
                    ok, relaxed, reason = grader.grade(task, answer, row["finish"])
                    row.update(
                        id=code,
                        quant=quant,
                        group=task["group"],
                        question_hash=cases.digest(task["question"]),
                        limit=task["limit"],
                        passed=ok,
                        relaxed=relaxed,
                        reason=reason,
                    )
                    rows.append(row)
                    bench.write(folder / "scores.json", rows)
                    bench.write(folder / "run.json", info)
                    print(f"{len(rows):3}/180 {quant} {code} {reason}", flush=True)
    check(len(sizes) == 90 and len({(r["quant"], r["id"]) for r in rows}) == 180, "Incomplete suite")
    info.update(
        status="complete", totals=dict(collections.Counter(r["quant"] for r in rows if r["passed"]))
    )
    bench.write(folder / "run.json", info)
    for q in ("Q4", "Q8"):
        print(q, info["totals"].get(q, 0), "/ 90")
        if suite == "public":
            filtered = sum(r["passed"] for r in rows if r["quant"] == q and r["id"] != "R20")
            print(q, "excluding ambiguous R20", filtered, "/ 89")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("public", "stress"))
    args = parser.parse_args()
    with assets.device_lock():
        evaluate(args.suite)
