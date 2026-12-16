"""Audit the public data using only Python's standard library."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "data/2026-12-16/platform"
CONTEXT = ROOT / "data/2026-12-16/context"
QUALITY = ROOT / "data/2026-12-17/quality"


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, details):
    if not condition:
        raise ValueError(details)


def platform():
    samples = read(PLATFORM / "samples.csv")
    check(Counter(r["os"] for r in samples) == {"Windows": 173, "Ubuntu": 173}, "platform samples")
    check(len({(r["os"], r["group"], r["trial"]) for r in samples}) == len(samples), "duplicate trial")
    for row in samples:
        check(float(row["decode_tok_s"]) > 0 and float(row["ttft_ms"]) > 0, row["group"])
        if row["draft"]:
            check(0 <= int(row["accepted"]) <= int(row["draft"]), row["group"])
    comp = read(PLATFORM / "compare.csv")
    check(len(comp) == 107 and len({r["group"] for r in comp}) == 35, "comparison groups")
    for row in comp:
        delta = (float(row["Ubuntu"]) / float(row["Windows"]) - 1) * 100
        check(abs(delta - float(row["change_pct"])) < 0.02, (row["group"], row["measurement"]))
    for row in read(PLATFORM / "acceptance.csv"):
        for os in ("Windows", "Ubuntu"):
            group = [r for r in samples if r["os"] == os and r["group"] == row["group"]]
            rate = 100 * sum(int(r["accepted"]) for r in group) / sum(int(r["draft"]) for r in group)
            check(abs(rate - float(row[os + "_pct"])) < 0.001, (os, row["group"]))
    check(len(read(PLATFORM / "ubuntu-micro.csv")) == 40, "microbenchmarks")
    check(len(read(PLATFORM / "ubuntu-telemetry.csv")) == 303, "platform telemetry")
    print("Platform    35 groups, 346 trials, 107 comparison rows")


def context():
    groups = read(CONTEXT / "groups.csv")
    rows = read(CONTEXT / "requests.csv")
    points = Counter()
    for quant in ("Q4", "Q8"):
        for r in read(CONTEXT / f"telemetry-{quant}.csv"):
            check(r["quant"] == quant, "unexpected telemetry file")
            points[quant, r["sample"]] += 1
    check(len(groups) == 28 and len(rows) == len(points) == 168, "request counts")
    check(sum(points.values()) == 11170, "telemetry rows")
    for r in rows:
        key = r["quant"], r["sample"]
        check(points[key] == int(r["sample_count"]), key)
        check(int(r["generated"]) == int(r["output"]), key)
        check(int(r["prompt_n"]) + int(r["cache_n"]) == int(r["input"]), key)
        check(0 <= int(r["accepted"]) <= int(r["draft_n"]), key)
        rate = 100 * int(r["accepted"]) / int(r["draft_n"])
        check(math.isclose(rate, float(r["acceptance_pct"])), key)
    for g in groups:
        for quant in ("Q4", "Q8"):
            sub = [r for r in rows if r["quant"] == quant and r["group_id"] == g["group_id"]]
            check(len(sub) == 3 and {r["rep"] for r in sub} == {"1", "2", "3"}, g["group_id"])
            check(all(r[k] == g[k] for r in sub for k in ("input", "output", "policy")), g["group_id"])
            for k in ("ttft_s", "wall_s", "decode_tps", "prefill_tps", "cache_pct", "acceptance_pct"):
                value = median(float(r[k]) for r in sub)
                check(math.isclose(value, float(g[quant + "_" + k])), (g["group_id"], quant, k))
        delta = (float(g["Q8_wall_s"]) / float(g["Q4_wall_s"]) - 1) * 100
        check(math.isclose(delta, float(g["Q8_vs_Q4_wall_s_pct"])), g["group_id"])
    load = read(CONTEXT / "load.csv")
    for r in load:
        check(int(r["points"]) == sum(v for (q, _), v in points.items() if q == r["quant"]), r["quant"])
    meta = json.loads((CONTEXT / "metadata.json").read_text())
    check(meta["weights_sha256"] == json.loads((ROOT / "linux/pins.json").read_text()), "weight digests")
    check(len(read(CONTEXT / "q4_control.csv")) == 18, "control rows")
    print("Context     28 groups, 168 requests, 11,170 telemetry samples")


def quality():
    rows = read(QUALITY / "questions.csv")
    check(Counter(r["suite"] for r in rows) == {"public": 90, "stress": 90}, "quality counts")
    check(len({(r["suite"], r["id"]) for r in rows}) == 180, "duplicate question")
    manifest = json.loads((QUALITY / "public_manifest.json").read_text())
    hashes = {s["id"]: s["question_hash"] for s in manifest["samples"]}
    check(
        hashes == {r["id"]: r["question_sha256"] for r in rows if r["suite"] == "public"}, "prompt hashes"
    )
    for row in rows:
        for q in ("Q4", "Q8"):
            check(0 <= int(row[q + "_accepted"]) <= int(row[q + "_draft"]), row["id"])
    scores = read(QUALITY / "scores.csv")
    check(len(scores) == 17, "quality breakdowns")
    for score in scores:
        scope = score["scope"]
        sub = [r for r in rows if r["suite"] == score["suite"]]
        if scope == "without R20":
            sub = [r for r in sub if r["id"] != "R20"]
        elif scope != "ALL":
            sub = [r for r in sub if r["group"] in scope.split("+")]
        field = {"original": "_pass", "Python last line": "_value_only", "array values": "_array_value"}[
            score["rule"]
        ]
        counts = Counter((int(r["Q4" + field]), int(r["Q8" + field])) for r in sub)
        same, a, b, neither = (counts[k] for k in ((1, 1), (1, 0), (0, 1), (0, 0)))
        expected = dict(n=len(sub), both=same, Q4=same + a, Q8=same + b, only4=a, only8=b, neither=neither)
        check(all(int(score[k]) == v for k, v in expected.items()), (scope, field, expected))
        p = min(1, 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))
        check(math.isclose(p, float(score["exact_p"])), (scope, "paired exact test"))
    print("Quality     180 pairs, 360 grades, 17 score breakdowns")


if __name__ == "__main__":
    platform()
    context()
    quality()
