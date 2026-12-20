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


def workloads():
    """Check the trial matrix and recompute all published pairs and medians."""
    folder = ROOT / "data/2026-12-17/workloads"
    info = json.loads((folder / "metadata.json").read_text())
    runs = read(folder / "requests.csv")
    pairs = read(folder / "paired.csv")
    check(len(runs) == info["received"] == 192 and len(pairs) == 96, "workload counts")
    check(info["weights"] == json.loads((ROOT / "linux/pins.json").read_text()), "workload weights")
    trials, prompts = {}, {}
    limits = {"chat": 512, "code": 1024, "writing": 1024, "summary": 768}
    for r in runs:
        scene, n = r["id"].split("-")
        key = (r["quant"], r["id"], r["rep"], r["mode"])
        check(scene == r["scene"] and n in "1234" and len(n) == 1, key)
        check(r["quant"] in ("Q4", "Q8") and r["mode"] in ("plain", "mtp"), key)
        check(r["rep"] in ("1", "2", "3") and key not in trials, key)
        trials[key] = r
        spec = (r["input"], r["prompt_sha256"], r["lang"], r["limit"], r["target"])
        check(prompts.setdefault(r["id"], spec) == spec and int(r["limit"]) == limits[scene], key)
        check(r["cache_n"] == "0" and 0 < int(r["output"]) <= limits[scene], key)
        check(r["finish"] in ("stop", "length"), key)
        check(all(0 < float(r[k]) < math.inf for k in ("wall_s", "prefill_tps", "decode_tps")), key)
        draft, accepted = int(r["draft_n"]), int(r["accepted"])
        check(0 <= accepted <= draft and (draft > 0) == (r["mode"] == "mtp"), key)
        if draft:
            check(math.isclose(float(r["acceptance_pct"]), 100 * accepted / draft), key)
        else:
            check(not r["acceptance_pct"], key)
    check(len(prompts) == 16 and len({v[1] for v in prompts.values()}) == 16, "unique prompts")
    seen = set()
    for p in pairs:
        key = (p["quant"], p["id"], p["rep"])
        check(key not in seen, key)
        seen.add(key)
        off, on = (trials[key + (mode,)] for mode in ("plain", "mtp"))
        for r in (off, on):
            check(all(p[k] == r[k] for k in ("scene", "lang", "target", "input", "limit")), key)
            for k in ("decode_tps", "wall_s", "finish", "output", "prefill_tps"):
                check(p[r["mode"] + "_" + k] == r[k], key)
        check(all(p[k] == on[k] for k in ("accepted", "draft_n", "acceptance_pct")), key)
        check(math.isclose(float(p["speedup"]), float(on["decode_tps"]) / float(off["decode_tps"])), key)
        check(math.isclose(float(p["wall_saved_s"]), float(off["wall_s"]) - float(on["wall_s"])), key)
        check(p["same_answer"] == str(off["response_sha256"] == on["response_sha256"]), key)
    fields = {"plain_tps": "plain_decode_tps", "mtp_tps": "mtp_decode_tps", "input_median": "input"}
    for name in ("speedup", "plain_output", "mtp_output", "plain_wall_s", "mtp_wall_s", "wall_saved_s"):
        fields[name] = name
    for table, field, n in (("summary", "scene", 12), ("by_prompt", "id", 3)):
        groups = read(folder / (table + ".csv"))
        check(len({(g["group"], g["quant"]) for g in groups}) == len(groups) == 96 // n, table)
        for g in groups:
            sub = [p for p in pairs if p[field] == g["group"] and p["quant"] == g["quant"]]
            check(len(sub) == int(g["pairs"]) == n, g["group"])
            for k, src in fields.items():
                check(math.isclose(float(g[k]), median(float(p[src]) for p in sub)), (g["group"], k))
            for k in ("draft_n", "accepted"):
                check(int(g[k]) == sum(int(p[k]) for p in sub), k)
            rate = 100 * int(g["accepted"]) / int(g["draft_n"])
            check(math.isclose(float(g["acceptance_pct"]), rate), "pooled acceptance")
            matches = [float(p["speedup"]) for p in sub if p["same_answer"] == "True"]
            check(len(matches) == int(g["same_answer"]), "reply hash matches")
            check(g["matched_speedup"] == (str(median(matches)) if matches else ""), "matched speedup")
            for mode in ("plain", "mtp"):
                check(int(g[mode + "_capped"]) == sum(p[mode + "_finish"] == "length" for p in sub), mode)
    print("Workloads   16 prompts, 192 requests, 96 pairs, 8 scene summaries")


def flash_next():
    """Rebuild both Flash-Next batches without inventing labels for shared samples."""
    folder = ROOT / "data/2026-12-19/qwen38-flash-next"
    meta = json.loads((folder / "metadata.json").read_text())
    rows = read(folder / "requests.csv")
    groups = read(folder / "summary.csv")
    memory = read(folder / "telemetry.csv")
    sizes = [512, 2048, 16384, 32768, 65536, 131072, 262144]
    check([int(g["input_tokens"]) for g in groups] == sizes, "Flash-Next input sweep")
    check(len(rows) == 21 and len(memory) == 5112, "Flash-Next counts")
    check(meta["backend"] == "vulkan" and meta["mtp"] is False, "Flash-Next backend")
    check(meta["cache_prompt"] is False and meta["repetitions"] == 3, "Flash-Next settings")
    check(meta["native_context"] == 262144 and len(meta["servers"]) == 5, "Flash-Next slots")
    servers = {s["context_tokens"]: s for s in meta["servers"]}
    for batch in ("short", "long"):
        spec = meta["batches"][batch]
        check(spec["rocm_attempt"] == "startup_timeout", batch)
        check(sum(r["batch"] == batch for r in rows) == spec["requests"], batch)
        check(sum(r["batch"] == batch for r in memory) == spec["memory_samples"], batch)

    points = {}
    labels = set()
    last = {}
    for p in memory:
        batch, n, rep = p["batch"], p["input_tokens"], p["rep"]
        stamp = float(p["elapsed_s"])
        check(last.get(batch, -1) < stamp and math.isfinite(stamp), "memory sample order")
        last[batch] = stamp
        labels.add((batch, n, rep))
        points.setdefault((batch, n), []).append(p)
        for k in ("vram_gib", "gtt_gib", "available_gib", "swap_gib"):
            check(0 <= float(p[k]) < math.inf, (batch, stamp, k))

    expected = {("short", "", "")}
    for g in groups:
        n = int(g["input_tokens"])
        short = n <= 16384
        batch = "short" if short else "long"
        ctx = max(18432, n + 2048)
        server = servers[ctx]
        check(g["batch"] == server["batch"] == batch, n)
        check(server["reported_ctx"] == (None if short else ctx), n)
        check(int(g["context_tokens"]) == ctx and int(g["repetitions"]) == 3, n)
        check(int(g["output_tokens"]) == (256 if n == 2048 else 128), n)
        extended = n == 262144
        check(g["scaling"] == ("YaRN" if extended else "native"), n)
        check(float(g["rope_factor"]) == (ctx / 262144 if extended else 1), n)
        yarn = ["--rope-scaling", "yarn", "--rope-scale", g["rope_factor"], "--yarn-orig-ctx", "262144"]
        check(server["extra_args"] == (yarn if extended else []), n)
        trials = [r for r in rows if r["input_tokens"] == str(n)]
        check(sorted(r["rep"] for r in trials) == ["1", "2", "3"], n)
        for r in trials:
            check(all(r[k] == g[k] for k in ("batch", "output_tokens", "context_tokens")), n)
            observed = (r["prompt_n"], r["predicted_n"], r["cache_n"], r["truncated"])
            if short:
                check(observed == ("", "", "", ""), n)
            else:
                check(observed == (str(n), g["output_tokens"], "0", "False"), n)
                expected.add((batch, str(n), r["rep"]))
            check(0 < float(r["ttft_s"]) < float(r["wall_s"]), (n, r["rep"]))

        for k in ("prefill_tps", "decode_tps", "ttft_s", "wall_s"):
            values = [float(r[k]) for r in trials]
            check(all(0 < v < math.inf for v in values), (n, k))
            for op in (min, median, max):
                check(round(op(values), 5) == float(g[k + "_" + op.__name__]), (n, k))
        times = [(float(r["ttft_s"]), float(r["wall_s"])) for r in trials]
        delay = median(wall - first for first, wall in times)
        share = median(100 * first / wall for first, wall in times)
        check(round(delay, 5) == float(g["after_first_token_s_median"]), n)
        check(round(share, 3) == float(g["ttft_share_pct_median"]), n)
        scope = "shared_short_run" if short else "per_input_size"
        check(g["memory_sample_scope"] == scope, n)
        trace = points[batch, "" if short else str(n)]
        check(max(float(p["vram_gib"]) for p in trace) == float(g["vram_peak_gib"]), n)
        check(min(float(p["available_gib"]) for p in trace) == float(g["system_available_min_gib"]), n)
    check(labels == expected, "Flash-Next telemetry labels")
    print("Flash-Next  7 input sizes, 21 requests, 5,112 memory samples")


if __name__ == "__main__":
    platform()
    context()
    quality()
    workloads()
    flash_next()
