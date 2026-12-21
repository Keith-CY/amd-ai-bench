"""Aggregation rules. Small samples get a median and a range, never an invented tail.

Aggregate names follow NVIDIA AIPerf v0.15: request_count counts valid requests,
benchmark_duration runs from the first request sent to the last response received,
goodput = good_request_count / duration and
good_request_fraction = good_request_count / (request_count + error_request_count).
"""

import math
import random
import statistics

P95_MIN_SAMPLES = 100
P99_MIN_SAMPLES = 1000
PER_REQUEST = (
    "time_to_first_token",
    "time_to_first_output_token",
    "time_to_second_token",
    "inter_token_latency",
    "request_latency",
    "output_token_throughput_per_user",
    "e2e_output_token_throughput",
    "inter_chunk_latency_max",
    "input_sequence_length",
    "output_sequence_length",
    "send_lag",
)
LATENCIES_FROM_ARRIVAL = ("time_to_first_token", "time_to_first_output_token", "request_latency")


def rank(ordered, q):
    """Nearest-rank percentile of an ascending list."""
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summary(values):
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return {"n": 0}
    out = {"n": len(values), "median": statistics.median(values), "min": values[0], "max": values[-1]}
    if len(values) >= P95_MIN_SAMPLES:
        out["p95"] = rank(values, 0.95)
    if len(values) >= P99_MIN_SAMPLES:
        out["p99"] = rank(values, 0.99)
    return out


def measured(records):
    return [r for r in records if not r.get("warmup")]


def aggregate(records):
    rows = measured(records)
    valid = [r for r in rows if r.get("ok")]
    out = {"request_count": len(valid), "error_request_count": len(rows) - len(valid)}
    failures = {}
    for r in rows:
        if not r.get("ok"):
            failures[r.get("failure") or "unknown"] = failures.get(r.get("failure") or "unknown", 0) + 1
    out["failures"] = failures
    starts = [r["start"] for r in rows if r.get("start") is not None]
    ends = [r["end"] for r in valid if r.get("end") is not None]
    if starts and ends:
        out["benchmark_duration"] = duration = max(ends) - min(starts)
        if duration > 0:
            out["request_throughput"] = len(valid) / duration
            out["output_token_throughput"] = sum(r.get("output_sequence_length") or 0 for r in valid) / duration
    for name in PER_REQUEST:
        out[name] = summary(r.get(name) for r in valid)
    return out


def meets(record, slo, from_arrival=False):
    """True when a valid request is within every threshold in `slo` (seconds, upper bounds).

    With from_arrival the waiting time between scheduled arrival and actual send is charged to
    the request, so a backed-up client cannot hide queueing.
    """
    if not record.get("ok"):
        return False
    lag = max(0.0, record.get("send_lag") or 0.0) if from_arrival else 0.0
    for name, limit in slo.items():
        value = record.get(name)
        if value is None:
            return False
        if value + (lag if name in LATENCIES_FROM_ARRIVAL else 0.0) > limit:
            return False
    return True


def goodput(records, slo, duration=None, from_arrival=False):
    """Requests per second that met the SLO. Pass the arrival window for open-loop runs."""
    rows = measured(records)
    good = sum(meets(r, slo, from_arrival) for r in rows)
    if duration is None:
        duration = aggregate(records).get("benchmark_duration")
    return {
        "good_request_count": good,
        "good_request_fraction": good / len(rows) if rows else None,
        "goodput": good / duration if duration else None,
        "duration": duration,
        "slo": slo,
        "from_arrival": from_arrival,
    }


def paired_bootstrap(differences, resamples=10000, seed=8050, confidence=0.95):
    """Interval for the median paired difference, resampling prompts rather than requests.

    `differences` maps each independent prompt to its repeat-level differences. Repeats of one
    prompt are not independent evidence, so each prompt contributes its mean.
    """
    per_prompt = [statistics.fmean(v) for v in differences.values() if v]
    if len(per_prompt) < 2:
        return {"prompts": len(per_prompt), "median": per_prompt[0] if per_prompt else None, "low": None, "high": None}
    rng = random.Random(seed)
    draws = sorted(statistics.median(rng.choices(per_prompt, k=len(per_prompt))) for _ in range(resamples))
    tail = (1 - confidence) / 2
    low, high = rank(draws, tail), rank(draws, 1 - tail)
    return {
        "prompts": len(per_prompt),
        "median": statistics.median(per_prompt),
        "low": low,
        "high": high,
        "excludes_zero": low > 0 or high < 0,
    }
