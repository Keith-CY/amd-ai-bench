"""Load patterns. `send(index, due)` performs one request and returns a client record.

Closed loop: each of N workers sends its next request as soon as the previous one completes.
Open loop: requests leave at pre-generated arrival times whether or not earlier ones finished,
so a saturated server shows up as a growing backlog instead of a politely slowed client.
Times in returned records are seconds relative to the start of the run.
"""

import random
import threading
import time


def poisson_arrivals(rate, duration, seed):
    """Arrival offsets in seconds for a Poisson process, fixed by the seed."""
    if rate <= 0 or duration <= 0:
        raise ValueError("rate and duration must be positive")
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            return out
        out.append(t)


def _relative(record, origin, index, **extra):
    for key in ("scheduled", "start", "end"):
        if record.get(key) is not None:
            record[key] -= origin
    # How long the request sat in the client before it was sent. Large values mean the load
    # generator, not the server, was the bottleneck.
    record["send_lag"] = record["start"] - record["scheduled"] if record.get("scheduled") is not None and record.get("start") is not None else None
    record.update(index=index, **extra)
    return record


def closed_loop(send, concurrency, duration, warmup=0.0, clock=time.perf_counter):
    """Run `concurrency` workers for warmup + duration seconds. Requests in flight at the end finish."""
    origin = clock()
    stop_at = origin + warmup + duration
    records, lock, counter = [], threading.Lock(), iter(range(10**9))

    def worker(worker_id):
        while clock() < stop_at:
            with lock:
                index = next(counter)
            record = _relative(send(index, None), origin, index, worker=worker_id)
            record["warmup"] = record["start"] is None or record["start"] < warmup
            with lock:
                records.append(record)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(records, key=lambda r: r["index"])


def open_loop(send, arrivals, drain_timeout, clock=time.perf_counter):
    """Send one request per arrival offset, then wait up to drain_timeout for stragglers."""
    origin = clock() + 0.05
    results, threads = [None] * len(arrivals), []

    def worker(index, due):
        results[index] = send(index, due)

    for index, offset in enumerate(arrivals):
        due = origin + offset
        delay = due - clock()
        if delay > 0:
            time.sleep(delay)
        thread = threading.Thread(target=worker, args=(index, due), daemon=True)
        thread.start()
        threads.append(thread)
    give_up = clock() + drain_timeout
    for thread in threads:
        thread.join(max(0.0, give_up - clock()))
    out = []
    for index, record in enumerate(results):
        if record is None:  # still running after the drain: counts as a failure, never dropped
            record = {"ok": False, "failure": "request_timeout", "scheduled": origin + arrivals[index], "start": None, "end": None}
        out.append(_relative(dict(record), origin, index, warmup=False))
    return out


def backlog(records, duration, parts=3):
    """Mean number of requests that have arrived but not finished, per equal slice of the window.

    Growth across slices means arrivals outpace service. Unfinished requests stay pending.
    """
    step, means = duration / parts, []
    spans = [
        (r["scheduled"] if r.get("scheduled") is not None else r["start"], r["end"] if r.get("ok") or r.get("end") is not None else float("inf"))
        for r in records
        if r.get("scheduled") is not None or r.get("start") is not None
    ]
    for i in range(parts):
        lo, hi = i * step, (i + 1) * step
        busy = sum(max(0.0, min(hi, end) - max(lo, begin)) for begin, end in spans)
        means.append(busy / step)
    return means
