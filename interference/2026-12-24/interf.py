#!/usr/bin/env python3
"""GPU / NPU interference pilot: sensitivity curves against a tunable bubble, then a pair run.

Each engine is measured alone, then beside a bubble of growing size (k processes copying
memory, or k processes spinning in cache), then both engines together. The bubble also reports
its own copy rate, which says how much pressure the engine puts on memory.
Standard library only.
"""
import json, multiprocessing as mp, os, sys, threading, time, urllib.request, glob

G = {"name": "gpu", "url": "http://127.0.0.1:18080/v1/chat/completions", "model": "qwen4", "pairs": 600, "out": 200, "reps": 3, "extra": {"cache_prompt": False, "ignore_eos": True}}
N = {"name": "npu", "url": "http://127.0.0.1:52625/v1/chat/completions", "model": "qwen4-lowmem:35b-a3b", "pairs": 150, "out": 96, "reps": 2, "extra": {}}
WORDS = "amber birch cedar delta ember flint grove harbor iris jade kelp lumen".split()
C = {"h": "\033[1;36m", "g": "\033[32m", "y": "\033[33m", "m": "\033[35m", "0": "\033[0m"}
salt = [1000]


def prompt(pairs):
    salt[0] += 1
    body = " ".join(f"{WORDS[(i + salt[0]) % 12]} {1000 + (i * 7919 + salt[0]) % 9000}" for i in range(pairs))
    return f"Session {salt[0]}.\n{body}\n\nWrite a long, detailed essay about the history of bridges. Do not stop early."


def ask(e):
    """One streamed request. Returns prompt tokens, seconds to first token, reply tokens, reply seconds."""
    body = {"model": e["model"], "messages": [{"role": "user", "content": prompt(e["pairs"])}], "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": e["out"], "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}, **e["extra"]}
    req = urllib.request.Request(e["url"], json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.monotonic(); first = last = None; chunks = 0; usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            ch = (d.get("choices") or [{}])[0].get("delta", {})
            if ch.get("content") or ch.get("reasoning_content"):
                now = time.monotonic(); chunks += 1; last = now
                if first is None:
                    first = now
    n_in, n_out = usage.get("prompt_tokens"), usage.get("completion_tokens") or chunks
    if first is None or last is None or last <= first or not n_in:
        return None
    return {"start": t0, "end": last, "in": n_in, "ttft": first - t0, "out": n_out, "read_tps": n_in / (first - t0), "write_tps": (n_out - 1) / (last - first)}


def med(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None


def mem_worker(q, stop):
    size = 256 << 20
    src, dst = bytearray(os.urandom(1 << 20) * 256), bytearray(size)
    a, b = memoryview(src), memoryview(dst)
    while not stop.is_set():
        t = time.monotonic(); n = 0
        while time.monotonic() - t < 0.5:
            b[:] = a; n += 1
        q.put(n * size * 2 / (time.monotonic() - t) / 1e9)  # read plus write, GB/s


def cpu_worker(q, stop):
    x = 1.0
    while not stop.is_set():
        for _ in range(200000):
            x = x * 1.0000001 + 1e-9


class Bubble:
    def __init__(self, kind, k):
        self.kind, self.k, self.q, self.stop = kind, k, mp.Queue(), mp.Event()
        self.procs = [mp.Process(target=mem_worker if kind == "mem" else cpu_worker, args=(self.q, self.stop), daemon=True) for _ in range(k)]

    def __enter__(self):
        for p in self.procs:
            p.start()
        time.sleep(2.5 if self.k else 0)
        self.drain()
        return self

    def drain(self):
        v = []
        while not self.q.empty():
            v.append(self.q.get())
        return v

    def rate(self):
        """Total copy rate of the bubble since the last call, GB/s."""
        v = self.drain()
        return round(sum(v) / len(v) * self.k, 1) if v and self.kind == "mem" else None

    def __exit__(self, *a):
        self.stop.set()
        for p in self.procs:
            p.join(3)
            if p.is_alive():
                p.terminate()


class Sensors:
    """Package power, GPU busy and mean core clock, once a second."""
    def __init__(self):
        self.power = next(iter(glob.glob("/sys/class/hwmon/hwmon*/power1_average")), None)
        self.busy = next(iter(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")), None)
        self.rows, self.on = [], True
        threading.Thread(target=self.run, daemon=True).start()

    def read(self, p):
        try:
            return float(open(p).read())
        except Exception:
            return None

    def run(self):
        while self.on:
            mhz = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
            self.rows.append((time.monotonic(), self.read(self.power), self.read(self.busy), sum(mhz) / len(mhz)))
            time.sleep(1)

    def mean(self, t0, t1):
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        f = lambda i, k: round(sum(x[i] for x in r if x[i] is not None) / max(1, sum(1 for x in r if x[i] is not None)) / k, 1) if r else None
        return {"power_w": f(1, 1e6), "gpu_busy": f(2, 1), "cpu_mhz": f(3, 1)}


S = Sensors()
rows = []


def point(label, engines, kind=None, k=0):
    """Measure the engines (one, or two at once) beside a bubble of size k."""
    with Bubble(kind or "mem", k) as b:
        t0 = time.monotonic(); res = {}
        def run(e):
            res[e["name"]] = [ask(e) for _ in range(e["reps"])]
        if len(engines) == 2:
            # The slow engine sets the window; the fast one keeps asking until the slow one is done.
            slow, fast = engines[1], engines[0]
            th = threading.Thread(target=run, args=(slow,)); th.start(); got = []
            while th.is_alive():
                got.append(ask(fast))
            th.join(); res[fast["name"]] = got[:-1] or got  # the last one outlived its neighbour
        else:
            run(engines[0])
        t1 = time.monotonic()
        row = {"label": label, "bubble": kind, "k": k, "bubble_gbps": b.rate() if k else None, **S.mean(t0, t1)}
    for name, rs in res.items():
        rs = [r for r in rs if r]
        row[name] = {"n": len(rs), "read_tps": med([r["read_tps"] for r in rs]), "write_tps": med([r["write_tps"] for r in rs]), "in": med([r["in"] for r in rs])}
    rows.append(row)
    cells = "  ".join(f"{C['g']}{n}{C['0']} read {row[n]['read_tps'] or 0:7.1f}  write {row[n]['write_tps'] or 0:6.1f} tok/s" for n in res)
    extra = f"  {C['y']}bubble {row['bubble_gbps']} GB/s{C['0']}" if row["bubble_gbps"] else ""
    print(f"{C['h']}{label:<22}{C['0']} {cells}{extra}  {C['m']}{row['power_w']} W  gpu {row['gpu_busy']}%  {row['cpu_mhz']:.0f} MHz{C['0']}", flush=True)


def bubble_alone(k):
    with Bubble("mem", k) as b:
        t0 = time.monotonic(); time.sleep(5)
        row = {"label": f"bubble alone k={k}", "bubble": "mem", "k": k, "bubble_gbps": b.rate(), **S.mean(t0, time.monotonic())}
    rows.append(row)
    print(f"{C['h']}{row['label']:<22}{C['0']} {C['y']}{row['bubble_gbps']} GB/s{C['0']}  {C['m']}{row['power_w']} W{C['0']}", flush=True)


if __name__ == "__main__":
    out = sys.argv[1]
    KS = [1, 2, 4, 8]
    print(f"{C['h']}GPU / NPU interference pilot{C['0']}  Qwen4-35B-A3B: GPU llama.cpp Vulkan, NPU FastFlowLM", flush=True)
    for e in (G, N):
        ask(e)  # warm-up, not recorded
    for k in KS:
        bubble_alone(k)
    for e in (G, N):
        point(f"{e['name']} alone", [e])
        for k in KS:
            point(f"{e['name']} + mem k={k}", [e], "mem", k)
        point(f"{e['name']} + cpu k=8", [e], "cpu", 8)
        point(f"{e['name']} alone again", [e])
    point("gpu + npu together", [G, N])
    point("gpu + npu together 2", [G, N])
    json.dump(rows, open(out, "w"), indent=1)
    print(f"{C['h']}done{C['0']} {len(rows)} points", flush=True)
