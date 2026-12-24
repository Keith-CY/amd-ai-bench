#!/usr/bin/env python3
"""Third aggressor: the GPU engine itself, working a set share of the time.

The NPU engine is measured beside a GPU engine that writes (or reads prompts) for 25/50/75/100 %
of the time, with package power, core clock, GPU clock and temperatures beside each point.
"""
import json, os, sys, threading, time, glob
import interf as I
from interf import G, N, C, ask, med

class Duty:
    """Keep the GPU engine busy for `share` of the time, writing replies or reading prompts."""
    def __init__(self, mode, share):
        self.mode, self.share, self.on, self.spans, self.stop = mode, share, 0.0, [], threading.Event()
        self.e = dict(G, pairs=20, out=int(44 * 4 * share)) if mode == "write" else dict(G, pairs=int(600 * max(share, 0.5)), out=1, extra={"cache_prompt": False})
        self.th = threading.Thread(target=self.run, daemon=True)
    def __enter__(self):
        if self.share > 0:
            self.th.start(); time.sleep(3)
        self.t0 = time.monotonic(); self.on = 0.0
        return self
    def run(self):
        while not self.stop.is_set():
            t = time.monotonic()
            try:
                self.one()
            except Exception:
                time.sleep(0.5); continue
            busy = time.monotonic() - t
            self.spans.append((t, t + busy))
            if self.share < 1:
                self.stop.wait(busy * (1 - self.share) / self.share)
    def one(self):
        import urllib.request
        e = self.e
        body = {"model": e["model"], "messages": [{"role": "user", "content": I.prompt(e["pairs"])}], "stream": False, "max_tokens": e["out"], "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **e["extra"]}
        urllib.request.urlopen(urllib.request.Request(e["url"], json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read()
    def achieved(self, t0, t1):
        busy = sum(max(0, min(b, t1) - max(a, t0)) for a, b in self.spans)
        return round(busy / (t1 - t0), 2) if t1 > t0 else None
    def __exit__(self, *a):
        self.stop.set()
        if self.share > 0:
            self.th.join(60)

def extra_sensors():
    f = lambda pat: next(iter(glob.glob(pat)), None)
    files = {"gpu_mhz": None, "cpu_temp": None, "gpu_temp": None}
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        name = open(h + "/name").read().strip()
        if name == "amdgpu":
            files["gpu_mhz"], files["gpu_temp"] = h + "/freq1_input", h + "/temp1_input"
        if name == "k10temp":
            files["cpu_temp"] = h + "/temp1_input"
    return files

class More:
    def __init__(self):
        self.files, self.rows = extra_sensors(), []
        threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        while True:
            r = {"t": time.monotonic()}
            for k, p in self.files.items():
                try: r[k] = float(open(p).read())
                except Exception: pass
            self.rows.append(r); time.sleep(1)
    def mean(self, t0, t1):
        r = [x for x in self.rows if t0 <= x["t"] <= t1]
        m = lambda k, d: round(sum(x[k] for x in r if k in x) / max(1, sum(1 for x in r if k in x)) / d, 1) if r else None
        return {"gpu_mhz": m("gpu_mhz", 1e6), "cpu_temp_c": m("cpu_temp", 1000), "gpu_temp_c": m("gpu_temp", 1000)}

M = More(); rows = []
LOG = open(sys.argv[1] + "l", "a")
def keep(kind, data):
    LOG.write(json.dumps({"at": time.time(), "kind": kind, **data}) + "\n"); LOG.flush(); os.fsync(LOG.fileno())
def heartbeat():
    while True:
        r = M.rows[-1] if M.rows else {}
        s = I.S.rows[-1] if I.S.rows else (0, None, None, None)
        keep("sensor", {"power_uw": s[1], "gpu_busy": s[2], "cpu_mhz": round(s[3] or 0), **{k: v for k, v in r.items() if k != "t"}})
        time.sleep(1)
threading.Thread(target=heartbeat, daemon=True).start()

def point(label, mode, share, reps=3):
    keep("begin", {"label": label}); os.sync()
    with Duty(mode, share) as d:
        t0 = time.monotonic()
        rs = [r for r in (ask(N) for _ in range(reps)) if r]
        t1 = time.monotonic()
        row = {"label": label, "mode": mode, "share": share, "achieved": d.achieved(t0, t1) if share else 0.0, **I.S.mean(t0, t1), **M.mean(t0, t1),
               "npu_read": med([r["read_tps"] for r in rs]), "npu_write": med([r["write_tps"] for r in rs]), "n": len(rs),
               "npu_write_all": [round(r["write_tps"], 2) for r in rs], "npu_read_all": [round(r["read_tps"], 1) for r in rs]}
    rows.append(row); keep("point", row); os.sync()
    print(f"{C['h']}{label:<22}{C['0']} {C['g']}npu{C['0']} read {row['npu_read']:6.1f}  write {row['npu_write']:5.1f} tok/s  {C['y']}gpu busy {row['gpu_busy']:5.1f}% (asked {int(share*100)}%, on {row['achieved']}){C['0']}  "
          f"{C['m']}{row['power_w']} W  cpu {row['cpu_mhz']:.0f} MHz {row['cpu_temp_c']}C  gpu {row['gpu_mhz']} MHz{C['0']}", flush=True)

if __name__ == "__main__":
    print(f"{C['h']}GPU duty-cycle aggressor{C['0']}  victim: NPU FastFlowLM; aggressor: GPU llama.cpp Vulkan; Qwen4-35B-A3B", flush=True)
    ask(G); ask(N)
    point("npu alone", "write", 0)
    for s in (0.25, 0.5, 0.75, 1.0):
        point(f"gpu writes {int(s*100)}%", "write", s)
    point("npu alone again", "write", 0)
    for s in (0.5, 1.0):
        point(f"gpu reads {int(s*100)}%", "read", s)
    point("npu alone third", "write", 0)
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
    print(f"{C['h']}done{C['0']} {len(rows)} points", flush=True)
