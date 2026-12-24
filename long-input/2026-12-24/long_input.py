#!/usr/bin/env python3
"""One long input on an engine that is already serving: a cold request, then the same prompt again."""
import glob, json, os, random, sys, threading, time, urllib.request
url, model, label, target, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
C = {"h": "\033[1;36m", "g": "\033[32m", "y": "\033[33m", "m": "\033[35m", "0": "\033[0m"}
WORDS = "river stone market window copper garden signal harbor winter ledger candle bridge orchard meadow lantern velvet thunder paper silver anchor".split()
POWER = next(iter(glob.glob("/sys/class/hwmon/hwmon*/power1_average")), None)
def text(n, seed):
    r = random.Random(seed)
    return f"Notes {seed}. Summarise the following notes in one sentence.\n\n" + " ".join(r.choice(WORDS) for _ in range(n))
def post(body, stream):
    return urllib.request.urlopen(urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)
base = lambda content, n: {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
def count(n):
    return json.loads(post({**base(text(n, 0), 1), "stream": False}, False).read())["usage"]["prompt_tokens"]
class Power:
    def __init__(self): self.rows = []; threading.Thread(target=self.run, daemon=True).start()
    def run(self):
        while True:
            try: self.rows.append((time.monotonic(), float(open(POWER).read()) / 1e6))
            except Exception: pass
            time.sleep(0.5)
    def mean(self, a, b):
        v = [w for t, w in self.rows if a <= t <= b]; return round(sum(v) / len(v), 1) if v else None
P = Power()
def ask(content):
    t0 = time.monotonic(); first = None; n = 0; usage = {}
    with post({**base(content, 128), "stream": True, "stream_options": {"include_usage": True}}, True) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d = json.loads(line[5:]); usage = d.get("usage") or usage
            for ch in d.get("choices") or []:
                if (ch.get("delta") or {}).get("content"):
                    n += 1
                    if first is None: first = time.monotonic()
    t1 = time.monotonic(); pt = usage.get("prompt_tokens"); ct = usage.get("completion_tokens") or n
    return {"prompt_tokens": pt, "completion_tokens": ct, "first_token_seconds": round(first - t0, 2), "prompt_tokens_per_second": round(pt / (first - t0), 1) if pt else None,
            "reply_tokens_per_second": round((ct - 1) / (t1 - first), 1) if ct > 1 and t1 > first else None, "read_power_w": P.mean(t0, first), "write_power_w": P.mean(first, t1)}
rows = []
def keep(r):
    rows.append(r)
    with open(out, "w") as f: json.dump({"label": label, "target_input_tokens": target, "rows": rows}, f, indent=1); f.flush(); os.fsync(f.fileno())
print(f"{C['h']}Long input{C['0']}  {label}  target {target} tokens in, 128 out", flush=True)
try:
    a, b = count(200), count(600); per = (b - a) / 400; words = int((target - (a - 200 * per)) / per)
    for rep in (1, 2):
        content = text(words, rep)
        for kind in ("cold", "again"):
            r = ask(content); keep({"rep": rep, "kind": kind, **r})
            print(f"{C['h']}{label:<16}{C['0']} {kind:<5} {C['y']}{r['prompt_tokens']} tokens in{C['0']}  first token {C['g']}{r['first_token_seconds']:7.2f} s{C['0']}  read {r['prompt_tokens_per_second']} tok/s  write {r['reply_tokens_per_second']} tok/s  {C['m']}{r['read_power_w']} / {r['write_power_w']} W{C['0']}", flush=True)
except Exception as e:
    body = e.read().decode()[:300] if hasattr(e, "read") else ""
    print(f"{label}: failed: {e} {body}", flush=True); keep({"error": f"{e} {body}"}); sys.exit(3)
