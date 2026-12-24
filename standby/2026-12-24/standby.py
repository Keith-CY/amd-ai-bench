#!/usr/bin/env python3
"""Standby power: package power with nothing running, and with each engine loaded and waiting for a request."""
import glob, json, os, subprocess, sys, time, urllib.request
H = os.path.expanduser("~")
M = H + "/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ROCM = H + "/radeon-bench/engines/f627efd630434d4f/llama-b13304/llama-server"
VK = H + "/radeon-bench/engines/2758f180d2ef525e/llama-b13304/llama-server"
R = H + "/radeon-bench/runtime-10.0.0-gfx1151"
C = {"h": "\033[1;36m", "g": "\033[32m", "y": "\033[33m", "m": "\033[35m", "0": "\033[0m"}
one = lambda pat: next(iter(glob.glob(pat)), None)
POWER, BUSY = one("/sys/class/hwmon/hwmon*/power1_average"), one("/sys/class/drm/card*/device/gpu_busy_percent")
VRAM = one("/sys/class/drm/card*/device/mem_info_vram_used")
TEMP = next((h + "/temp1_input" for h in glob.glob("/sys/class/hwmon/hwmon*") if open(h + "/name").read().strip() == "k10temp"), None)
num = lambda p: float(open(p).read()) if p else None
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1048576
def rss(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS"): return int(l.split()[1]) / 1048576
    except Exception: return None
def sample(seconds, pid=None):
    rows = []; end = time.monotonic() + seconds
    while time.monotonic() < end:
        rows.append((num(POWER) / 1e6, num(BUSY), num(TEMP) / 1000)); time.sleep(1)
    mean = lambda i: round(sum(r[i] for r in rows) / len(rows), 1)
    return {"package_power_w": mean(0), "power_min_w": round(min(r[0] for r in rows), 1), "power_max_w": round(max(r[0] for r in rows), 1),
            "gpu_busy_percent": mean(1), "cpu_temp_c": mean(2), "vram_used_gib": round(num(VRAM) / 2**30, 2), "ram_available_gib": round(avail(), 2),
            "engine_rss_gib": round(rss(pid), 2) if pid and rss(pid) else None, "samples": len(rows)}
def show(label, r, load=None):
    print(f"{C['h']}{label:<26}{C['0']} {C['m']}{r['package_power_w']:5.1f} W{C['0']} ({r['power_min_w']}-{r['power_max_w']})  {C['y']}gpu {r['gpu_busy_percent']:4.1f}%  vram {r['vram_used_gib']:5.2f} GiB{C['0']}  "
          f"ram free {r['ram_available_gib']:5.2f} GiB  engine {r['engine_rss_gib'] if r['engine_rss_gib'] is not None else '-'} GiB  cpu {r['cpu_temp_c']}C" + (f"  {C['g']}ready in {load} s{C['0']}" if load else ""), flush=True)
def ask(port, model):
    b = {"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600).read()
def ready(url):
    try: urllib.request.urlopen(url, timeout=2).read(); return True
    except Exception: return False
llama = lambda srv, ngl: [srv, "-m", M, "-ngl", ngl, "-c", "16384", "-np", "1", "--alias", "q", "--port", "18080"]
ENG = [
    ("llama.cpp Vulkan", llama(VK, "999"), {"LD_LIBRARY_PATH": os.path.dirname(VK)}, "http://127.0.0.1:18080/health", 18080, "q"),
    ("llama.cpp ROCm", llama(ROCM, "999"), {"LD_LIBRARY_PATH": f"{os.path.dirname(ROCM)}:{R}/lib:{R}/lib64:{R}/lib/llvm/lib", "ROCM_PATH": R, "HIP_PATH": R, "THEROCK_DIST": R}, "http://127.0.0.1:18080/health", 18080, "q"),
    ("llama.cpp CPU", llama(ROCM, "0"), {"LD_LIBRARY_PATH": os.path.dirname(ROCM)}, "http://127.0.0.1:18080/health", 18080, "q"),
    ("FastFlowLM NPU", [H + "/radeon-bench/engines/flm-1.0.17/flm", "serve", "qwen4-lowmem:35b-a3b"], {"FLM_MODEL_PATH": H + "/radeon-bench/models/flm"}, "http://127.0.0.1:52625/v1/models", 52625, "qwen4-lowmem:35b-a3b"),
]
out = sys.argv[1]; res = []
def keep(row):
    res.append(row)
    with open(out, "w") as f: json.dump({"rows": res}, f, indent=1); f.flush(); os.fsync(f.fileno())
print(f"{C['h']}Standby power{C['0']}  Qwen4-35B-A3B loaded and waiting; 60 s of package power per state", flush=True)
r = sample(60); show("nothing running", r); keep({"state": "nothing running", **r})
for name, cmd, env, url, port, model in ENG:
    log = open(H + "/rec/idle-" + name.split()[-1].lower() + ".log", "w")
    t0 = time.monotonic(); p = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
    try:
        while not ready(url):
            if p.poll() is not None or time.monotonic() - t0 > 300: raise RuntimeError("engine did not come up")
            time.sleep(1)
        ask(port, model); load = round(time.monotonic() - t0, 1)
        time.sleep(45)
        r = sample(60, p.pid); show(name + " waiting", r, load); keep({"state": name + " waiting", "ready_seconds": load, **r})
    except Exception as e:
        print(f"{name}: {e}", flush=True); keep({"state": name + " waiting", "error": str(e)})
    finally:
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
    time.sleep(30)
r = sample(60); show("nothing running, end", r); keep({"state": "nothing running, end", **r})
