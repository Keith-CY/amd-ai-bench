"""Read prior logs and measure generated tokens directly with the GenAI DLL."""

import ctypes as C
import datetime
import json
import math
import os
import random
import re
import runpy
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS = ((2048, 256), (16384, 128))
P = C.c_void_p
I32 = C.c_int32
SIZE = C.c_size_t


def rate(text):
    # Only look inside the generation block, never the sampling or prompt block.
    m = re.search(r"(?im)^\s*Token generation\s*:[ \t]*\r?\n((?:[ \t]+[^\n]+\n?)+)", text)
    if not m:
        return None
    v = re.search(r"(?im)^\s*avg\s*\(tokens/s\)\s*:\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)\s*$", m[1])
    return float(v[1]) if v else None


def show_previous(root):
    for p in sorted((root / "results").glob("*/run.json"), reverse=True):
        try:
            run = json.loads(p.read_text("utf-8-sig"))
        except (ValueError, OSError):
            continue
        if run.get("mode") not in ("all", "hip", "quick", "short"):
            continue
        print("Latest HIP EP test", p.parent.name, run.get("status", ""))
        if run.get("protocol") == 3:
            for rec in run.get("tests", []):
                if rec.get("engine") == "HIP EP":
                    value = rec.get("decode_tps")
                    print(rec["name"], f"{value:.2f} tokens/s" if value else "No valid data")
            return run
        for rec in run.get("tests", []):
            stage = rec.get("name", "")
            if not re.fullmatch(r"[0-9]{2}-[A-Za-z0-9_-]+", stage):
                continue
            log = p.parent / (stage + ".txt")
            t = log.read_text("utf-8", errors="replace") if log.is_file() else ""
            speed = rate(t)
            if "exit" not in rec:
                result = "Missing end marker"
            elif rec["exit"]:
                result = "exit status " + str(rec["exit"])
            elif speed is None:
                result = "No usable decode rates"
            else:
                result = f"{speed:.2f} tokens/s  (batch={rec.get('batch', 1)})"
            print(" ", stage, result)
        return run
    print("No previous full run found.")
    return {}


class GenAI:
    """Bind the OGA C API exported by the verified Windows package."""

    def __init__(self, dll):
        def bind(name, ret, *args):
            f = getattr(dll, "Oga" + name)
            f.restype, f.argtypes = ret, args
            return f

        self.error = bind("ResultGetError", C.c_char_p, P)
        self.drop_result = bind("DestroyResult", None, P)
        self.shutdown = bind("Shutdown", None)
        self.model = bind("CreateModel", P, C.c_char_p, C.POINTER(P))
        self.drop_model = bind("DestroyModel", None, P)
        self.params = bind("CreateGeneratorParams", P, P, C.POINTER(P))
        self.drop_params = bind("DestroyGeneratorParams", None, P)
        self.set_num = bind("GeneratorParamsSetSearchNumber", P, P, C.c_char_p, C.c_double)
        self.generator = bind("CreateGenerator", P, P, P, C.POINTER(P))
        self.drop_generator = bind("DestroyGenerator", None, P)
        self.append = bind("Generator_AppendTokens", P, P, C.POINTER(I32), SIZE)
        self.next = bind("Generator_GenerateNextToken", P, P)
        self.done = bind("Generator_IsDone", C.c_bool, P)
        self.get_tokens = bind("Generator_GetNextTokens", P, P, C.POINTER(C.POINTER(I32)), C.POINTER(SIZE))
        self.count = bind("Generator_GetSequenceCount", SIZE, P, SIZE)
        self.device = None
        if hasattr(dll, "OgaModelGetDeviceType") and hasattr(dll, "OgaDestroyString"):
            self.device = bind("ModelGetDeviceType", P, P, C.POINTER(C.c_char_p))
            self.drop_string = bind("DestroyString", None, C.c_char_p)
        if hasattr(dll, "OgaSetTelemetryEnabled"):
            bind("SetTelemetryEnabled", None, C.c_bool)(False)

    def check(self, res):
        if res:
            try:
                raise RuntimeError((self.error(res) or b"GenAI error").decode("utf8", "replace"))
            finally:
                self.drop_result(res)

    @contextmanager
    def obj(self, make, free, *args):
        ptr = P()
        self.check(make(*args, C.byref(ptr)))
        if not ptr.value:
            raise RuntimeError("GenAI returned a null handle")
        try:
            yield ptr
        finally:
            free(ptr)

    def device_type(self, model):
        if not self.device:
            return "unreported"
        name = C.c_char_p()
        self.check(self.device(model, C.byref(name)))
        try:
            return (name.value or b"unreported").decode("utf8", "replace")
        finally:
            self.drop_string(name)

    def measure(self, model, tokens, limit, batch=1):
        n = len(tokens) // batch
        now = time.perf_counter
        with self.obj(self.params, self.drop_params, model) as params:
            for key, val in [
                (b"batch_size", batch),
                (b"max_length", n + limit),
                (b"min_length", n + limit),
            ]:
                self.check(self.set_num(params, key, val))
            with self.obj(self.generator, self.drop_generator, model, params) as gen:
                ids, size = C.POINTER(I32)(), SIZE()
                start = now()
                self.check(self.append(gen, tokens, len(tokens)))
                for i in range(limit):
                    self.check(self.next(gen))
                    done = self.done(gen)
                    self.check(self.get_tokens(gen, C.byref(ids), C.byref(size)))
                    if size.value != batch or not ids:
                        raise RuntimeError("GenAI token count does not match the batch size")
                    _ = ids[batch - 1]  # Tokens must be visible on the host.
                    if i == 0:
                        first = now()
                    if done:
                        break
                end = now()
                counts = [self.count(gen, j) - n for j in range(batch)]
                if any(x != i + 1 or x != limit for x in counts) or end <= first or first <= start:
                    raise RuntimeError(f"Invalid count or timing. Expected {limit}, received {counts}")
                return dict(
                    ttft_ms=(first - start) * 1000,
                    generated_per_sequence=counts[0],
                    input_to_first_tps=n * batch / (first - start),
                    decode_tps=(sum(counts) - batch) / (end - first),
                    decode_seconds=end - first,
                )


def write(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


SHORT = ("01-short", 2048, 256, 5, 1)
LONG = ("02-long", 16384, 128, 5, 1)
STRESS = [("03-before", 2048, 256, 5, 1), ("04-sustained", 4096, 512, 90, 1), ("05-after", 2048, 256, 5, 1)]
BATCH = [("06-batch1", 2048, 256, 3, 1), ("07-batch2", 2048, 256, 3, 2), ("08-batch4", 2048, 256, 3, 4)]
PLANS = {
    "short": [("01-short", 2048, 256, 3, 1)],
    "quick": [("01-short", 2048, 256, 3, 1), ("02-long", 16384, 128, 3, 1)],
    "main": [SHORT, LONG, *STRESS, BATCH[0]],
    "b2": [BATCH[1]],
    "b4": [BATCH[2]],
}


def validate(row, limit):
    for key in ("decode_tps", "ttft_ms", "input_to_first_tps"):
        if not math.isfinite(row[key]) or row[key] <= 0:
            raise ValueError("Invalid token rate or time to first token")
    if row["generated_per_sequence"] != limit:
        raise ValueError("Output token count too low")


def inputs(n, batch):
    rng = random.Random(8050 + n)
    return (I32 * (batch * n))(*(rng.randrange(100) for _ in range(batch * n)))


def measure_groups(api, folder, report, path, groups):
    try:
        start = time.perf_counter()
        with api.obj(api.model, api.drop_model, str(folder).encode("utf8")) as model:
            report["load_seconds"] = time.perf_counter() - start
            device = report["device_type"] = api.device_type(model)
            print("GenAI device:", device, flush=True)
            if "cpu" in device.lower():
                raise RuntimeError("Detected CPU execution. Cannot count toward HIP EP results")
            if device == "unreported":
                print("Runtime did not report the device. Check GPU load.", flush=True)
            for name, n, limit, reps, batch in groups:
                item = dict(
                    name=name,
                    engine="HIP EP",
                    mode="plain",
                    prompt=n,
                    output_limit=limit,
                    repetitions=reps,
                    batch=batch,
                    device=device,
                    samples=[],
                    start=now(),
                    status="running",
                )
                report["groups"].append(item)
                write(path, report)
                tokens = inputs(n, batch)
                print(f"[{name}] {n} / {limit}  batch {batch}  Warmup...", flush=True)
                warm = api.measure(model, tokens, limit, batch)
                validate(warm, limit)
                print(
                    f"  Warmup complete {warm['decode_tps']:.2f} tokens/s, excluded from measurements",
                    flush=True,
                )
                for i in range(reps):
                    r = api.measure(model, tokens, limit, batch)
                    validate(r, limit)
                    r["end"] = now()
                    item["samples"].append(r)
                    write(path, report)
                    print(
                        f"  {i + 1}/{reps}   TTFT {r['ttft_ms']:.1f} ms    Decode {r['decode_tps']:.2f} tokens/s (batch {batch})",
                        flush=True,
                    )
                for key in ("ttft_ms", "decode_tps", "input_to_first_tps"):
                    item[key] = statistics.median(r[key] for r in item["samples"])
                item.update(status="ok", end=now())
                write(path, report)
    finally:
        api.shutdown()


def worker(dllpath, folder, path, plan):
    data = dict(plan=plan, groups=[], status="starting")
    write(path, data)
    try:
        if os.name != "nt" or C.sizeof(P) != 8:
            raise RuntimeError("Requires Windows x64 and 64-bit Python")
        os.environ["PATH"] = str(dllpath.parent) + os.pathsep + os.environ.get("PATH", "")
        os.chdir(dllpath.parent)
        with os.add_dll_directory(str(dllpath.parent)):
            api = GenAI(C.WinDLL(str(dllpath)))
            measure_groups(api, folder, data, path, PLANS[plan])
        data["status"] = "complete"
        write(path, data)
        return 0
    except Exception as e:
        print("HIP EP Measurement failed", str(e)[:550], flush=True)
        data.update(status="failed", error_type=type(e).__name__)
        write(path, data)
        return 1


def test_hip(b, result, info):
    """b is the driver module. One model lifetime for the entire heat test."""
    exe, info["hip_ep"] = b.package("hip")
    dll = exe.with_name("onnxruntime-genai.dll")
    b.require(dll.is_file(), "Missing onnxruntime-genai.dll in the HIP EP archive")
    info["model"] = b.MODEL_ID
    src, info["revision"] = b.model()
    view = b.EXTRACT_ROOT / "model-view"
    view.mkdir()
    model = b.gpu_config(src, view)
    info.update(
        config_override=model != src,
        provider_requested="AMDGPU / hip",
        hip_input="random.Random(8050+length), token IDs 0..99, batch-major",
    )
    plans = [info["mode"]] if info["mode"] in ("short", "quick") else ["main", "b2", "b4"]
    for plan in plans:
        path = result / f"hip-{plan}.json"
        log = result / f"hip-{plan}.txt"
        args = [sys.executable, "-I", "-u", Path(__file__).resolve(), "--worker", dll, model, path, plan]
        rc, elapsed = b.execute(args, log, timeout=9000 if plan == "main" else 1500)
        data = json.loads(path.read_text("utf8")) if path.exists() else {}
        info.setdefault("hip_runs", {})[plan] = dict(
            exit=rc,
            wall_seconds=elapsed,
            device=data.get("device_type"),
            load_seconds=data.get("load_seconds"),
        )
        if data.get("device_type") == "unreported":
            info["errors"].append(
                f"HIP {plan}: Runtime did not identify the device. Saved timings. Verify GPU execution."
            )
        rows = data.get("groups", [])
        passed = []
        for item, job in zip(rows, PLANS[plan]):
            name, n, limit, reps, batch = job
            if (
                item.get("name") != name
                or item.get("status") != "ok"
                or len(item.get("samples", [])) != reps
            ):
                break
            for r in item["samples"]:
                validate(r, limit)
            validate(dict(item, generated_per_sequence=limit), limit)
            passed.append(name)
            info["tests"].append(item)
        b.write(result / "run.json", info)
        if rc or data.get("status") != "complete" or len(passed) != len(PLANS[plan]):
            info["errors"].append(
                f"HIP {plan} exit={rc}: Received only {len(passed)}/{len(PLANS[plan])} valid groups. See {log.name}"
            )
            print(info["errors"][-1])
            if not passed and plan == "main":
                print("Short test failed. Skipping sustained and batch tests.")
                return


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--worker":
        sys.stdout.reconfigure(encoding="utf8", errors="replace")
        sys.exit(worker(*map(Path, sys.argv[2:5]), sys.argv[5]))
    sys.argv = [str(ROOT / "fixed8050.py"), "check"]
    runpy.run_path(sys.argv[0], run_name="__main__")
