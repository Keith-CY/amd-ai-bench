"""Offline checks of the hardware-neutral core against a scripted streaming server."""
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "localbench"))
sys.path.append(str(ROOT / "linux"))
import client
import config
import engine
import load
import metrics
import sensors


class Fake(BaseHTTPRequestHandler):
    """Scripted by the first user message: 'fail', 'stall', 'think' or plain."""

    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kind = body["messages"][0]["content"]
        if kind == "fail":
            self.send_response(500)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})  # metadata only, not a token
        time.sleep(0.05)
        if kind == "think":
            event({"choices": [{"delta": {"reasoning_content": "hm"}}]})
            time.sleep(0.05)
        if kind == "stall":
            time.sleep(5)
        n = body["max_tokens"]
        for i in range(n):
            event({"choices": [{"delta": {"content": "x"}}]})
            time.sleep(0.01)
        event({"choices": [{"delta": {}, "finish_reason": "length"}]})
        event({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": n + (kind == "think")}, "timings": {"prompt_n": 7, "cache_n": 0, "predicted_n": n, "predicted_per_second": 100.0}})
        self.wfile.write(b"data: [DONE]\n\n")


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def ask(self, kind="plain", n=5, **kw):
        payload = client.chat_payload([{"role": "user", "content": kind}], n, config.SAMPLING)
        return client.stream_chat("127.0.0.1", self.port, payload, **kw)

    def test_stream_metrics_follow_aiperf(self):
        r = self.ask(n=5)
        self.assertTrue(r["ok"])
        self.assertEqual((r["chunks"], r["output_sequence_length"], r["input_sequence_length"], r["finish_reason"]), (5, 5, 7, "length"))
        self.assertGreaterEqual(r["time_to_first_token"], 0.05)  # the empty role chunk is not a token
        self.assertAlmostEqual(r["inter_token_latency"], (r["request_latency"] - r["time_to_first_token"]) / 4)
        self.assertAlmostEqual(r["output_token_throughput_per_user"], 1 / r["inter_token_latency"])
        self.assertEqual(r["time_to_first_output_token"], r["time_to_first_token"])
        self.assertNotIn("text", r)
        self.assertEqual(len(r["text_sha256"]), 64)
        self.assertEqual(r["server"]["cache_n"], 0)

    def test_reasoning_counts_for_ttft_not_first_output(self):
        r = self.ask("think", n=3)
        self.assertEqual((r["chunks"], r["reasoning_chunks"]), (4, 1))
        self.assertGreater(r["time_to_first_output_token"], r["time_to_first_token"] + 0.04)

    def test_failures_are_records(self):
        self.assertEqual(self.ask("fail")["failure"], "http_error")
        r = self.ask("stall", timeout=0.3)
        self.assertEqual((r["ok"], r["failure"]), (False, "request_timeout"))
        dead = client.stream_chat("127.0.0.1", 1, {}, timeout=2)
        self.assertEqual(dead["failure"], "connection_error")
        for r in (r, dead):
            self.assertIn(r["failure"], client.FAILURES)

    def test_closed_loop(self):
        rows = load.closed_loop(lambda i, due: self.ask(n=3), concurrency=3, duration=0.6, warmup=0.2)
        self.assertEqual({r["worker"] for r in rows}, {0, 1, 2})
        self.assertTrue(any(r["warmup"] for r in rows) and any(not r["warmup"] for r in rows))
        agg = metrics.aggregate(rows)
        self.assertEqual(agg["request_count"], sum(not r["warmup"] for r in rows))
        self.assertEqual(agg["error_request_count"], 0)
        self.assertNotIn("p95", agg["request_latency"])
        self.assertAlmostEqual(agg["output_token_throughput"], 3 * agg["request_count"] / agg["benchmark_duration"])

    def test_open_loop_keeps_schedule_and_counts_stragglers(self):
        arrivals = load.poisson_arrivals(20, 1.0, seed=1)
        self.assertEqual(arrivals, load.poisson_arrivals(20, 1.0, seed=1))
        self.assertTrue(all(0 < a < 1 for a in arrivals) and arrivals == sorted(arrivals))
        rows = load.open_loop(lambda i, due: self.ask("stall" if i == 0 else "plain", n=2, scheduled=due), arrivals, drain_timeout=1.0)
        self.assertEqual(len(rows), len(arrivals))
        self.assertEqual((rows[0]["ok"], rows[0]["failure"]), (False, "request_timeout"))
        self.assertTrue(all(r["ok"] and 0 <= r["send_lag"] < 0.05 for r in rows[1:]))
        for r, a in zip(rows, arrivals):
            self.assertAlmostEqual(r["scheduled"], a, places=6)
        good = metrics.goodput(rows, {"request_latency": 1.0}, duration=1.0, from_arrival=True)
        self.assertEqual(good["good_request_count"], len(rows) - 1)
        self.assertAlmostEqual(good["good_request_fraction"], (len(rows) - 1) / len(rows))  # the failure stays in the denominator


class RuleTests(unittest.TestCase):
    def test_percentiles_need_samples(self):
        self.assertEqual(metrics.summary([]), {"n": 0})
        self.assertNotIn("p95", metrics.summary(range(99)))
        s = metrics.summary(range(1, 101))
        self.assertEqual((s["p95"], s["median"]), (95, 50.5))
        self.assertNotIn("p99", s)
        self.assertEqual(metrics.summary(range(1, 1001))["p99"], 990)

    def test_slo_charges_client_queueing(self):
        r = {"ok": True, "request_latency": 1.0, "inter_token_latency": 0.05, "send_lag": 0.5}
        slo = {"request_latency": 1.2, "inter_token_latency": 0.08}
        self.assertTrue(metrics.meets(r, slo))
        self.assertFalse(metrics.meets(r, slo, from_arrival=True))
        self.assertFalse(metrics.meets({**r, "ok": False}, slo))
        self.assertFalse(metrics.meets({"ok": True, "request_latency": 1.0}, slo))

    def test_backlog_growth(self):
        rows = [{"ok": True, "scheduled": float(i), "start": float(i), "end": i + 1 + i * 0.5} for i in range(9)]
        thirds = load.backlog(rows, 9.0)
        self.assertTrue(thirds[0] < thirds[1] < thirds[2])
        self.assertAlmostEqual(load.backlog([{"ok": False, "scheduled": 0.0, "start": None, "end": None}], 3.0)[2], 1.0)

    def test_bootstrap_resamples_prompts(self):
        clear = metrics.paired_bootstrap({f"p{i}": [1.0 + i * 0.01] * 3 for i in range(12)}, resamples=500)
        self.assertTrue(clear["excludes_zero"] and clear["prompts"] == 12)
        mixed = metrics.paired_bootstrap({f"p{i}": [(-1) ** i * (1 + i)] for i in range(12)}, resamples=500)
        self.assertFalse(mixed["excludes_zero"])
        self.assertIsNone(metrics.paired_bootstrap({"only": [1.0, 2.0]})["low"])

    def test_registries_match_published_pins(self):
        import inference

        builds = config.registry("engines.json")["engines"]["llama.cpp-b13304"]["builds"]
        for legacy, name in (("ROCm", "rocm"), ("Vulkan", "vulkan")):
            for key in ("sha256", "size", "url"):
                self.assertEqual(builds[name][key], inference.ENGINES[legacy][key])
        pins = json.loads((ROOT / "linux/pins.json").read_text())
        for quant, model_id in (("Q4", "qwen4-35b-a3b-q4"), ("Q8", "qwen4-35b-a3b-q8")):
            mod = config.model(model_id)
            got = {f["path"]: f["sha256"] for f in [*mod["files"], mod["draft"]]}
            self.assertEqual(got, pins[quant])
        for mod in config.registry("models.json")["models"].values():
            self.assertRegex(mod["revision"], "^[0-9a-f]{40}$")
            for f in mod["files"]:
                self.assertRegex(f["sha256"], "^[0-9a-f]{64}$")

    def test_cells(self):
        a = config.cell("radeon-8050s-96g", "rocm", "qwen4-35b-a3b-q4")
        self.assertEqual(a, config.cell("radeon-8050s-96g", "rocm", "qwen4-35b-a3b-q4"))
        digests = {a["config_digest"]}
        for args in (("radeon-8050s-96g", "vulkan", "qwen4-35b-a3b-q4"), ("radeon-8050s-96g", "rocm", "qwen4-35b-a3b-q8"), ("nvidia-cuda", "cuda", "qwen4-35b-a3b-q4"), ("radeon-8050s-96g", "rocm", "qwen4-35b-a3b-q4", {"flash_attention": "off"})):
            digests.add(config.cell(*args)["config_digest"])
        self.assertEqual(len(digests), 5)
        self.assertEqual(config.cell("nvidia-cuda", "cuda", "qwen3-8b-q4")["device_prefix"], "CUDA")
        self.assertEqual(config.cell("nvidia-cuda", "cuda", "qwen3-8b-q4")["memory_fit"]["verdict"], "unknown")
        with self.assertRaises(ValueError):
            config.cell("radeon-8050s-96g", "cuda", "qwen3-8b-q4")
        with self.assertRaises(ValueError):
            config.cell("radeon-8050s-96g", "rocm", "qwen3-8b-q4", {"typo": 1})
        with self.assertRaises(ValueError):
            config.profile("../engines")
        args = config.server_args("m.gguf", "ROCm0", 8, 1234, {"slots": 4, "slot_context": 4096})
        self.assertEqual(args[args.index("-c") + 1], "16384")
        self.assertIn("--no-cache-prompt", args)
        with self.assertRaises(ValueError):
            config.server_args("m.gguf", "ROCm0", 8, 1234, {"speculation": "draft-mtp"})

    def test_device_choice(self):
        pattern = config.profile("radeon-8050s-96g")["gpu"]["device_match"]
        self.assertEqual(config.choose_device("  Vulkan0: OTHER\n  Vulkan1: AMD Radeon 8050S Graphics (96 GiB)", "Vulkan", pattern), "Vulkan1")
        for bad in ("ROCm0: CPU", "Vulkan0: Radeon 8050S", "ROCm0: Radeon 8050S\nROCm1: Radeon 8050S"):
            with self.assertRaises(ValueError):
                config.choose_device(bad, "ROCm", pattern)
        nv = config.profile("nvidia-cuda")["gpu"]["device_match"]
        self.assertEqual(config.choose_device("CUDA0: NVIDIA GeForce RTX 5090 (32607 MiB, 31000 MiB free)", "CUDA", nv), "CUDA0")

    def test_log_evidence(self):
        log = """I llama_prepare_model_devices: using device ROCm0 (AMD Radeon 8050S Graphics) - 98116 MiB free
I load_tensors: offloaded 42/42 layers to GPU
I load_tensors:          CPU model buffer size = 10986.57 MiB
I load_tensors:        ROCm0 model buffer size = 21657.78 MiB
W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
W resolve_fused_ops: layer 3 is assigned to device ROCm0 but Flash Attention over K/V rows is assigned to device CPU (usually due to missing support)
I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 18432, kv_unified = 'false'
"""
        e = engine.evidence(log, "ROCm0")
        self.assertEqual((e["layers_on_gpu"], e["layers_total"], e["slot_context"]), (42, 42, 18432))
        self.assertEqual(e["model_buffer_mib"], {"CPU": 10986.57, "ROCm0": 21657.78})
        self.assertTrue(e["feature_on_cpu"] and e["feature_disabled"])
        self.assertEqual(e["verdict"], "full_offload_with_caveats")
        self.assertEqual(engine.evidence(log.replace("42/42", "30/42"), "ROCm0")["verdict"], "unexpected_fallback")
        self.assertEqual(engine.evidence(log, "ROCm1")["verdict"], "unknown")
        clean = "\n".join(l for l in log.splitlines() if "fused" not in l) + "\nI resolve_fused_ops: fused top-k mask enabled"
        self.assertEqual(engine.evidence(clean, "ROCm0")["verdict"], "full_offload")
        self.assertEqual(engine.evidence(clean + "ggml_vulkan: out of memory", "ROCm0")["verdict"], "out_of_memory")

    def test_pinned_file_lookup(self):
        import hashlib

        with tempfile.TemporaryDirectory() as td:
            engine.HOME = Path(td) / "home"
            staged = Path(td) / "cache"
            staged.mkdir()
            (staged / "w.gguf").write_bytes(b"weights")
            entry = {"path": "sub/w.gguf", "size": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}
            target = engine.HOME / "models" / "m" / "sub" / "w.gguf"
            self.assertEqual(engine.obtain(entry, "http://127.0.0.1:1/x", target, [staged], offline=True), staged / "w.gguf")
            with self.assertRaisesRegex(engine.CellFailure, "mismatch"):
                engine.obtain({**entry, "sha256": "0" * 64}, "http://127.0.0.1:1/x", target, [staged], offline=True)
            with self.assertRaisesRegex(engine.CellFailure, "not staged"):
                engine.obtain(entry, "http://127.0.0.1:1/x", target, [], offline=True)

    def test_nvidia_csv(self):
        row = sensors.parse_nvidia("1024, 37, 215.50, 61\n2048, [N/A], [N/A], 40\n")
        self.assertEqual(row["gpu0_memory_used_bytes"], 1024 * 2**20)
        self.assertEqual((row["gpu0_board_power_uW"], row["gpu0_temp_mC"], row["gpu1_temp_mC"]), (215500000, 61000, 40000))
        self.assertNotIn("gpu1_board_power_uW", row)

    def test_telemetry_file(self):
        with tempfile.TemporaryDirectory() as td:
            with sensors.record(Path(td) / "t.jsonl", "none", interval=0.05) as stats:
                time.sleep(0.2)
            rows = [json.loads(l) for l in (Path(td) / "t.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), stats["samples"])
            self.assertGreaterEqual(len(rows), 3)
            self.assertEqual(rows[0]["t"], 0.0)


if __name__ == "__main__":
    unittest.main()
