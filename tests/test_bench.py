"""Offline checks for the Windows benchmark runner."""

import io
import json
import subprocess
import tempfile
import unittest
import zipfile
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import fixed8050 as bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        for key, value in {
            "BASE": self.root,
            "CACHE": self.root / "downloads",
            "RESULT": self.root / "results",
        }.items():
            stack.enter_context(patch.object(bench, key, value))
        stack.enter_context(patch.object(bench, "inventory"))
        stack.enter_context(patch.object(bench.telemetry, "record", return_value=nullcontext()))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.run_process = stack.enter_context(patch.object(subprocess, "run"))
        self.run_process.return_value = subprocess.CompletedProcess([], 60)

    def test_certificate_error_blocks_download(self):
        with patch.object(bench, "execute") as execute:
            output, info = bench.suite("gpu")
        execute.assert_not_called()
        self.assertEqual(info["status"], "failed")
        self.assertIn("curl.exe (60)", info["errors"][0])
        cmd = self.run_process.call_args.args[0]
        self.assertIn("--proto-redir", cmd)
        self.assertEqual(cmd.count("=https"), 2)
        self.assertNotIn("--insecure", cmd)
        with zipfile.ZipFile(output) as z:
            self.assertEqual(json.loads(z.read("run.json"))["status"], "failed")

    def test_reject_corrupt_archive(self):
        (self.root / bench.RELEASES["clpeak"]["name"]).write_bytes(b"bad zip")
        with patch.object(bench, "execute") as execute:
            _, info = bench.suite("gpu")
        self.run_process.assert_not_called()
        execute.assert_not_called()
        self.assertEqual(info["status"], "failed")
        self.assertIn("Checksum failed", info["errors"][0])

    def test_gpu_only_runs_without_model(self):
        def fake(args, log):
            if "--list-devices" in args:
                log.write_text("vulkan:0 AMD Radeon 8050S\n", encoding="utf8")
            else:
                self.assertIn("vulkan:0", args)
                Path(args[args.index("-o") + 1]).write_text(
                    json.dumps(
                        {
                            "devices": [
                                {
                                    "name": "Radeon 8050S",
                                    "backend": "Vulkan",
                                    "tests": [
                                        {
                                            "id": "single_precision_compute",
                                            "unit": "FLOPS",
                                            "metrics": [{"value": 1e12}],
                                        },
                                        {
                                            "id": "global_memory_bandwidth",
                                            "unit": "B/s",
                                            "metrics": [{"value": 2e11}],
                                        },
                                    ],
                                }
                            ]
                        }
                    ),
                    encoding="utf8",
                )
                log.write_text(str(self.root), encoding="utf8")
            return 0, 1.0

        with (
            patch.object(bench, "package", return_value=(Path("clpeak.exe"), {})),
            patch.object(bench, "execute", side_effect=fake),
            patch.object(bench, "model") as model,
        ):
            output, info = bench.suite("gpu")
        model.assert_not_called()
        self.run_process.assert_not_called()
        self.assertEqual(info["status"], "completed")
        with zipfile.ZipFile(output) as z:
            self.assertIn("gpu.clpeak.json", z.namelist())
            self.assertNotIn(str(self.root).encode(), z.read("gpu-benchmark.txt"))

    def setup_hip(self, stack):
        (self.root / "onnxruntime-genai.dll").touch()
        stack.enter_context(
            patch.object(bench, "package", return_value=(self.root / "model_benchmark.exe", {}))
        )
        stack.enter_context(patch.object(bench, "model", return_value=(self.root, "0" * 40)))
        stack.enter_context(patch.object(bench, "gpu_config", return_value=self.root))

    def fake_measurements(self, args, log, timeout):
        plan = args[-1]
        output = args[-2]
        rows = []
        for name, n, limit, reps, batch in bench.tps_check.PLANS[plan]:
            sample = dict(
                decode_tps=42.0, input_to_first_tps=900.0, ttft_ms=200.0, generated_per_sequence=limit
            )
            rows.append(
                dict(
                    sample,
                    name=name,
                    engine="HIP EP",
                    mode="plain",
                    prompt=n,
                    output_limit=limit,
                    repetitions=reps,
                    batch=batch,
                    samples=[sample] * reps,
                    status="ok",
                )
            )
        bench.write(output, dict(groups=rows, status="complete"))
        log.write_text("fixture", encoding="utf8")
        return 0, 1.0

    def test_legacy_35_bytes_and_exit_zero_cannot_pass(self):
        def empty(args, log, timeout):
            log.write_bytes(b"Execution provider: follow_config\r\n")
            self.assertEqual(log.stat().st_size, 35)
            return 0, 90.0

        with ExitStack() as stack:
            self.setup_hip(stack)
            execute = stack.enter_context(patch.object(bench, "execute", side_effect=empty))
            output, info = bench.suite("hip")
        self.assertEqual(info["status"], "failed")
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(info["progress"], "0/8")
        with zipfile.ZipFile(output) as z:
            self.assertIn("hip-main.txt", z.namelist())

    def test_partial_batch_keeps_results(self):
        def fake(args, log, timeout):
            if args[-1] == "b2":
                return 1, 0.3
            return self.fake_measurements(args, log, timeout)

        with ExitStack() as stack:
            self.setup_hip(stack)
            stack.enter_context(patch.object(bench, "execute", side_effect=fake))
            output, info = bench.suite("hip")
        self.assertEqual(info["status"], "partial")
        self.assertEqual(info["missing"], ["07-batch2"])
        self.assertEqual(info["comparisons"]["HIP last 10 vs first 10 (%)"], 0.0)
        with zipfile.ZipFile(output) as z:
            self.assertIn("hip-b4.json", z.namelist())
            self.assertIn("08-batch4", z.read("metrics.csv").decode("utf-8-sig"))

    def test_supplement_does_not_download(self):
        _, info = bench.suite("quick")
        self.run_process.assert_not_called()
        self.assertEqual(info["status"], "failed")
        self.assertIn("cache", info["errors"][0])
        self.assertFalse(bench.OFFLINE)

    def test_complete_suite(self):
        llama = bench.llama_windows

        def hw(folder, info):
            info["gpu_peaks"] = {"single_precision_compute": dict(value=1, unit="TFLOPS")}
            (folder / "unrelated.txt").write_text("must not be included", encoding="utf8")

        def cmd(args, env, result, stem, *rest):
            backend = stem.split("-")[1]
            if stem.endswith("devices"):
                return "", backend + "0: AMD Radeon 8050S Graphics"
            jobs = [(0, 128, 4096)] if stem.endswith("depth") else [(512, 0, 0), (4096, 0, 0), (0, 128, 0)]
            return json.dumps(
                [
                    dict(n_prompt=p, n_gen=g, n_depth=d, avg_ts=20, n_gpu_layers=999, devices=backend + "0")
                    for p, g, d in jobs
                ]
            ), ""

        def completion(request, ids, limit, mode):
            return dict(
                ttft_ms=22.0,
                prefill_tps=1400.0,
                decode_tps=30 if mode == "plain" else 45,
                generated_per_sequence=limit,
                draft_n=0 if mode == "plain" else 20,
                accepted=0 if mode == "plain" else 15,
            )

        with ExitStack() as stack:
            self.setup_hip(stack)
            stack.enter_context(patch.object(bench, "execute", side_effect=self.fake_measurements))
            stack.enter_context(patch.object(bench, "hardware", side_effect=hw))
            stack.enter_context(patch.object(llama, "weights", return_value=[self.root / "fake.gguf"] * 4))
            stack.enter_context(patch.object(llama, "command", side_effect=cmd))
            stack.enter_context(patch.object(llama, "local_server", return_value=nullcontext()))
            stack.enter_context(
                patch.object(llama, "make_prompts", return_value={n: [0] * n for n in (512, 2048, 16384)})
            )
            stack.enter_context(patch.object(llama, "completion", side_effect=completion))
            output, info = bench.suite("all")
        self.assertEqual(info["status"], "completed", info["errors"])
        self.assertEqual(info["progress"], "35/35")
        self.assertEqual(info["comparisons"]["llama-ROCm-mtp-2048 / plain (x)"], 1.5)
        self.assertEqual(info["tests"][-1]["acceptance_pct"], 75.0)
        with zipfile.ZipFile(output) as z:
            self.assertNotIn("unrelated.txt", z.namelist())
            self.assertEqual(len(json.loads(z.read("run.json"))["tests"]), 26)


if __name__ == "__main__":
    unittest.main()
