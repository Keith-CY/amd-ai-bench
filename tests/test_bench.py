"""Offline checks for the Windows benchmark runner."""
import io
import json
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import fixed8050 as bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for key, value in {
            "BASE": self.root,
            "CACHE": self.root / "downloads",
            "RESULT": self.root / "results",
        }.items():
            stack.enter_context(patch.object(bench, key, value))
        stack.enter_context(patch.object(bench, "inventory"))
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
        self.assertIn("校验失败", info["errors"][0])

    def test_gpu_only_runs_without_model(self):
        def fake(args, log):
            if "--list-devices" in args:
                log.write_text("vulkan:0 AMD Radeon 8050S\n", encoding="utf8")
            else:
                self.assertIn("vulkan:0", args)
                Path(args[args.index("-o") + 1]).write_text("{}", encoding="utf8")
                log.write_text(str(self.root), encoding="utf8")
            return 0, 1.0

        with patch.object(bench, "package", return_value=(Path("clpeak.exe"), {})), \
                patch.object(bench, "execute", side_effect=fake), \
                patch.object(bench, "model") as model:
            output, info = bench.suite("gpu")
        model.assert_not_called()
        self.run_process.assert_not_called()
        self.assertEqual(info["status"], "completed")
        with zipfile.ZipFile(output) as z:
            self.assertIn("gpu.clpeak.json", z.namelist())
            self.assertNotIn(str(self.root).encode(), z.read("gpu-benchmark.txt"))

    def test_partial_batch_keeps_results(self):
        def fake(args, log, env):
            batch = args[args.index("-b") + 1]
            log.write_text("fixture", encoding="utf8")
            return (1 if batch == "2" else 0), 1.0

        with patch.object(bench, "hardware"), \
                patch.object(bench, "package", return_value=(Path("model_benchmark.exe"), {})), \
                patch.object(bench, "model", return_value=(self.root, "0" * 40)), \
                patch.object(bench, "gpu_config", return_value=self.root), \
                patch.object(bench, "execute", side_effect=fake):
            output, info = bench.suite("all")
        self.assertEqual(info["status"], "partial")
        self.assertEqual([x["exit"] for x in info["tests"][-3:]], [0, 1, 0])
        with zipfile.ZipFile(output) as z:
            self.assertIn("08-batch4.txt", z.namelist())


if __name__ == "__main__":
    unittest.main()
