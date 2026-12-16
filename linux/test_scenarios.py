"""Offline contract tests. These fixtures never open sockets or use a model."""

import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench
import context
import inference
import scenario_report as report
import scenarios


def result(mode, n=51, finish="stop"):
    t = dict(
        cache_n=0,
        prompt_n=n,
        predicted_n=32,
        prompt_per_second=220,
        predicted_per_second=36 if mode == "mtp" else 24,
    )
    if mode == "mtp":
        t.update(draft_n=30, draft_n_accepted=21)
    return dict(
        choices=[dict(finish_reason=finish, message={"content": "fixture-answer"})],
        usage=dict(prompt_tokens=n, completion_tokens=32),
        timings=t,
    )


def count(text):
    return round(len(text) / (4 if text.isascii() else 1.4))


@contextmanager
def fake_runtime(folder, info):
    @contextmanager
    def server(quant, mode, ctx, label):
        def request(endpoint, payload=None, timeout=None):
            if endpoint == "/props":
                obj = dict(default_generation_settings={"n_ctx": ctx})
            elif endpoint == "/tokenize":
                obj = dict(tokens=[0] * count(payload["content"]))
            else:
                if (
                    endpoint != "/v1/chat/completions"
                    or payload["cache_prompt"]
                    or payload["chat_template_kwargs"]["enable_thinking"]
                    or payload["ignore_eos"]
                ):
                    raise ValueError("Unexpected generation settings")
                obj = result(mode, 18 + sum(count(m["content"]) for m in payload["messages"]))
            return io.BytesIO(json.dumps(obj).encode("utf8"))

        request.gpu_evidence = {"layers": 42, "of": 42}
        yield request

    yield server


class Workloads(unittest.TestCase):
    def test_schedule(self):
        for rounds in (1, 3):
            blocks = list(scenarios.schedule(rounds))
            self.assertEqual(len(set(blocks)), 4 * rounds)
            for r in range(1, rounds + 1):
                self.assertEqual(set((q, m) for i, q, m in blocks if i == r), set(scenarios.CONFIGS))
        self.assertEqual(len(list(context.plan())), 84)
        self.assertEqual(len(list(context.plan(scan=True))), 8)
        self.assertEqual(len({j[2:4] + j[5:] for j in context.plan()}), 28)

    def test_invalid_counters_and_cache(self):
        for field, bad in (
            ("cache_n", 1),
            ("draft_n", 0),
            ("draft_n_accepted", 40),
            ("predicted_n", 31),
            ("predicted_per_second", float("nan")),
        ):
            response = result("mtp")
            response["timings"][field] = bad
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                scenarios.extract(response, 1, "mtp", 64)
        with self.assertRaises(RuntimeError):
            scenarios.extract(result("mtp"), 1, "plain", 64)
        with self.assertRaises(RuntimeError):
            scenarios.extract(dict(result("plain"), truncated=True), 1, "plain", 64)
        capped = scenarios.extract(result("plain", finish="length"), 1, "plain", 32)
        self.assertIsNone(capped["acceptance_pct"])
        self.assertEqual(capped["finish"], "length")

    def test_aggregation(self):
        rows = []
        for rep, (accepted, draft, off, on) in enumerate([(1, 2, 2, 4), (8, 8, 10, 10), (0, 5, 1, 3)], 1):
            for mode, rate in (("plain", off), ("mtp", on)):
                row = scenarios.extract(result(mode), 1, mode, 64)
                row.update(
                    quant="Q8",
                    mode=mode,
                    scene="chat",
                    lang="en",
                    rep=rep,
                    target=0,
                    id="chat-1",
                    prompt_sha256="p",
                    limit=64,
                    decode_tps=rate,
                )
                if mode == "mtp":
                    row.update(accepted=accepted, draft_n=draft, acceptance_pct=100 * accepted / draft)
                rows.append(row)
        self.assertEqual(len(report.pairs(rows[:-1])), 2)
        s = next(report.summarize(report.pairs(rows)))
        self.assertEqual(s["acceptance_pct"], 60)
        self.assertEqual(s["speedup"], 2)
        with self.assertRaises(ValueError):
            report.pairs(rows + rows[:1])
        rows[0]["prompt_sha256"] = "changed"
        with self.assertRaises(ValueError):
            report.pairs(rows)

    def test_offload(self):
        log = "load_tensors: offloaded 42/42 layers to GPU\nloading draft model"
        self.assertIsNotNone(inference.main_evidence(log, "ROCm0"))
        with self.assertRaises(RuntimeError):
            inference.main_evidence(log.replace("42/42", "20/42"), "ROCm0")
        self.assertIsNone(inference.main_evidence("loading draft model\n" + log, "ROCm0"))

    def test_stop_resume_and_archive(self):
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(bench, "BASE", Path(td).resolve()),
            redirect_stdout(io.StringIO()),
        ):
            job = "task-TestCase"
            folder = bench.BASE / "results" / job
            stop = bench.BASE / (job + ".stop")
            save = scenarios.persist

            def interrupt(folder, info, rows):
                save(folder, info, rows)
                if len(rows) == 19:
                    stop.touch()

            with patch.object(scenarios, "persist", interrupt):
                self.assertEqual(scenarios.run(job, 3, fake_runtime), 2)
            old = json.loads((folder / "observations.json").read_text())
            self.assertEqual(len(old), 19)
            stop.unlink()
            with self.assertRaises(RuntimeError):
                scenarios.run(job, 1, fake_runtime)
            self.assertEqual(scenarios.run(job, 3, fake_runtime), 0)
            rows = json.loads((folder / "observations.json").read_text())
            self.assertEqual(rows[:19], old)
            self.assertEqual(len(rows), 192)
            self.assertEqual(len(report.pairs(rows)), 96)
            self.assertEqual({r["target"] for r in rows}, {0, 8192, 32768})
            with (folder / "summary.csv").open(encoding="utf-8-sig") as f:
                table = list(csv.DictReader(f))
            self.assertEqual(len(table), 8)
            for rec in table:
                self.assertEqual(
                    (int(rec["pairs"]), float(rec["speedup"]), float(rec["acceptance_pct"])), (12, 1.5, 70)
                )
            with zipfile.ZipFile(bench.BASE / (job + ".zip")) as archive:
                self.assertIsNone(archive.testzip())
                self.assertIn("report.html", archive.namelist())
                for name in archive.namelist():
                    self.assertNotIn(b"fixture-answer", archive.read(name))


if __name__ == "__main__":
    unittest.main()
