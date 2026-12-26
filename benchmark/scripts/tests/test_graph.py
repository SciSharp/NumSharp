"""Regression tests for correctness, timing policy and benchmark composition."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH / "graph"))
sys.path.insert(0, str(BENCH))
import run_benchmark
import graph_sheet
from graph_report import performance_status, publish, scores
import paired_graph


class Stub:
    def __init__(self, name, events, bad=False):
        self.name, self.events, self.bad = name, events, bad
        self.version = "test"

    def check(self, case, expected, warmups):
        self.events.append(("check", self.name))
        if self.bad:
            raise ValueError("wrong answer")
        return dict(build=0.1, first=2.0)

    def send(self, cmd):
        self.events.append((cmd, self.name))

    def read(self):
        return "ready"

    def sample(self, count):
        self.events.append(("sample", self.name))
        return 0.5


class GraphTests(unittest.TestCase):
    def test_reject_wrong_dtype_shape_nan_and_wrong_last_element(self):
        a = np.arange(1000, dtype="float32")
        graph_sheet.verify(a, a.copy())
        for bad in (a.astype("float64"), a.reshape(500, 2), a.copy()):
            if bad.shape == a.shape and bad.dtype == a.dtype:
                bad[-1] = np.nan
            with self.assertRaises((ValueError, AssertionError)):
                graph_sheet.verify(bad, a)
        bad = a.copy()
        bad[-1] += 1
        with self.assertRaises(AssertionError):
            graph_sheet.verify(bad, a)

    def test_no_warmup_if_last_peer_is_wrong(self):
        events = []
        with self.assertRaises(ValueError):
            graph_sheet.race([Stub("ndexpr", events), Stub("numpy", events, True)], "ratio", None, "measure", 8)
        self.assertEqual([("check", "ndexpr"), ("check", "numpy")], events)

    def test_pass_is_one_call_and_light_rotates_workers(self):
        events = []
        workers = [Stub(name, events) for name in ("ndexpr", "numpy")]
        graph_sheet.race(workers, "ratio", None, "pass", 8)
        self.assertEqual([("check", "ndexpr"), ("check", "numpy"), ("skip", "ndexpr"), ("skip", "numpy")], events)
        events.clear()
        results = graph_sheet.race(workers, "ratio", None, "light", 8)
        order = [n for evt, n in events if evt == "sample"]
        self.assertEqual(["ndexpr", "numpy", "ndexpr", "numpy", "numpy", "ndexpr"], order[:6])
        self.assertEqual([0.5] * 4, results["ndexpr"]["samples_ms"])

    def test_fastest_comparison_requires_all_peers(self):
        def case(**times):
            return {"engines": {name: {"best_ms": ms} for name, ms in times.items()}}
        rows = [case(ndexpr=1, torch=3, jax=2), case(ndexpr=1, torch=2),
                case(ndexpr=2, torch=1, jax=3), case(ndexpr=1, torch=1, jax=2)]
        self.assertEqual((3, 1, 1.0), scores(rows, ["torch", "jax"]))
        self.assertEqual((0, 0, None), scores(rows, ["numexpr"]))
        self.assertEqual((0, 0, None), scores([case(ndexpr=1, numpy=21), case(ndexpr=0.0009, numpy=0.002)], ["numpy"]))

    def test_autograd_only_includes_automatic_derivatives(self):
        for case in ("gradient", "sgd"):
            self.assertEqual(["jax", "torch", "torch-compile"], [
                name for name in ("eager", "numpy", *graph_sheet.PEERS) if graph_sheet.supports(name, case)])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
    def test_compiled_training_cases_fit_one_persistent_worker(self):
        import torch

        # Exercise all twelve specializations in order. The eager backend tests Dynamo's
        # graph cache with small arrays and requires no native compiler.
        for dtype in ("float32", "float64"):
            for n in (8, 32, 128):
                rng = np.random.default_rng(247)
                inputs = [rng.uniform(0.125, 1.125, n).astype(dtype) for _ in "xyz"]
                tensors = tuple(map(torch.from_numpy, inputs))
                for case in graph_sheet.TRAIN:
                    with self.subTest(dtype=dtype, n=n, case=case):
                        run = torch.compile(graph_sheet.formula(torch, case), backend="eager",
                                            fullgraph=True, dynamic=False)
                        actual = run(*tensors)
                        expected = graph_sheet.formula(np, case)(*inputs)
                        for value, reference in zip(actual, expected, strict=True):
                            graph_sheet.verify(value.detach().numpy(), reference)

    def test_paired_quality_rejects_unmonitored_wide_and_unsteady_runs(self):
        clean = dict(np_ms=2, cs_ms=1, inputs="same", result="exact", ci_half=.01,
                     steady=True, jit_in_rounds=0)
        report = Mock()
        report.mean_ratio.return_value = 2
        report.bootstrap_ci.return_value = (1.98, 2.02)
        lab = SimpleNamespace(report=report)
        records = [{"status": "ok", "pass": p, "flags": [], "rounds": []} for p in (101, 2, 3)]
        for change in ({}, {"steady": False}, {"jit_in_rounds": 1}, {"ci_half": .03},
                       {"result": "value"}, {"inputs": "diff"}, {"np_ms": 21}):
            report.summarise.return_value = dict(clean, **change)
            verdict = paired_graph.quality(lab, records, performance_status)
            self.assertEqual(not change, verdict["accepted"])
        report.summarise.return_value = dict(clean)
        self.assertFalse(paired_graph.quality(lab, records[:2], performance_status)["accepted"])
        records[0]["flags"] = ["clock"]
        self.assertFalse(paired_graph.quality(lab, records, performance_status)["accepted"])
        del records[0]["flags"]
        self.assertFalse(paired_graph.quality(lab, records, performance_status)["accepted"])

    def test_steady_run_requires_a_live_monitor(self):
        with self.assertRaisesRegex(RuntimeError, "monitor"):
            paired_graph.ready(2, None)

    def test_installed_paired_runner_accepts_steady_pairs_and_rejects_interference(self):
        path = Path(os.getenv("NUMSHARP_WORKER1_LAB", "/root/bench/fftab"))
        if not (path / "judge_w1.py").exists():
            self.skipTest("worker1 paired harness is not installed")
        lab = paired_graph.load_lab(path)
        controller = paired_graph.controller(lab.runner, 2, float("inf"))

        class FixedWindow:
            def __init__(self, scale):
                self.calls = 100_000 // scale
                self.per_call = 1000 * scale

            def call(self, payload, *_):
                return dict(calls=self.calls, per_call_ns=self.per_call, ns=100_000_000,
                            jit=0, minflt=0, gc=0, t0=1, t1=1.1)

        pair = controller.measure([("np", FixedWindow(4)), ("cs", FixedWindow(2))], "test")
        self.assertTrue(pair["steady"])
        self.assertEqual(15, len(pair["rounds"]))
        self.assertEqual(30, len(controller.windows.getvalue().splitlines()))
        digest = {"hash": "test"}
        records = [dict(pair, pair="test", suite="graph", n=1000, dtype="float32", status="ok",
                        inputs={"cs": [digest], "np": [digest]},
                        results={"cs": dict(items=[digest]), "np": dict(items=[digest])},
                        **{"pass": p, "flags": []}) for p in range(1, 4)]
        verdict = paired_graph.quality(lab, records, performance_status)
        self.assertTrue(verdict["accepted"])
        self.assertEqual(2.0, verdict["stats"]["ratio"])
        records[-1]["flags"] = ["sibling"]
        self.assertFalse(paired_graph.quality(lab, records, performance_status)["accepted"])
    def test_interrupt_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            opts = SimpleNamespace(output=Path(folder), sizes=[10], cases=["affine", "ratio"], peers=[],
                                   depth="pass", resume=False)
            def worker(name, work, stack):
                return Stub(name, [])
            with patch.object(graph_sheet, "Worker", worker), patch.object(
                    graph_sheet, "race", side_effect=[{}, KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):
                    graph_sheet.run(opts, ["float32"], {"seed": 1, "utc": "a"})
            opts.resume = True
            with patch.object(graph_sheet, "Worker", worker), patch.object(graph_sheet, "race", return_value={}) as run:
                with self.assertRaises(ValueError):
                    graph_sheet.run(opts, ["float32"], {"seed": 2, "utc": "b"})
                rows = graph_sheet.run(opts, ["float32"], {"seed": 1, "utc": "b"})
                self.assertEqual(1, run.call_count)
                self.assertEqual(["affine", "ratio"], [r["case"] for r in rows])

    def test_publish_and_pass_do_not_mix(self):
        meta = dict(host="test", cpu="cpu", mask=12, depth="measure", source="abc", clock="unlocked",
                    versions={"ndexpr": "1", "numpy": "2"})
        rows = [dict(case="affine", dtype="float32", n=1000,
                     engines={k: dict(build=0.1, first=1, best_ms=v, median_ms=v)
                              for k, v in (("ndexpr", 1), ("numpy", 2))})]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            publish(folder, meta, rows)
            self.assertIn("2.00×", (folder / "graph_results.md").read_text(encoding="utf-8"))
            self.assertEqual(rows, json.loads((folder / "graph_results.json").read_text())["rows"])
            self.assertNotIn("__GRAPH_DATA__", (folder / "graph_results.html").read_text(encoding="utf-8"))
            publish(folder, dict(meta, depth="pass"), [])
            self.assertFalse((folder / "graph_results.html").exists())

    def test_opt_in_and_entry_point(self):
        parse = run_benchmark.parser().parse_args
        self.assertIsNone(parse([]).with_graph)
        self.assertEqual([], parse(["--with-graph"]).with_graph)
        self.assertEqual(["torch"], parse(["--with-graph", "torch"]).with_graph)
        with patch.object(run_benchmark.subprocess, "call", return_value=7) as call:
            self.assertEqual(7, run_benchmark.main(["graph", "--depth", "pass"]))
            self.assertEqual([sys.executable, run_benchmark.GRAPH_SHEET, "--depth", "pass"], call.call_args.args[0])

    def test_matrix_stage_has_its_own_report_and_no_bdn_discovery(self):
        args = run_benchmark.parser().parse_args(
            ["--with-graph", "jax", "--depth", "pass", "--skip-build", "--suites"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "bin" / "Release" / run_benchmark.TFM
            output.mkdir(parents=True)
            (output / "test.dll").write_bytes(b"test")
            session = Mock(stage_state={}, cells=[])
            report = root / "graph_results.md"

            def run(cmd, **kwargs):
                if "--benchmark-plan-json" in cmd:
                    self.assertEqual(root / "matrix.csproj", cmd[cmd.index("--project") + 1])
                    Path(cmd[-1]).write_text("[]")
                else:
                    self.assertEqual(run_benchmark.GRAPH_SHEET, cmd[1])
                    self.assertEqual(["--peers", "jax"], cmd[-2:])
                    self.assertEqual(root, cmd[cmd.index("--output") + 1])
                    report.write_text("verified")
                return SimpleNamespace(returncode=0)

            with (patch.object(run_benchmark, "run", side_effect=run),
                  patch.object(run_benchmark, "GRAPH_DIR", root),
                  patch.object(run_benchmark, "CSHARP_PROJ", root / "matrix.csproj"),
                  patch.object(run_benchmark, "apply_runner_controls", return_value=(Mock(), 1)),
                  patch.object(run_benchmark, "merge_reports") as merge,
                  patch.object(run_benchmark, "validate_execution_depth")):
                status = run_benchmark.execute_stages(args, root, session, ("float32",), False)
                self.assertEqual(0, status)
                self.assertEqual("complete", session.stage_state["subsystem:graph"])
                self.assertEqual(report, merge.call_args.args[1][0][2])


if __name__ == "__main__":
    unittest.main()
