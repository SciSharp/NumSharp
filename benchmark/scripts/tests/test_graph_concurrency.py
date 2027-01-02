"""Bounded child-process waits, single-writer checkpoints and training-only selections."""

from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

BENCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCH / "graph"))
import graph_sheet
import paired_graph
from benchmark_session import RunLock


class GraphConcurrencyTests(unittest.TestCase):
    def test_startup_cannot_outlive_campaign_deadline(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            (folder / "graph_bench.py").write_text("import time\ntime.sleep(1.5)\n")
            with patch.object(graph_sheet, "HERE", folder):
                with self.assertRaisesRegex(TimeoutError, "jax"):
                    graph_sheet.Worker("jax", folder, stack, deadline=time.monotonic() + 0.15)

    def test_pilot_uses_a_single_budget_across_batches(self):
        remaining = []
        def sample(count, timeout):
            remaining.append(timeout)
            return 1.0
        clock = iter(range(100, 120))
        with patch.object(paired_graph, "time", SimpleNamespace(monotonic=lambda: next(clock))):
            paired_graph.Side(SimpleNamespace(sample=sample)).call(dict(cmd="pilot", target_ms=5), {}, 10)
        self.assertEqual([9, 8, 7, 6, 5], remaining)

    def test_failed_metadata_restores_host_controls(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            dll = folder / "GraphBench.dll"
            dll.touch()
            opts = SimpleNamespace(output=folder, skip_build=True, depth="pass")
            restored = []
            clock = SimpleNamespace(summary="test", restore=lambda: restored.append(True))
            stack.enter_context(patch.object(graph_sheet, "DLL", dll))
            stack.enter_context(patch.object(graph_sheet, "source", return_value="test"))
            stack.enter_context(patch.object(graph_sheet.benchmark_host, "apply_runner_controls",
                                             return_value=(clock, 0)))
            with self.assertRaises(FileNotFoundError):
                graph_sheet.run_locked(opts, ["float32"], None)
            self.assertEqual([True], restored)

    def test_deferred_pair_yields_to_the_next_job(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            dll = folder / "GraphBench.dll"
            dll.touch()
            (folder / "NumSharp.dll").touch()
            stack.enter_context(patch.object(paired_graph, "DLL", dll))
            stack.enter_context(patch.object(paired_graph, "source", return_value="test"))
            lab = SimpleNamespace(runner=graph_sheet, judge=graph_sheet)
            jobs = [(case, "float32", 10, "torch") for case in ("gradient", "sgd")]
            attempts = []
            def run(lab, job, attempt, *args, **kwargs):
                if attempt:
                    attempts.append((job[0], attempt))
                return dict(core=2, inputs=[], versions={}, status="deferred")
            stack.enter_context(patch.object(paired_graph, "one", run))
            opts = SimpleNamespace(minutes=1, audit=False, monitor=None)
            paired_graph.run_locked(opts, None, lab, jobs, folder)
            self.assertEqual([("gradient", 1), ("sgd", 1)], attempts)

    def test_exhausted_campaign_does_not_start_another_audit(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            dll = folder / "GraphBench.dll"
            dll.touch()
            (folder / "NumSharp.dll").touch()
            stack.enter_context(patch.object(paired_graph, "DLL", dll))
            stack.enter_context(patch.object(paired_graph, "source", return_value="test"))
            lab = SimpleNamespace(runner=graph_sheet, judge=graph_sheet)
            jobs = [("gradient", "float32", 10, "torch")]
            run = stack.enter_context(patch.object(paired_graph, "one", return_value={"core": 2}))
            opts = SimpleNamespace(minutes=0, audit=False, monitor=None)
            paired_graph.run_locked(opts, None, lab, jobs, folder)
            run.assert_not_called()
            self.assertIn("missing passes", (folder / "paired_results.md").read_text())

    def test_stalled_child_cannot_keep_a_pilot_or_window_open(self):
        for command in ("pilot", "window"):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                folder = Path(tmp)
                # A partial line defeats a readiness check followed by a blocking readline.
                # The child exits on its own too, so a regression cannot hang the test run.
                (folder / "graph_bench.py").write_text(
                    "import time\nprint('child', flush=True)\ninput()\n"
                    "print('1', end='', flush=True)\ntime.sleep(1.5)\n")
                with patch.object(graph_sheet, "HERE", folder):
                    worker = graph_sheet.Worker("jax", folder, stack)
                with patch.object(paired_graph, "faults", return_value=0):
                    with self.assertRaisesRegex(TimeoutError, "jax"):
                        paired_graph.Side(worker).call(dict(cmd=command, calls=1, target_ms=5), {}, 0.1)
                self.assertIsNotNone(worker.process.poll())

    def test_timed_training_rows_have_no_numpy_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            opts = SimpleNamespace(output=Path(tmp), peers=["jax"], cases=["gradient", "sgd"],
                                   depth="light", resume=False, sizes=[10])
            def worker(name, *_):
                return SimpleNamespace(name=name, version="test")
            def race(workers, *_):
                return {w.name: {"best_ms": 1} for w in workers}
            with patch.object(graph_sheet, "Worker", worker), patch.object(graph_sheet, "race", race):
                rows = graph_sheet.run(opts, ["float32"], {"seed": 247})
            self.assertEqual([{"ndexpr", "jax"}] * 2, [set(r["engines"]) for r in rows])

    def test_graph_writer_cannot_replace_an_active_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            for file in ("GraphBench.dll", "NumSharp.dll"):
                (folder / file).touch()
            stack.enter_context(patch.object(graph_sheet, "DLL", folder / "GraphBench.dll"))
            stack.enter_context(patch.object(sys, "argv", ["graph_sheet", "--output", tmp, "--skip-build"]))
            stack.enter_context(patch.object(graph_sheet, "source", return_value="test"))
            controls = stack.enter_context(patch.object(graph_sheet.benchmark_host, "apply_runner_controls"))
            controls.return_value = SimpleNamespace(summary="test", restore=lambda: None), "test"
            stack.enter_context(patch.object(graph_sheet, "run", return_value=[]))
            stack.enter_context(patch.object(graph_sheet, "publish"))
            # The parent benchmark session already owns run.lock.
            stack.enter_context(RunLock(folder))
            partial = folder / "graph_partial.json"
            partial.write_text("other writer")
            with RunLock(folder / ".graph"):
                with self.assertRaisesRegex(RuntimeError, "Another runner"):
                    graph_sheet.main()
                self.assertEqual("other writer", partial.read_text())
                controls.assert_not_called()
            graph_sheet.main()
            self.assertFalse(partial.exists())

    def test_paired_writer_cannot_overwrite_an_active_campaign(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            dll = folder / "GraphBench.dll"
            dll.touch()
            (folder / "NumSharp.dll").touch()
            stack.enter_context(patch.object(paired_graph, "DLL", dll))
            stack.enter_context(patch.object(paired_graph, "source", return_value="test"))
            stack.enter_context(patch.object(sys, "argv", ["paired_graph", "--output", tmp,
                                                           "--peers", "jax", "--audit"]))
            lab = SimpleNamespace(runner=graph_sheet, judge=graph_sheet)
            stack.enter_context(patch.object(paired_graph, "load_lab", return_value=lab))
            stack.enter_context(patch.object(paired_graph, "one", return_value={"core": 2}))
            with RunLock(folder / ".graph"):
                with self.assertRaisesRegex(RuntimeError, "Another runner"):
                    paired_graph.main()
                self.assertFalse((folder / "paired_config.json").exists())
            paired_graph.main()
            self.assertTrue((folder / "paired_config.json").exists())
