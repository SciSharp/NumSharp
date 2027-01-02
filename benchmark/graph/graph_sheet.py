#!/usr/bin/env python3
"""Run the same array graphs over shared inputs, with a correctness gate before every race."""

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import platform
import queue
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "scripts"))
from benchmark_modes import DEPTHS, parse_dtypes, selected
from benchmark_process import guard_process
from benchmark_session import RunLock, atomic_json
import benchmark_host
from bench_common import NS_ENV_EXTRA

# Set the limits before importing NumPy or launching a runtime.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
import numpy as np
from graph_bench import TRAIN_LABELS, formula, input_keys, inputs_for
from graph_report import publish

FORWARD = ("affine", "ratio", "shared", "horner", "select", "mse", "activation")
TRAIN = tuple(TRAIN_LABELS)
CASES = FORWARD + TRAIN
PEERS = ("numexpr", "numba", "jax", "torch", "torch-compile")
TIERS = (1_000, 100_000, 10_000_000)
DLL = HERE / "bin/Release/net10.0/GraphBench.dll"


def save_inputs(work, inputs):
    for key, value in zip("xyzuv", inputs):
        np.save(work / f"{key}.npy", value, allow_pickle=False)


def verify(actual, expected):
    expected = np.asarray(expected)
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(f"Result {actual.shape} {actual.dtype}, expected {expected.shape} {expected.dtype}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Nonfinite output on bounded inputs")
    # Reduction order and transcendental implementations can vary between runtimes.
    eps = np.finfo(expected.dtype).eps
    rtol = max(32 * eps, 1e-12) if expected.ndim == 0 else 32 * eps
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=8 * eps, equal_nan=False)


def digest(a):
    return dict(dtype=a.dtype.name, shape=list(a.shape), hash=hashlib.sha256(a.tobytes()).hexdigest(),
                sum=float(np.sum(a, dtype=np.float64)), nan=0)


class Worker:
    def __init__(self, engine, work, stack, core=None, deadline=math.inf):
        self.name = engine
        self.deadline = deadline
        self.path = work / "result.npy"
        cmd = ([sys.executable, HERE / "graph_bench.py", engine] if engine not in ("ndexpr", "eager") else
               ["dotnet", DLL, engine])
        env = {**os.environ, **NS_ENV_EXTRA}
        if core is not None:
            # The paired profile runs on Linux. Pin before the runtime creates helper threads.
            cmd = ["taskset", "-c", str(core), *cmd]
            env.update(DOTNET_ReadyToRun="0", DOTNET_TieredCompilation="0",
                       NUMSHARP_PAIRED_DISPOSE="1", NUMSHARP_BENCHMARK_AFFINITY=hex(1 << core))
        self.process = subprocess.Popen(
            cmd, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", env=env)
        # A reader owns stdout so an inherited pipe cannot trap cleanup in a buffered close.
        # A single thread per child also handles Windows pipes and incomplete lines.
        self.replies = queue.Queue()
        self.reader = threading.Thread(target=self._lines, name=f"graph-{engine}", daemon=True)
        stack.callback(self._close_reader)
        stack.enter_context(guard_process(self.process))
        stack.callback(self.stop)
        self.reader.start()
        self.version = self.read()

    def _lines(self):
        try:
            with self.process.stdout as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        raise RuntimeError(f"{self.name} sent an incomplete reply")
                    self.replies.put(line.strip())
        except Exception as error:
            self.replies.put(error)
        finally:
            self.replies.put(None)

    def _close_reader(self):
        if self.reader.ident is None:
            self.process.stdout.close()
        else:
            self.reader.join(timeout=1)

    def _kill(self):
        self.process.kill()
        self.process.wait(timeout=5)

    def stop(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._kill()

    def read(self, timeout=600):
        remaining = min(timeout, self.deadline - time.monotonic())
        try:
            if remaining <= 0:
                raise queue.Empty
            reply = self.replies.get(timeout=remaining)
        except queue.Empty:
            # A late response could be mistaken for the next sample. Retire this worker.
            self._kill()
            raise TimeoutError(f"{self.name} did not reply before the graph deadline") from None
        if isinstance(reply, Exception):
            raise reply
        if reply is None:
            raise RuntimeError(f"{self.name} exited before replying, status {self.process.poll()}")
        return reply

    def send(self, msg):
        print(msg, file=self.process.stdin, flush=True)

    def check(self, case, expected, warmups):
        self.path.unlink(missing_ok=True)
        for aux in self.path.parent.glob("auxiliary*.npy"):
            aux.unlink()
        self.send(f"{case} {warmups} {len(input_keys(case))}")
        times = json.loads(self.read())
        targets = expected if isinstance(expected, tuple) else (expected,)
        results = [self.path, *sorted(self.path.parent.glob("auxiliary*.npy"))]
        if len(results) != len(targets):
            raise ValueError(f"{self.name} failed validation for {case}: "
                             f"expected {len(targets)} outputs, received {len(results)}")
        times["results"] = []
        for i, (path, expected_value) in enumerate(zip(results, targets, strict=True)):
            try:
                value = np.load(path, allow_pickle=False)
                verify(value, expected_value)
                times["results"].append(digest(value))
                del value
            except (OSError, ValueError, AssertionError) as e:
                raise ValueError(f"{self.name} failed validation for {case} output {i}: {e}") from e
        return times

    def sample(self, count, timeout=600):
        self.send(count)
        ms = float(self.read(timeout))
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Bad time from {self.name}: {ms}")
        return ms


def race(workers, case, expected, depth, n, hashes=None):
    mode = DEPTHS[depth]
    warmups = min(mode.numpy_warmups, 1) if n >= 1_000_000 else mode.numpy_warmups
    data = {w.name: w.check(case, expected, warmups) for w in workers}
    observed = {tuple(t.get("inputs", ())) for t in data.values()}
    if len(observed) != 1 or (hashes is not None and tuple(hashes) not in observed):
        raise ValueError(f"Input bytes differ across runtimes for {case}")
    if depth == "pass":
        for w in workers:
            w.send("skip")
        return data
    for w in workers:
        w.send("warm")
        if w.read() != "ready":
            raise RuntimeError(f"{w.name} failed to warm up")
    rounds = 4 if depth == "light" else 9
    pilots = {w.name: w.sample(1) for w in workers}
    if max(pilots.values()) > 1000:
        rounds = 3
    budget = 200 / mode.numpy_budget_divisor
    for w in workers:
        calls = min(100_000, max(1, math.ceil(budget / rounds / pilots[w.name])))
        data[w.name].update(calls=calls, warmups=2 * warmups, samples_ms=[])
    for i in range(rounds):
        order = workers[i % len(workers):] + workers[:i % len(workers)]
        for w in order:
            times = data[w.name]
            times["samples_ms"].append(w.sample(times["calls"]))
    # The development runner shares the matrix's symmetric Tukey filter.
    # The paired lab uses the monitor and the pooled mean instead.
    sys.path.insert(0, str(HERE.parent / "NumSharp.Benchmark.Python"))
    from numpy_benchmark import _remove_outliers_tukey
    for w in workers:
        w.send("next")
        times = data[w.name]
        samples, times["outliers_removed"] = _remove_outliers_tukey(times["samples_ms"])
        times["best_ms"] = min(samples)
        times["median_ms"] = statistics.median(samples)
    return data


def supports(engine, case):
    if case in TRAIN:
        return engine in ("ndexpr", "torch", "torch-compile", "jax")
    return not (engine == "numexpr" and case == "mse")


def run(opts, dtypes, metadata):
    rows = []
    partial = opts.output / "graph_partial.json"
    with tempfile.TemporaryDirectory(prefix="numsharp-graph-") as folder, ExitStack() as stack:
        work = Path(folder)
        workers = [Worker(engine, work, stack) for engine in ("ndexpr", "eager", "numpy", *opts.peers)
                   if any(supports(engine, case) for case in opts.cases)]
        metadata.update(versions={w.name: w.version for w in workers}, dtypes=dtypes,
                        cases=list(opts.cases), sizes=list(opts.sizes), peers=opts.peers)
        if opts.resume and partial.exists():
            prior = json.loads(partial.read_text(encoding="utf-8"))
            if any(prior["metadata"].get(k) != v for k, v in metadata.items() if k != "utc"):
                raise ValueError(f"{partial} is from a different build, host or selection")
            rows = prior["rows"]
            metadata["utc"] = prior["metadata"]["utc"]
        done = {(r["dtype"], r["n"], r["case"]) for r in rows}
        for dtype in dtypes:
            for n in opts.sizes:
                todo = [c for c in opts.cases if (dtype, n, c) not in done]
                if not todo:
                    continue
                previous = None
                for case in todo:
                    print(f"{case} {dtype} {n:,}", flush=True)
                    fixture = "vector" if case in FORWARD or case in ("gradient", "sgd") else case
                    if fixture != previous:
                        inputs = inputs_for(case, dtype, n, metadata["seed"])
                        save_inputs(work, inputs)
                        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in inputs]
                        previous = fixture
                    expected = formula(np, case)(*inputs)
                    eligible = [w for w in workers if supports(w.name, case)]
                    results = race(eligible, case, expected, opts.depth, n, hashes)
                    del expected
                    rows.append(dict(case=case, dtype=dtype, n=n, input_shapes=[list(a.shape) for a in inputs],
                                     engines=results))
                    atomic_json(partial, dict(metadata=metadata, rows=rows))
                    if opts.depth != "pass":
                        elapsed = results["ndexpr"]["best_ms"]
                        ratios = [f"{'NPY' if peer == 'numpy' else peer}/NS {row['best_ms']/elapsed:.3g}"
                                  for peer, row in results.items() if peer != "ndexpr"]
                        print(", ".join([f"  NDExpr {elapsed:.5g} ms", *ratios]), flush=True)
        return rows


def source():
    # A worker1 source archive has no .git directory.
    rev = ROOT / ".source-commit"
    if rev.exists():
        return rev.read_text().strip()
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    except FileNotFoundError:
        return "unversioned"
    return p.stdout.strip() if p.returncode == 0 else "unversioned"


def processor():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse checked cases from an interrupted run")
    parser.add_argument("--depth", choices=DEPTHS, default="measure")
    parser.add_argument("--dtypes", default=os.getenv("NUMSHARP_BENCHMARK_DTYPES", "f32,f64"))
    parser.add_argument("--sizes", type=int, nargs="+", default=TIERS)
    parser.add_argument("--cases", choices=CASES, nargs="+")
    parser.add_argument("--peers", nargs="+", choices=PEERS, default=[])
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "graph")
    opts = parser.parse_args()
    dtypes = selected(("float32", "float64"), parse_dtypes(opts.dtypes))
    if not dtypes or min(opts.sizes) <= 0:
        parser.error("Select float32 or float64 and positive input sizes")
    opts.peers = list(dict.fromkeys(opts.peers))
    default_cases = CASES if any(supports(peer, "gradient") for peer in opts.peers) else FORWARD
    opts.cases = list(dict.fromkeys(opts.cases or default_cases))
    opts.sizes = list(dict.fromkeys(opts.sizes))
    for name in opts.peers:
        if not importlib.util.find_spec(name.split("-")[0]):
            parser.error(f"{name} is required for this comparison but is missing in {sys.executable}")
    if opts.depth != "pass" and set(TRAIN).intersection(opts.cases) and not any(
            supports(peer, "gradient") for peer in opts.peers):
        parser.error("A timed derivative comparison requires --peers jax, torch or torch-compile")
    # The top-level benchmark session owns run.lock. Direct graph runs share this separate lock.
    with RunLock(opts.output / ".graph"):
        run_locked(opts, dtypes, parser)


def run_locked(opts, dtypes, parser):
    if not opts.skip_build:
        subprocess.run(["dotnet", "build", HERE / "GraphBench.csproj", "-c", "Release",
                        "--nologo", "-v:q", "-clp:ErrorsOnly"], check=True, cwd=ROOT)
    if not DLL.is_file():
        parser.error("Build the Release graph runner before --skip-build")
    clock, mask = benchmark_host.apply_runner_controls()
    try:
        meta = dict(runner_sha256=hashlib.sha256(DLL.read_bytes()).hexdigest(), depth=opts.depth, mask=mask,
                    platform=platform.platform(), clock=clock.summary, seed=247, cpu=processor(),
                    host=platform.node(), source=source(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    python=sys.version.split()[0], driver_sha256=hashlib.sha256(
                        b"".join(p.read_bytes() for p in sorted(HERE.glob("graph_*.py")))).hexdigest(),
                    core_sha256=hashlib.sha256((DLL.parent / "NumSharp.dll").read_bytes()).hexdigest())
        rows = run(opts, dtypes, meta)
    finally:
        clock.restore()
    publish(opts.output, meta, rows)
    (opts.output / "graph_partial.json").unlink(missing_ok=True)
    print(f"{len(rows)} verified graphs. {opts.output}")


if __name__ == "__main__":
    main()
