#!/usr/bin/env python3
"""Run individual graph comparisons with the repository's Linux paired runner and worker1's judge.

Use the lab launcher for measured passes. --audit checks inputs and outputs without changing host settings.
The runner lives on the benchmark branch, also installed in worker1's A/B tree.
"""

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from graph_sheet import (CASES, DLL, FORWARD, HERE, PEERS, Worker, digest,
                         formula, np, parse_dtypes, selected, source, supports)
from benchmark_session import RunLock, atomic_json
from graph_report import performance_status


def load_lab(lab):
    sys.path[:0] = [str(lab), str(lab / "new/benchmark/worker2")]
    import judge_w1  # applies worker1's TSC calibration, guest exclusions and re-run pools
    import paired_plan
    import paired_report
    import paired_run
    return SimpleNamespace(judge=judge_w1.pr, plan=paired_plan, report=paired_report, runner=paired_run)


def faults(pid):
    # /proc/pid/stat field 10, after the final ')' of the command name.
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[7])


class Side:
    """Adapt an already verified graph worker to paired_run's pilot/window protocol."""

    def __init__(self, worker):
        self.worker = worker

    def call(self, payload, events, timeout):
        deadline = time.monotonic() + timeout
        if payload["cmd"] == "pilot":
            # PairedWorker.Pilot: grow a warm batch to 5 ms and confirm cheap calls.
            def measure(count):
                return self.worker.sample(count, timeout=deadline - time.monotonic())

            measure(2)
            calls = 1
            while True:
                ms = measure(calls)
                if ms * calls >= 5 or calls >= 1 << 30:
                    break
                calls *= 4
            if ms < 20:
                ms = min(ms, measure(calls))
            return dict(calls=max(1, round(payload["target_ms"] / ms)), per_call_ns=ms * 1e6)
        if payload["cmd"] != "window":
            raise ValueError(payload["cmd"])
        count = int(payload["calls"])
        pid = self.worker.process.pid
        before = faults(pid)
        t0 = time.time()
        self.worker.send(f"w{count}")
        result = json.loads(self.worker.read(timeout=deadline - time.monotonic()))
        t1 = time.time()
        if not math.isfinite(result["ns"]) or result["ns"] <= 0:
            raise ValueError("Nonpositive or invalid duration")
        return dict(result, per_call_ns=result["ns"] / count, calls=count,
                    minflt=faults(pid) - before, t0=t0, t1=t1)


def ready(core, monitor):
    if not monitor or not monitor.is_file() or time.time() - monitor.stat().st_mtime > 5:
        raise RuntimeError("A live worker1 monitor must cover measurements")
    cpu = Path("/sys/devices/system/cpu")
    if (cpu / "intel_pstate/no_turbo").read_text().strip() != "1":
        raise RuntimeError("worker1 turbo is active")
    if any((cpu / f"cpu{c}/cpufreq/scaling_{limit}_freq").read_text().strip() != "3000000"
           for c in (core, core + 10) for limit in ("min", "max")):
        raise RuntimeError("Clock limits for the core and its sibling must be 3000 MHz")


def controller(runner, core, deadline):
    """Use the existing estimator and window recorder with graph workers in place of BDN cases."""
    class GraphTiming(runner.Orchestrator):
        def __init__(self):
            self.args = SimpleNamespace(core=core, fixed_mhz=3000, target_ms=100.0, rounds=15,
                                        max_rounds=60, steady_k=5, steady_spread=0.02, warmup_max_s=8.0,
                                        ci_target=0.02, min_pair_s=20, max_call_s=20.0, window_timeout_factor=40.0)
            self.windows = io.StringIO()

        def time_left(self):
            return deadline - time.monotonic()

    return GraphTiming()


def one(lab, job, attempt, monitor, deadline, audit=False):
    case, dtype, n, peer = job
    key = f"{case}.{dtype}.{n}"
    pair = f"{key}.{peer}"
    core = lab.plan.core_of(key, list(range(2, 10)))
    if not audit:
        ready(core, monitor)
    record = dict(pair=pair, suite="graph", op=case, dtype=dtype, n=n, peer=peer, core=core,
                  fixed_mhz=3000 if not audit else None, status="audited", **{"pass": attempt})
    with tempfile.TemporaryDirectory(prefix="graph-pair-") as tmp, ExitStack() as stack:
        work = Path(tmp)
        rng = np.random.default_rng(247)
        inputs = [rng.uniform(0.125, 1.125, n).astype(dtype) for _ in "xyz"]
        for k, a in zip("xyz", inputs):
            np.save(work / f"{k}.npy", a, allow_pickle=False)
        expected = formula(np, case)(*inputs)
        buffers = [digest(a) for a in inputs]
        record["inputs"] = {}
        record["results"], record["versions"] = {}, {}
        sides = []
        for label, engine in [("np", peer), ("cs", "ndexpr")]:
            w = Worker(engine, work, stack, core, deadline=deadline)
            if os.sched_getaffinity(w.process.pid) != {core}:
                raise RuntimeError(f"{engine} did not keep CPU {core}")
            details = w.check(case, expected, 0)
            if details["inputs"] != [buf["hash"] for buf in buffers]:
                raise ValueError(f"{engine} read different inputs for {key}")
            record["inputs"][label] = buffers
            record["versions"][engine] = w.version
            record["results"][label] = {"items": details["results"]}
            sides.append((label, Side(w)))
        if audit:
            return record
        for _, side in sides:
            side.worker.send("warm")
            if side.worker.read() != "ready":
                raise RuntimeError("Warm-up handshake failed")
        # Use the very same adaptive loop, steady-state test, order flips and CI as the op matrix.
        runner = lab.runner
        ctx = controller(runner, core, deadline)
        try:
            record.update(ctx.measure(sides, pair), status="ok")
        except runner.TooSlow:
            record["status"] = "too_slow"
        except runner.Deferred:
            record["status"] = "deferred"
        record["windows"] = [json.loads(line) for line in ctx.windows.getvalue().splitlines()]
        for _, side in sides:
            side.worker.send("next")
    # Both workers exit after each pair. The next pass starts with new GC, pool and allocator state.
    return record


def judgement(lab, monitor, record):
    ready(record["core"], monitor)
    time.sleep(2)  # the sample ending after the final measured window must be present
    windows = [dict(w, **{"pass": record["pass"]}) for w in record["windows"]]
    judged = lab.judge.judge_all([str(monitor)], windows)
    if not windows or len(judged) != len(windows):
        return ["unmonitored"]
    return sorted({flag for window in judged for flag in window["flags"]})


def quality(lab, records, status):
    """Each independent pass contributes its latest attempt. Never select by speed."""
    passes = [r for r in records if r["status"] == "ok"]
    if len(passes) != 3 or {r["pass"] % 100 for r in passes} != {1, 2, 3}:
        return dict(accepted=False, reasons=["missing passes"])
    stats = lab.report.summarise(passes)
    rounds = [window for r in passes for window in r["rounds"]]
    stats["lower"], stats["upper"] = lab.report.bootstrap_ci(rounds, lab.report.mean_ratio, samples=2000, seed=7)
    flags = {flag for r in passes for flag in r.get("flags", ["unmonitored"])}
    if not stats["steady"]:
        flags.add("warm-up")
    if stats["jit_in_rounds"]:
        flags.add("JIT")
    if stats["ci_half"] > 0.02:
        flags.add("wide CI")
    if stats["inputs"] != "same" or stats["result"] not in ("exact", "close"):
        flags.add("audit")
    _, _, band = status(stats["np_ms"], stats["cs_ms"])
    if band in ("no_data", "negligible", "failed"):
        flags.add(band)
    ratios = [lab.report.mean_ratio(r["rounds"]) for r in passes]
    stats.update(pass_ratios=ratios, pass_spread=max(ratios) / min(ratios) - 1)
    return dict(accepted=not flags, reasons=sorted(flags), stats=stats, band=band)


def summary(folder, lab, results):
    scored = []
    for pair in results:
        scored.append(dict(pair, **quality(lab, pair["passes"], performance_status)))
    md = ["# Paired expression results on worker1", "",
          "Each row compares matched workloads on the same core. A ratio above 1 favors NDExpr. "
          "Only accepted comparisons contribute to totals. A win requires the 95% interval to clear 1.", "",
          "| Track | Peer | Accepted / planned | Wins | Ratio of means, geometric mean |",
          "|---|---|---:|---:|---:|"]
    for track, peer in sorted({(r["track"], r["peer"]) for r in scored}):
        group = [r for r in scored if (r["track"], r["peer"]) == (track, peer)]
        good = [r["stats"] for r in group if r["accepted"]]
        wins = sum(s["lower"] > 1 for s in good)
        geo = f"{statistics.geometric_mean(s['ratio'] for s in good):.3f}×" if good else "—"
        md.append(f"| {track} | {peer} | {len(good)} / {len(group)} | {wins} | {geo} |")
    md += ["", "| Pair | CPU | Passes | Ratio | 95% interval | Status |", "|---|---:|---:|---:|---|---|"]
    for r in scored:
        s = r.get("stats")
        ratio = f"{s['ratio']:.4g}" if s else "—"
        ci = f"{s['lower']:.4g} – {s['upper']:.4g}" if s else "—"
        state = "accepted" if r["accepted"] else ", ".join(r["reasons"])
        md.append(f"| {r['id']} | {r.get('core', '—')} | {len(r['passes'])} | {ratio} | {ci} | {state} |")
    atomic_json(folder / "paired_results.json", scored)
    (folder / "paired_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lab", type=Path, default=Path("/root/bench/fftab"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", choices=CASES, default=["gradient"])
    ap.add_argument("--peers", nargs="+", choices=("numpy", "eager", *PEERS), required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[100_000])
    ap.add_argument("--dtypes", default="f32")
    ap.add_argument("--monitor", type=Path)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--minutes", type=float, default=8.5)
    opts = ap.parse_args()
    lab = load_lab(opts.lab)
    dtypes = selected(("float32", "float64"), parse_dtypes(opts.dtypes))
    jobs = list(dict.fromkeys(job for job in itertools.product(opts.cases, dtypes, opts.sizes, opts.peers)
                              if supports(job[3], job[0])))
    if not jobs or min(opts.sizes) <= 0:
        ap.error("No supported graph and framework pairs")
    output = opts.output.resolve()
    with RunLock(output / ".graph"):
        run_locked(opts, ap, lab, jobs, output)


def run_locked(opts, ap, lab, jobs, output):
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    meta = dict(source=source(), core=sha(DLL.parent / "NumSharp.dll"), driver=sha(DLL),
                runner=sha(lab.runner.__file__), judge=sha(lab.judge.__file__),
                scripts={p.name: sha(p) for p in HERE.glob("*.py")}, jobs=[list(job) for job in jobs])
    manifest = output / "paired_config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        ap.error("Use a new folder for a different build or plan")
    atomic_json(manifest, meta)
    # An audit-only run has no measurement slot. Individual worker replies still have a timeout.
    deadline = math.inf if opts.audit else time.monotonic() + 60 * opts.minutes
    results = []
    for job in jobs:
        case, dtype, n, peer = job
        key = f"{case}.{dtype}.{n}.{peer}"
        row = dict(id=key, track="forward" if case in FORWARD else case, peer=peer, passes=[])
        results.append(row)
        audit = output / (key + ".audit.json")
        if not audit.exists():
            if time.monotonic() >= deadline:
                continue
            print("audit", key, flush=True)
            atomic_json(audit, one(lab, job, 0, None, deadline, audit=True))
        info = json.loads(audit.read_text())
        row["core"] = info["core"]
        if opts.audit:
            continue
        deferred = False
        for pass_id in (1, 2, 3):
            for retry in range(3):
                attempt = pass_id + 100 * retry
                path = output / f"{key}.p{attempt}.json"
                if not path.exists():
                    if time.monotonic() + 25 >= deadline:
                        break
                    print("measure", key, "pass", attempt, flush=True)
                    r = one(lab, job, attempt, opts.monitor, deadline)
                    if r["status"] == "deferred":
                        # The same pair cannot fit its second or third pass in the remaining
                        # time either. Let another workload use the rest of this slot.
                        deferred = True
                        break
                    if any(r[k] != info[k] for k in ("inputs", "versions", "core")):
                        raise RuntimeError(f"{key} changed since the audit")
                    if r["status"] == "ok":
                        r["flags"] = judgement(lab, opts.monitor, r)
                    atomic_json(path, r)
                r = json.loads(path.read_text())
                if r["status"] != "ok" or not r["flags"] or retry == 2:
                    row["passes"].append(r)
                    break
            if deferred or (row["passes"] and row["passes"][-1]["status"] == "too_slow"):
                break
    if not opts.audit:
        summary(output, lab, results)


if __name__ == "__main__":
    main()
