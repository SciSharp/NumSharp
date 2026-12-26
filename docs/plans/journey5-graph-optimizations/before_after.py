"""Interleave two frozen Release builds of NumSharp.Core in the same graph benchmark."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from unittest.mock import patch

GRAPH = Path(__file__).resolve().parents[3] / "benchmark" / "graph"
sys.path.insert(0, str(GRAPH))
import graph_sheet as lab
from benchmark_session import RunLock, atomic_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def managed(label, library, work, stack):
    # Share the exact same driver. Only the referenced library changes.
    folder = work / label
    folder.mkdir()
    for name in ("GraphBench.dll", "GraphBench.deps.json", "GraphBench.runtimeconfig.json"):
        shutil.copy2(lab.DLL.with_name(name), folder)
    shutil.copy2(library, folder / "NumSharp.dll")
    with patch.object(lab, "DLL", folder / "GraphBench.dll"):
        worker = lab.Worker("ndexpr", work, stack)
    worker.name = label
    return worker


def compare(args):
    output = args.output / "timings.json"
    meta = dict(before=sha(args.before), after=sha(args.after), driver=sha(lab.DLL),
                code={p.name: sha(p) for p in (Path(__file__), GRAPH / "graph_sheet.py", GRAPH / "graph_bench.py")},
                cases=args.cases, sizes=args.sizes, dtypes=args.dtypes, peers=args.peers,
                cpu=lab.processor(), platform=platform.platform(), seed=247, reverse=args.reverse)
    clock, affinity = lab.benchmark_host.apply_runner_controls()
    try:
        meta.update(affinity=affinity, clock=clock.summary)
        with tempfile.TemporaryDirectory(prefix="ndexpr-ab-") as tmp, ExitStack() as stack:
            work = Path(tmp)
            builds = [("before", args.before), ("after", args.after)]
            if args.reverse:
                builds.reverse()
            workers = [managed(label, path, work, stack) for label, path in builds]
            workers.extend(lab.Worker(p, work, stack) for p in args.peers
                           if any(lab.supports(p, c) for c in args.cases))
            meta["versions"] = {w.name: w.version for w in workers}
            if hasattr(os, "sched_getaffinity"):
                for w in workers:
                    cpus = os.sched_getaffinity(w.process.pid)
                    if len(cpus) != 2 or cpus != os.sched_getaffinity(0):
                        raise RuntimeError(f"{w.name} affinity differs from the two-CPU plan")
            rows = []
            if output.exists():
                saved = json.loads(output.read_text(encoding="utf-8"))
                if saved["metadata"] != meta:
                    raise ValueError(f"{output} belongs to a different run")
                rows = saved["rows"]
            done = {(r["case"], r["dtype"], r["n"]) for r in rows}
            for dtype in args.dtypes:
                for n in args.sizes:
                    for case in args.cases:
                        if (case, dtype, n) in done:
                            continue
                        print(case, dtype, n, flush=True)
                        inputs = lab.inputs_for(case, dtype, n, seed=247)
                        lab.save_inputs(work, inputs)
                        reference = lab.formula(lab.np, case)(*inputs)
                        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in inputs]
                        active = [w for w in workers if w.name in ("before", "after") or lab.supports(w.name, case)]
                        data = lab.race(active, case, reference, "measure", n, hashes)
                        a, b = data["before"], data["after"]
                        if a["results"] != b["results"]:
                            raise ValueError(f"Outputs differ between builds for {case} {dtype} {n}")
                        print(f"  {a['best_ms']:.7g} -> {b['best_ms']:.7g} ms, "
                              f"{a['best_ms'] / b['best_ms']:.3f}x", flush=True)
                        rows.append(dict(case=case, dtype=dtype, n=n, engines=data,
                                         input_shapes=[list(x.shape) for x in inputs]))
                        atomic_json(output, dict(metadata=meta, rows=rows))
                        del inputs, reference
    finally:
        clock.restore()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", required=True, type=Path, help="Baseline Release NumSharp.dll")
    p.add_argument("--after", required=True, type=Path, help="Candidate Release NumSharp.dll")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cases", nargs="+", choices=lab.CASES, default=list(lab.CASES))
    p.add_argument("--sizes", nargs="+", type=int, default=[1000, 100000])
    p.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    p.add_argument("--peers", nargs="*", choices=("numpy", *lab.PEERS), default=[])
    p.add_argument("--reverse", action="store_true")
    options = p.parse_args()
    if min(options.sizes) <= 0:
        p.error("Array lengths must be positive")
    for key in ("cases", "sizes", "peers", "dtypes"):
        setattr(options, key, list(dict.fromkeys(getattr(options, key))))
    with RunLock(options.output / ".graph"):
        compare(options)
