"""Alternate two frozen engines in one process for each float32 100K operation."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import audit
from project_c import OPS, cases, generate, np

p = argparse.ArgumentParser()
p.add_argument("binaries", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--cpus", type=int, nargs=2, required=True)
p.add_argument("--tag", default="c6")
args = p.parse_args()
audit.pin(args.cpus)
if np.__version__ != "2.5.4":
    raise ValueError(np.__version__)
root = args.binaries
for op in OPS:
    c, = [c for c in cases("dense") if c.shape == (100_000,) and c.op == op and c.dtype == "float32"]
    x = generate(c, c.shape, c.dtype, op, False)
    fn = getattr(np, op)
    out = args.out / op
    out.mkdir(exist_ok=True, parents=True)
    x.tofile(out / "input.bin")
    fn(x).tofile(out / "expected.bin")
    with (out / "numpy.csv").open("x") as f:
        print("round,numpy_ns", file=f)
        for i in range(-3, 41):
            start = time.perf_counter_ns()
            for _ in range(24):
                fn(x)
            ns = (time.perf_counter_ns() - start) / 24
            if i >= 0:
                print(f"{i},{ns}", file=f)
    for net in ("8", "10"):
        for order, a, b in (("A", "start", args.tag), ("B", args.tag, "start")):
            with (out / f"{net}-{order}.csv").open("x") as log:
                subprocess.run(["dotnet", root / "pair" / net / "SortPair.dll",
                                root / a / net / "NumSharp.dll", root / b / net / "NumSharp.dll",
                                out / "input.bin", out / "expected.bin", op], stdout=log, check=True)
            print(op, net, order, flush=True)
