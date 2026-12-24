"""Same-process control using frozen builds from the Project B timing matrix."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import audit
from project_b import inputs, np

p = argparse.ArgumentParser()
p.add_argument("binaries", type=Path, help="Contains start, v8 and pair, each with 8 and 10 subdirectories")
p.add_argument("results", type=Path)
p.add_argument("--cpus", type=int, nargs=2, required=True)
args = p.parse_args()
audit.pin(args.cpus)
if np.__version__ != "2.5.4":
    raise ValueError(np.__version__)
out = args.results
out.mkdir(exist_ok=True, parents=True)
x = inputs((1000,), "float64", "sort", "random")
expected = np.sort(x)
x.tofile(out / "input.bin")
expected.tofile(out / "expected.bin")


def run():
    a = x.copy()
    a.sort()
    return a


if run().tobytes() != expected.tobytes():
    raise ValueError("copy and sort")
with (out / "numpy.csv").open("x") as f:
    print("round,numpy_ns", file=f)
    for i in range(-3, 41):
        start = time.perf_counter_ns()
        for _ in range(1536):
            run()
        ns = (time.perf_counter_ns() - start) / 1536
        if i >= 0:
            print(f"{i},{ns}", file=f)

for net in ("8", "10"):
    for label, a, b in (("A", "start", "v8"), ("B", "v8", "start")):
        with (out / f"{net}-{label}.csv").open("x") as log:
            subprocess.run(["dotnet", args.binaries / "pair" / net / "SortPair.dll",
                            args.binaries / a / net / "NumSharp.dll", args.binaries / b / net / "NumSharp.dll",
                            out / "input.bin", out / "expected.bin"], stdout=log, check=True)
        print(net, label, flush=True)
