"""Separate the first fresh int16 result from repeated calls in fresh processes."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_d import OPS, cases, generate, np
from audit import pin
from summarize_project_a import check, table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binaries", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cpus", type=int, nargs=2, required=True)
    p.add_argument("--tag", default="d8")
    args = p.parse_args()
    check(np.__version__ == "2.5.4", np.__version__)
    root = args.binaries.resolve()
    pin(args.cpus)
    results = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        for suite in ("dense", "broad"):
            for op in OPS:
                c, = [c for c in cases(suite) if c.dtype == "int16" and c.shape == (100_000,) and c.op == op]
                x = generate(c, c.shape, c.dtype, op, False)
                x.tofile(path / "input.bin")
                getattr(np, op)(x).tofile(path / "expected.bin")
                for net in ("8", "10"):
                    probe = root / "firstpair" / net / "SortPair.dll"
                    dlls = [root / tag / net / "NumSharp.dll" for tag in ("ref", args.tag)]
                    for i in range(6):
                        reverse = i % 2
                        order = dlls[::-1] if reverse else dlls
                        lines = subprocess.check_output(["dotnet", probe, "--first-angle", *order,
                                                         "input.bin", "expected.bin", op], text=True, cwd=path)
                        rows = [list(map(float, line.split(","))) for line in lines.splitlines()]
                        before, after = reversed(rows) if reverse else rows
                        results.append(dict(net=net, function=op, suite=suite, trial=i, order="BA" if reverse else "AB",
                                            before_first_ns=before[0], after_first_ns=after[0],
                                            before_warm_ns=before[1], after_warm_ns=after[1]))
    table(args.out, results)


if __name__ == "__main__":
    main()
