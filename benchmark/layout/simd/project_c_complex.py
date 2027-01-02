"""Check per-component agreement before and after on complex inputs with cancellation."""
from contextlib import ExitStack
import argparse
from pathlib import Path
import tempfile

from project_c import audit, cases, generate, np, prepare
from summarize_project_a import check, table


def errors(want, got):
    check(np.isfinite(got).all() and np.isfinite(want).all(), "unexpected nonfinite")
    check(np.array_equal(np.signbit(want), np.signbit(got)), "changed component sign")
    a, b = want.view(np.uint64), got.view(np.uint64)
    return np.maximum(a, b) - np.minimum(a, b)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binaries", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cpus", type=int, nargs=2, required=True)
    p.add_argument("--tag", default="c6")
    args = p.parse_args()
    audit.pin(args.cpus)
    check(np.__version__ == "2.5.4", np.__version__)
    rows = []
    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        path = Path(work)
        workers = {}
        for tag in ("start", args.tag):
            dll = args.binaries / tag / "10" / "SimdAudit.dll"
            workers[tag], _ = stack.enter_context(audit.worker(dll, "stock", path))
        for suite in ("repeat", "broad"):
            for i, c in enumerate(cases(suite)):
                if c.dtype != "complex128" or c.op == "cbrt":
                    continue
                request, before, right, a, call = prepare(c, path, lambda *xs: generate(c, *xs))
                expected = call()
                want = expected.ravel().view(np.float64)
                result = []
                for run in workers.values():
                    got = run(request)
                    check(audit.verify(c, path, before, right, a, expected, None, got)
                          in ("exact", "ulp", "value"), (suite, i))
                    result.append(np.fromfile(path / "out.bin", dtype=np.float64))
                old, new = result
                x, y = errors(want, old), errors(want, new)
                rows.append(dict(suite=suite, id=i, function=c.op, layout=c.layout, components=want.size,
                                 before_over4=int((x > 4).sum()), after_over4=int((y > 4).sum()),
                                 newly_over4=int(((x <= 4) & (y > 4)).sum()),
                                 fixed=int(((x > 4) & (y <= 4)).sum()),
                                 before_ulp=int(x.max()), after_ulp=int(y.max()),
                                 before_abs=str(abs(want - old).max()), after_abs=str(abs(want - new).max())))
    table(args.output, rows)


if __name__ == "__main__":
    main()
