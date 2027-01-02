"""Compare clip, rint, negative and conjugate using the SIMD audit's NumPy-first fixtures."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import warnings

import audit
from matrix import Case, CODES, LAYOUTS, np

OPS = ("clip", "rint", "negative", "conjugate")


def cases(suite):
    if suite == "large":
        for op in OPS:
            modes = ("limits", "limits-out") if op == "clip" else ("", "out")
            for n in (8_388_607, 8_388_608, 10_000_000):
                for mode in modes:
                    yield Case("large", op, "float64", "C", (n,), mode=mode)
        return
    for op in OPS:
        for dtype in CODES:
            if suite == "views":
                for layout in ("transpose-back", "transpose-both", "step-readonly"):
                    yield Case("views", op, dtype, layout, (17, 65))
                for layout in ("::7", "::-7"):
                    yield Case("line", op, dtype, layout, (257,))
                yield Case("singleton", op, dtype, "F", (2, 1, 65))
                if dtype not in ("char", "decimal") and np.dtype(dtype).itemsize > 1:
                    yield Case("byteorder", op, dtype, "swapped", (17, 65))
                    yield Case("decoded", op, dtype, "decoded", (17, 65))
                continue
            if suite == "dense":
                for n in (1000, 100_000):
                    yield Case("dense", op, dtype, "C", (n,))
                continue
            if suite == "grid":
                for layout in LAYOUTS:
                    yield Case("grid", op, dtype, layout, (33, 257))
                continue
            for layout in ("step3", "back-step", "back-step3", "both-reverse", "outer-step",
                           "transpose-inner", "padded", "step-align-off", "step-unaligned", "unaligned-readonly"):
                yield Case("views", op, dtype, layout, (5, 33))
            for layout, shape in (("C", ()), ("C", (0, 7)), ("C", (2, 0, 3)), ("C", (1, 1)),
                                  ("permuted", (7, 1, 33)), ("step-reverse", (5, 17))):
                yield Case("edges", op, dtype, layout, shape)
            for n in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65):
                yield Case("tail", op, dtype, "C", (n,))
            for layout in ("C", "F", "step", "row"):
                for mode in ("out", "masked", "out-step", "out-readonly", "alias", "overlap"):
                    if layout == "row" and mode in ("alias", "overlap"):
                        continue
                    yield Case("destination", op, dtype, layout, (7, 65), mode=mode)
            if dtype in ("float16", "float32", "float64", "complex128"):
                for layout in ("C", "step", "reverse", "row"):
                    yield Case("special", op, dtype, layout, (5, 65))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--suite", choices=["dense", "grid", "edges", "views", "large"], required=True)
    cli.add_argument("--dll", type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--pool", type=Path, help="Optional build with just the allocation changes")
    cli.add_argument("--cpus", type=int, nargs=2, required=True)
    cli.add_argument("--modes", nargs="+", choices=audit.OPTIONS, default=["stock"])
    cli.add_argument("--rounds", type=int, default=0)
    cli.add_argument("--ms", type=float, default=1)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--only", type=Path, help="Whitespace-separated IDs within the selected suite")
    args = cli.parse_args()
    if np.__version__ != "2.5.4" or args.modes[0] != "stock":
        cli.error("Use NumPy 2.5.4 and stock first")
    args.pause_ms = 0
    audit.pin(args.cpus)
    np.seterr(all="ignore")
    warnings.simplefilter("ignore", RuntimeWarning)
    selected = set(map(int, args.only.read_text().split())) if args.only else None
    tasks = [(i, c) for i, c in enumerate(cases(args.suite)) if selected is None or i in selected]
    if args.reverse:
        tasks.reverse()
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack, args.output.open("x") as f:
        workers = {}
        builds = [(m, args.dll, m) for m in args.modes]
        if args.baseline:
            builds.append(("baseline", args.baseline, "stock"))
        if args.pool:
            builds.append(("pool", args.pool, "stock"))
        for label, dll, mode in builds:
            fn, info = stack.enter_context(audit.worker(dll, mode, Path(temp)))
            workers[label] = fn
            print(label, info, flush=True)
        for index, c in tasks:
            row = audit.check(index, c, args, Path(temp), workers)
            record = dict(c._asdict(), **row)
            print(json.dumps(record, separators=(",", ":")), file=f, flush=True)
    print(len(tasks), "cases", flush=True)


if __name__ == "__main__":
    main()
