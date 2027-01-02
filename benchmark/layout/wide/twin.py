"""Build expected results and time NumPy for the managed worker2 selection."""
import csv
import ctypes
import hashlib
import math
import operator
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

if os.name == "nt":
    if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), 0x14):
        raise OSError("CPU pinning failed")

operators = dict(add=operator.add, subtract=operator.sub, multiply=operator.mul,
                 bitwise_and=operator.and_, bitwise_or=operator.or_, bitwise_xor=operator.xor)


def sample(op, route, dtype, tier):
    side = math.isqrt(tier)
    matrix = route in ("row", "col", "axis", "double", "matrixscalar")
    n = side * side if matrix else min(tier, 1000000) if route == "ndarray" else tier
    # Identical integer-valued patterns on both sides, including wraparound.
    def pattern(seed):
        rng = np.random.default_rng(seed)
        return rng.integers(0, 2 if dtype == "bool" else 32, 257).astype(dtype)

    x, y = pattern(42), pattern(43)
    if route.startswith("u32-"):
        # No early exit is possible unless the fixture plants a dtype bound.
        x = np.random.default_rng(42).integers(1, 0xffffffff, 4093, dtype=np.uint32)
        count = 2 * n if route == "u32-step" else n + (route == "u32-offset")
        a = np.resize(x, count)
        bounds = {"u32-first": 0, "u32-last": -1, "u32-last8": -8, "u32-last9": -9}
        if route in bounds:
            a[bounds[route]] = 0 if op == "min" else 0xffffffff
        elif route == "u32-offset":
            a = a[1:]
        elif route == "u32-step":
            a = a[1::2]
        elif route == "u32-reverse":
            a = a[::-1]
        elif route == "u32-fortran":
            a = a.reshape(1000, -1).T
        elif route != "u32-full":
            raise ValueError(route)
        f = np.amin if op == "min" else np.amax
        return x, y, lambda: f(a)
    if route in ("rising", "falling", "random64"):
        # The pattern for these controls spans the entire input.
        if route == "random64":
            x = np.random.default_rng(47).integers(0, 2**64, n, dtype=np.uint64).view(dtype)
        else:
            x = np.arange(n, dtype=np.int64) - n // 2
            if dtype == "uint64":
                x = x.astype(np.uint64) ^ np.uint64(1 << 63)
            if route == "falling":
                x = x[::-1].copy()
    a = np.resize(x, n)
    if matrix:
        a = a.reshape(side, side)
    if route == "col":
        b = np.resize(y, (side, 1))
    elif route == "row":
        b = np.resize(y, side)
    elif route in ("matrixscalar", "right", "left"):
        b = np.array(2, dtype=dtype)
    elif route in ("api", "operator") and op in operators:
        b = np.resize(y, n)
    if op in ("max", "min"):
        if route in ("method", "ndarray", "falling", "rising", "random64"):
            return x, y, getattr(a, op)
        f = getattr(np, ("a" if route in ("alias", "axis") else "") + op)
        return x, y, (lambda: f(a, axis=0)) if route == "axis" else (lambda: f(a))
    f = getattr(np, op) if route == "api" else operators[op]
    if route in ("self", "square"):
        return x, y, lambda: a * a
    if route == "cube":
        return x, y, lambda: a * a * a
    if route == "literal":
        return x, y, (lambda: a + 5) if op == "add" else (lambda: a * 2)
    if route == "slice":
        return x, y, lambda: a[n//10:9*n//10] * 2
    if route == "double":
        return x, y, lambda: a * 2.0
    if route == "left":
        return x, y, lambda: b - a
    return x, y, lambda: f(a, b)


def measure(fn, count):
    fn()
    start = time.perf_counter_ns()
    for _ in range(count):
        fn()
    return (time.perf_counter_ns() - start) / count


def prepare(fields):
    op, route, dtype, tier, _ = fields
    x, y, fn = sample(op, route, dtype, int(tier))
    result = np.asarray(fn())
    signature = (result.dtype.name, 'x'.join(map(str, result.shape)), hashlib.sha256(result).hexdigest())
    del result
    fn()
    cost = measure(fn, 3)
    count = max(1, min(50000, round(12000000 / cost)))
    return fn, count, [*signature, x.tobytes().hex(), y.tobytes().hex()]


def serve():
    # The .NET driver requests one warmed timing window between the
    # two C# windows. Keep I/O and setup outside all three timers.
    for line in sys.stdin:
        command = line.strip()
        if command == "time":
            print(measure(fn, count), flush=True)
        else:
            fn, count, signature = prepare(command.split(","))
            print(signature[2], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        serve()
        sys.exit(0)
    print("NumPy", np.__version__, flush=True)
    with Path(__file__).with_name("selection.csv").open() as source, open(sys.argv[1], "w", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        rows = csv.reader(source)
        writer.writerow(next(rows) + ["numpy_ns", "numpy_median_ns", "result", "shape", "sha256", "a", "b"])
        if "--uint32" in sys.argv or "--uint32-ends" in sys.argv:
            selected = [r for r in rows if r[0] in ("min", "max") and r[2] == "uint32"]
            sizes = (1_000_000, 4_194_303, 4_194_304, 4_194_305, 10_000_000, 10_000_001, 16_777_216)
            selected.extend([op, "u32-full", "uint32", str(n), ""]
                            for n in sizes for op in ("min", "max"))
            selected.extend([op, "u32-" + variant, "uint32", "10000000", ""]
                            for variant in ("first", "last", "offset", "reverse", "fortran", "step")
                            for op in ("min", "max"))
            if "--uint32-ends" in sys.argv:
                # The last vector starts at -8. Just outside it a bound must
                # still be found by the streaming loop or its scalar tail.
                selected.extend([op, route, "uint32", str(n), ""]
                                for n in (4095, 4096, 4097, 4_194_303, 4_194_304, 4_194_305,
                                          10_000_000, 10_000_001, 10_000_063)
                                for route in ("u32-last", "u32-last8", "u32-last9")
                                if (n, route) != (10_000_000, "u32-last")
                                for op in ("min", "max"))
            rows = selected
        elif "--controls" in sys.argv:
            rows = ([op, route, dtype, "100000", ""]
                    for op in ("min", "max")
                    for dtype in ("int64", "uint64")
                    for route in ("rising", "falling", "random64"))
        for i, row in enumerate(rows, 1):
            fn, count, signature = prepare(row)
            times = [measure(fn, count) for _ in range(11)]
            writer.writerow([*row, round(min(times), 3), round(statistics.median(times), 3), *signature])
            dest.flush()
        print(i, "cases")
