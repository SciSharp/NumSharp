"""NumPy side of empty_allocation_probe.cs. Print CSV to stdout, metadata to stderr."""
import gc
import os
import sys
import time
import numpy as np


def pin():
    if not os.environ.get("NS_PROBE_AFFINITY"):
        return
    mask = int(os.environ["NS_PROBE_AFFINITY"], 16)
    if sys.platform == "win32":
        import ctypes
        assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), mask)
    elif hasattr(os, "sched_setaffinity"):
        cores = {i for i in range(mask.bit_length()) if mask & (1 << i)}
        os.sched_setaffinity(0, cores)
        assert os.sched_getaffinity(0) == cores


def measure(fn, rounds, fills):
    def elapsed(count):
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        return (time.perf_counter_ns() - start) * 0.001 / count

    elapsed(2 if fills else 16)
    count = max(1, min(16384, int(4000 / max(0.01, elapsed(2 if fills else 64)))))
    elapsed(count)
    values = [elapsed(count) for _ in range(rounds)]
    return min(values), sum(values) / len(values), rounds * count


def cases(fills, matrices=False, squares=False):
    types = {"Boolean": "?", "SByte": "i1", "Byte": "u1", "Int16": "i2", "UInt16": "u2",
             "Char": "u2", "Half": "f2", "Int32": "i4", "UInt32": "u4", "Single": "f4",
             "Int64": "i8", "UInt64": "u8", "Double": "f8", "Decimal": "V16", "Complex": "c16"}
    for name, dt in types.items():
        for n in ((32, 316, 1024, 3162) if squares else (32, 316, 3162) if matrices else (1000, 100000, 10000000)):
            yield name, np.dtype(dt), n
    if matrices:
        return
    for limit in (2**23 if fills else 2**22, 2**24):
        for delta in (-1, 0, 1):
            yield "Single", np.dtype("f4"), limit + delta
    for name in ("S3", "U3", "T"):
        for n in (1000, 100000):
            yield name, np.dtype(name), n


def measure_matrices(name, dt, n, rounds, squares):
    if name == "Decimal":
        return
    ops = (("tri", "eyeC", "eyeF", "sumTri", "sumEyeC", "sumEyeF") if squares else
           ("eyeF", "eyeC", "tri", "triWide", "triZeros", "triOnes", "sumEyeF"))
    for op in ops:
        if squares and op not in ("tri", "sumTri") and name != "Single":
            continue
        if op == "sumTri" and name not in ("Byte", "Int16", "Single", "Double", "Complex"):
            continue
        if n != 3162 and op not in ("eyeF", "eyeC", "tri"):
            continue
        if op == "sumEyeF" and name not in ("Single", "Double", "Int32", "Int64"):
            continue
        gc.collect()
        eye = op in ("eyeC", "eyeF", "sumEyeF", "sumEyeC")
        order = "F" if op in ("eyeF", "sumEyeF") else "C"
        rows, cols = (16, n * n // 16) if op == "triWide" else (n, n)
        k = -rows if op == "triZeros" else cols - 1 if op == "triOnes" else 0
        fn = (lambda: np.eye(rows, cols, k, dt, order)) if eye else (lambda: np.tri(rows, cols, k, dt))
        a = fn()
        assert a.shape == (rows, cols) and a.dtype == dt and a.flags.owndata and a.flags.writeable
        assert a.flags.f_contiguous if order == "F" else a.flags.c_contiguous
        for i in (0, rows // 2, rows - 1):
            for j in (0, i, min(i + 1, cols - 1), cols - 1):
                assert a[i, j] == (j == i + k if eye else j <= i + k)
        del a
        if op.startswith("sum"):
            allocate = fn
            fn = lambda: np.sum(allocate())
            assert fn() == (n if eye else n * (n + 1) // 2)
        print(op, name, n, *measure(fn, rounds, True), sep=",", flush=True)


def main():
    pin()
    rounds = int(next((x.split("=")[1] for x in sys.argv if x.startswith("--rounds=")), "15"))
    print(f"NumPy {np.__version__}", file=sys.stderr)
    print("op,dtype,n,numpy_us,numpy_mean_us,numpy_calls")
    fills = "--fills" in sys.argv
    squares = "--squares" in sys.argv
    matrices = "--matrices" in sys.argv or squares
    items = list(cases(fills, matrices, squares))
    ops = ("ones", "ones_like", "full42", "full_like42", "full0", "full_like0", "sum_full0") if fills else ("empty", "empty_like")
    if "--reverse" in sys.argv:
        items.reverse()
    for name, dt, n in items:
        if matrices:
            measure_matrices(name, dt, n, rounds, squares)
            continue
        if fills and name == "Decimal":
            continue
        for op in ops:
            if op == "sum_full0" and name not in ("Single", "Double", "Int32", "Int64"):
                continue
            if fills and n not in (1000, 100000, 10000000) and op not in ("full42", "full0", "sum_full0"):
                continue
            gc.collect()
            proto = np.zeros(n, dtype=dt) if "like" in op else None
            fn = {
                "empty": lambda: np.empty(n, dtype=dt),
                "empty_like": lambda: np.empty_like(proto),
                "ones": lambda: np.ones(n, dtype=dt),
                "ones_like": lambda: np.ones_like(proto),
                "full42": lambda: np.full(n, 42, dtype=dt),
                "full_like42": lambda: np.full_like(proto, 42),
                "full0": lambda: np.full(n, 0, dtype=dt),
                "full_like0": lambda: np.full_like(proto, 0),
                "sum_full0": lambda: np.full(n, 0, dtype=dt),
            }[op]
            a = fn()
            assert a.shape == (n,) and a.strides == (dt.itemsize,) and a.dtype == dt
            assert a.flags.owndata and a.flags.writeable and a.flags.c_contiguous and a.flags.f_contiguous
            if proto is not None:
                assert not np.shares_memory(proto, a)
            if fills:
                expected = 1 if op.startswith("ones") else 42 if op.endswith("42") else 0
                value = np.array(expected, dtype=dt).item()
                assert a[0] == a[n // 2] == a[-1] == value
            elif name == "T":
                assert a[-1] == ""
            if op == "sum_full0":
                fn = lambda: np.sum(np.full(n, 0, dtype=dt))
                assert fn() == 0
            del a
            # V16 checks only the item width. Decimal has no native NumPy counterpart.
            if name != "Decimal":
                print(op, name, n, *measure(fn, rounds, fills), sep=",", flush=True)
            del proto


if __name__ == "__main__":
    main()
