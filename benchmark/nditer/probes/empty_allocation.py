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


def measure(fn, rounds):
    def elapsed(count):
        start = time.perf_counter_ns()
        for _ in range(count):
            fn()
        return (time.perf_counter_ns() - start) * 0.001 / count

    elapsed(16)
    count = max(1, min(16384, int(4000 / max(0.01, elapsed(64)))))
    elapsed(count)
    values = [elapsed(count) for _ in range(rounds)]
    return min(values), sum(values) / len(values), rounds * count


def cases():
    types = {"Boolean": "?", "SByte": "i1", "Byte": "u1", "Int16": "i2", "UInt16": "u2",
             "Char": "u2", "Half": "f2", "Int32": "i4", "UInt32": "u4", "Single": "f4",
             "Int64": "i8", "UInt64": "u8", "Double": "f8", "Decimal": "V16", "Complex": "c16"}
    for name, dt in types.items():
        for n in (1000, 100000, 10000000):
            yield name, np.dtype(dt), n
    for limit in (2**22, 2**24):
        for delta in (-1, 0, 1):
            yield "Single", np.dtype("f4"), limit + delta
    for name in ("S3", "U3", "T"):
        for n in (1000, 100000):
            yield name, np.dtype(name), n


def main():
    pin()
    rounds = int(next((x.split("=")[1] for x in sys.argv if x.startswith("--rounds=")), "15"))
    print(f"NumPy {np.__version__}", file=sys.stderr)
    print("op,dtype,n,numpy_us,numpy_mean_us,numpy_calls")
    items = list(cases())
    if "--reverse" in sys.argv:
        items.reverse()
    for name, dt, n in items:
        for op in ("empty", "empty_like"):
            gc.collect()
            proto = None if op == "empty" else np.zeros(n, dtype=dt)
            fn = (lambda: np.empty(n, dtype=dt)) if op == "empty" else (lambda: np.empty_like(proto))
            a = fn()
            assert a.shape == (n,) and a.strides == (dt.itemsize,) and a.dtype == dt
            assert a.flags.owndata and a.flags.writeable and a.flags.c_contiguous and a.flags.f_contiguous
            if proto is not None:
                assert not np.shares_memory(proto, a)
            if name == "T":
                assert a[-1] == ""
            del a
            # V16 checks only the item width. Decimal has no native NumPy counterpart.
            if name != "Decimal":
                print(op, name, n, *measure(fn, rounds), sep=",", flush=True)
            del proto


if __name__ == "__main__":
    main()
