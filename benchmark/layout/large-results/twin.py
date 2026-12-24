"""Write NumPy references and timings for the large-result probe. Run in scratch space."""
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

if os.name == "nt":
    import ctypes
    if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), 0x14):
        raise ctypes.WinError()
else:
    import resource


def faults():
    return 0 if os.name == "nt" else resource.getrusage(resource.RUSAGE_SELF).ru_minflt


def vector(n, seed):
    i = np.arange(65536, dtype=np.int64)
    period = (((i * seed + 333) & 65535) - 32768) * 2.0**-11
    return np.tile(period, (n + 65535) // 65536)[:n]


def run(n, op):
    a, b = vector(n, 15401), vector(n, 8927)
    if op == "cumprod":
        a.fill(-1.0)
    elif op == "nonzero":
        a += 2.0**-12
    elif op == "negative_offset":
        a = vector(n + 3, 15401)[3:]
    elif op == "negative_step":
        a = vector(2 * n + 2, 15401)[3::2]
    elif op == "negative_reverse":
        a = a[::-1]
    elif op == "negative_flags":
        a.setflags(write=False, align=False)
    elif op == "negative_broadcast":
        a = np.broadcast_to(a[:1], (n,))
    elif op == "negative_F":
        a = a.reshape(1000, -1).T
    elif op in ("arcsin", "arccos"):
        a *= 0.0625

    dst = np.empty_like(a)
    funcs = {
        "copy": lambda: np.copy(a),
        "flatten": lambda: a.flatten(),
        "clip": lambda: np.clip(a, -10.0, 10.0),
        "r_": lambda: np.r_[a, b],
        "concatenate": lambda: np.concatenate((a, b)),
        "nonzero": lambda: np.nonzero(a)[0],
        "negative_out": lambda: np.negative(a, out=dst),
        "copy_out": lambda: np.copyto(dst, a) or dst,
        "cumsum": lambda: np.cumsum(a),
        "positive_nohuge": lambda: np.positive(a),
    }
    if op.startswith("negative_") and op not in funcs:
        funcs[op] = lambda: np.negative(a)
    for name in ("negative rint trunc floor ceil positive conjugate absolute sign round "
                 "deg2rad rad2deg square expm1 sin arctan tan arcsin arccos cumprod").split():
        funcs[name] = lambda k=name: getattr(np, k)(a)
    for name in "maximum minimum fmax fmin add multiply arctan2".split():
        funcs[name] = lambda k=name: getattr(np, k)(a, b)
    call = funcs[op]

    # A process-local attribution experiment. Normal timings always use the default.
    disabled = op.endswith("_nohuge")
    if disabled:
        previous = np._core.multiarray._set_madvise_hugepage(False)
    try:
        test = call()
        assert test.dtype == (np.int64 if op == "nonzero" else np.float64)
        assert test.shape == ((2 * n,) if op in ("r_", "concatenate") else a.shape)
        if op == "nonzero":
            assert np.array_equal(test, np.arange(n))
        if op == "negative_F":
            assert test.flags.f_contiguous
        if op in ("copy", "flatten", "copy_out", "positive", "conjugate"):
            assert np.array_equal(test, a)
        if op.startswith("negative"):
            assert np.array_equal(test, -a)
        if op in ("r_", "concatenate"):
            assert np.array_equal(test[:n], a) and np.array_equal(test[n:], b)
        if not disabled:
            test.ravel(order="K")[:65536].tofile(Path("expected") / f"{op}-{n}.bin")
        del test
        for _ in range(3):
            call()
        samples, counts = [], []
        batch = max(1, 1000000 // n)
        for _ in range(7):
            f0 = faults()
            start = time.perf_counter_ns()
            for _ in range(batch):
                call()
            samples.append((time.perf_counter_ns() - start) * 1e-6 / batch)
            counts.append((faults() - f0) / batch)
    finally:
        if disabled:
            np._core.multiarray._set_madvise_hugepage(previous)
    print(op, n, min(samples), statistics.median(samples), statistics.median(counts), sep=",", flush=True)


if __name__ == "__main__":
    if np.__version__ != "2.5.4":
        raise RuntimeError("This comparison targets NumPy 2.5.4")
    Path("expected").mkdir(exist_ok=True)
    print("op,n,best,median,minflt", flush=True)
    for spec in sys.argv[1:]:
        sizes, ops = spec.split(":")
        for size in map(int, sizes.split(",")):
            for operation in ops.split(","):
                run(size, operation)
