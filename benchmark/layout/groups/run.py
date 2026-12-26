"""Run after dotnet build -c Release. The Python controller is also the NumPy timing worker."""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "DOTNET_PROCESSOR_COUNT"):
    os.environ[key] = "1"
os.environ.update(DOTNET_TieredCompilation="0", DOTNET_ReadyToRun="0")

from cases import CODES, FFT, PRODUCTS, cases, np, prepare, state


def pin(cpus):
    if os.name == "nt":
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        if not api.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(sum(1 << c for c in cpus))):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, cpus)


def compare(op, a, expect, actual, k):
    if expect.tobytes() == actual.tobytes():
        return "exact"
    if op == "unique_values":
        return "order" if np.array_equal(np.sort(expect), np.sort(actual)) else "value"
    if op in ("partition", "argpartition", "argsort"):
        # Multiple valid orders and equal keys. Check permutations and the selected boundaries.
        indices = op != "partition"
        if indices:
            if not np.all(np.sort(actual) == np.arange(a.shape[-1])):
                return "indices"
            actual = np.take_along_axis(a, actual, axis=-1)
        ordered = np.sort(a)
        if op == "argsort":
            return "order" if np.array_equal(actual, ordered) else "indices"
        if actual.size == 0:
            return "order"
        pivot = ordered[..., k:k+1]
        if (np.array_equal(np.sort(actual), ordered) and np.all(actual[..., k:k+1] == pivot)
                and np.all(actual[..., :k] <= pivot) and np.all(actual[..., k+1:] >= pivot)):
            return "order"
        return "partition"
    if expect.dtype.kind not in "fc":
        return "value"
    x = expect.ravel().view(expect.real.dtype)
    y = actual.ravel().view(actual.real.dtype)
    if not all(np.array_equal(f(x), f(y)) for f in (np.isnan, np.isposinf, np.isneginf)):
        return "nonfinite"
    finite = np.isfinite(x)
    x, y = x[finite], y[finite]
    if op in FFT + PRODUCTS + ["linalg.matmul", "linalg.matrix_power", "linalg.multi_dot",
                               "linalg.tensordot", "einsum-vector", "tensordot-vector"] + ["sum", "prod", "einsum", "vecmat", "vecdot", "vdot", "mean", "var", "std", "nanmean"]:
        # Allow accumulated rounding and cancellation only for the multi-term operations.
        eps = np.finfo(x.dtype).eps
        tol = (4 if x.itemsize == 2 else 128) * eps * max(1., float(np.max(abs(x), initial=0)))
        return "tolerance" if np.all(abs(x-y) <= tol) else "value"
    if not np.array_equal(np.signbit(x[x == 0]), np.signbit(y[x == 0])) or np.any((x == 0) != (y == 0)):
        return "zero"
    # Require at most four ulps for finite, same-sign real components.
    bits = np.dtype(f"u{x.itemsize}")
    if not np.array_equal(np.signbit(x), np.signbit(y)):
        return "sign"
    u, v = x.view(bits), y.view(bits)
    return "ulp" if np.all(np.maximum(u, v) - np.minimum(u, v) <= 4) else "value"


def validate(case, path, send, result, prepare_case=prepare, audit_output=False, compare_result=None):
    _, op, dtype, layout, shape, k = case
    request, a, b, call = prepare_case(case, path)
    before = state(a, dtype)
    result.update(before)
    result["dtype"] = dtype
    right = None if b is None else state(b, dtype)
    if right:
        result["right"] = right["hash"]
    try:
        answer = call()
        expected = np.asarray(answer)
    except (ValueError, IndexError, TypeError, ZeroDivisionError) as exc:
        reply = send(request)
        result.update(numpy_error=type(exc).__name__, managed_error=reply.get("error", "none"))
        return "both-raise" if "error" in reply else "error-mismatch", None
    reply = send(request)
    if "error" in reply:
        result["error"] = reply["error"] + " " + reply["message"][:120]
        return "managed-error", None
    for name in ("hash", "shape", "strides", "flags", "dtype"):
        if reply["input"][name] != before[name]:
            if name == "strides" and (a.size == 0 or all(
                    s == t or n == 1 for s, t, n in zip(reply["input"][name], before[name], a.shape))):
                continue
            result["observed"] = reply["input"][name]
            return "input-" + name, None
    if reply["right"] != right:
        return "right", None
    ret = next(key for key, value in CODES.items() if value == reply["dtype"])
    result.update(expected=str(expected.dtype), actual=ret, output=reply["shape"])
    result["digest"] = reply.get("decimalDigest") or hashlib.sha256((path / "out.bin").read_bytes()).hexdigest()
    if "outputFlags" in reply:
        result.update(output_flags=reply["outputFlags"], output_strides=reply["outputStrides"],
                      validation_ns=reply["firstNs"])
    if list(expected.shape) != reply["shape"]:
        return "output-shape", None
    if audit_output:
        # np.asarray wraps a scalar in a writable 0-D array. Check the
        # ufunc's actual result for flags, before that conversion.
        f = getattr(answer, "flags", expected.flags)
        result["numpy_flags"] = [f.c_contiguous, f.f_contiguous, f.owndata, f.writeable, f.aligned]
        scale = 2 if ret == "decimal" else 1
        result["numpy_strides"] = [s * scale for s in expected.strides]
    if np.dtype(dict(char="uint16", decimal="float64").get(ret, ret)) != expected.dtype:
        if audit_output and op in FFT and (expected.dtype.name, ret) in (
                ("complex64", "complex128"), ("float32", "float64"), ("float16", "float64")):
            # Report precision separately. An exact upcast still fails the dtype gate.
            actual = np.fromfile(path / "out.bin", dtype=ret).reshape(expected.shape)
            result["widened"] = compare(op, a, expected.astype(ret), actual, k)
        return "output-dtype", None
    actual = np.fromfile(path / "out.bin", dtype=expected.dtype).reshape(expected.shape)
    if compare_result is not None:
        return compare_result(request, a, expected, actual), call
    return compare(op, a, expected, actual, k), call


def measure(fn, send, reverse, target, rounds):
    def batch(side, n):
        start = time.time()
        if side == "cs":
            result = send(n)
            return dict(start=start, end=time.time(), ns=result["ns"], calls=n,
                        managed_bytes=result["managedBytes"])
        else:
            tic = time.perf_counter_ns()
            for _ in range(n):
                fn()
            ns = time.perf_counter_ns() - tic
        return dict(start=start, end=time.time(), ns=ns, calls=n)

    counts = dict(np=1, cs=1)
    for limit in (0.5, target, target):
        for side, n in counts.items():
            sample = batch(side, n)
            counts[side] = min(1_000_000, max(1, round(limit * 1e6 * n / max(sample["ns"], 1))))
    return [{s: batch(s, counts[s]) for s in (("cs", "np") if (i + reverse) % 2 else ("np", "cs"))}
            for i in range(rounds)]


@contextmanager
def worker(dll, path):
    with subprocess.Popen(["dotnet", str(dll)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          cwd=path, text=True, encoding="utf-8") as proc:
        def send(msg):
            proc.stdin.write(json.dumps(msg) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        try:
            yield send
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("managed worker failed")


def run(args, path, dll, output):
    np.seterr(all="ignore")
    rows = list(enumerate(cases(expanded=args.expanded, survey=args.survey)))
    if args.reverse:
        rows.reverse()
    selected = set(args.ids.read_text().split()) if args.ids else None
    pending = [(i, c) for i, c in rows if i % args.parts == args.part
               and (selected is None or str(i) in selected)]
    if not pending:
        return
    batches = ([row] for row in pending) if args.fresh else [pending]
    for batch in batches:
        with worker(dll, path) as send:
            for i, case in batch:
                profile, op, dtype, layout, shape, k = case
                record = dict(id=i, profile=profile, op=op, layout=layout, k=k, cpus=args.cpus)
                check, call = validate(case, path, send, record)
                record["check"] = check
                if check in ("exact", "ulp", "tolerance", "order") and not args.check_only:
                    record["rounds"] = measure(call, send, i + int(args.reverse), args.ms, args.rounds)
                print(json.dumps(record, separators=(",", ":")), file=output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--ms", type=float, default=5)
    parser.add_argument("--ids", type=Path, help="Optional whitespace-separated case numbers")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="start a fresh managed process for every selected case")
    parser.add_argument("--expanded", action="store_true", help="include dtype, boundary and large tier cases")
    parser.add_argument("--survey", action="store_true", help="expanded matrix and cross-host group survey")
    parser.add_argument("--dll", type=Path, help="Release probe assembly from a fixed build")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if np.__version__ != "2.5.4":
        parser.error("Use NumPy 2.5.4 for these measurements")
    pin(args.cpus)
    dll = args.dll.resolve() if args.dll else Path(__file__).resolve().parent / "bin/Release/net10.0/GroupProbe.dll"
    with tempfile.TemporaryDirectory() as folder, args.output.open("x") as stream:
        run(args, Path(folder), dll, stream)
