"""Check the five runtime configurations before comparing timings or coverage."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import warnings

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "DOTNET_PROCESSOR_COUNT"):
    os.environ[key] = "1"
os.environ.update(DOTNET_TieredCompilation="0", DOTNET_ReadyToRun="0")

from matrix import cases, CODES, TYPES, np, prepare
from run import compare, pin

OPTIONS = {
    "stock": {},
    # .NET 8 still reports AVX512F/BW when only EnableAVX512 is cleared.
    "no512": {"DOTNET_EnableAVX512": "0", "DOTNET_EnableAVX512F": "0"},
    "wide": {"DOTNET_PreferredVectorBitWidth": "512"},
    "narrow": {"DOTNET_EnableAVX": "0"},
    "scalar": {"DOTNET_EnableHWIntrinsic": "0"}
}
NAMES = {v: k for k, v in CODES.items()}
ACCEPT = {"exact", "ulp", "tolerance", "order"}


@contextmanager
def worker(dll, mode, path):
    env = {k: v for k, v in os.environ.items() if k not in {key for opt in OPTIONS.values() for key in opt}}
    env.update(OPTIONS[mode])
    with subprocess.Popen(["dotnet", str(dll.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          cwd=path, text=True, encoding="utf-8", env=env) as proc:
        def invoke(msg):
            proc.stdin.write((str(msg) if isinstance(msg, int) else json.dumps(msg)) + "\n")
            proc.stdin.flush()
            reply = proc.stdout.readline()
            if not reply:
                raise RuntimeError(f"{dll} {mode} terminated with {proc.wait()}")
            return json.loads(reply)
        try:
            yield invoke, json.loads(proc.stdout.readline())
        finally:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"Failed worker {mode}")


def verify(c, path, before, right, a, expected, numpy_error, result):
    if "setup" in result:
        return "setup"
    x = result["input"]
    if x["native"] != a.dtype.isnative:
        return "input-byteorder"
    for k in ("hash", "shape", "strides", "flags", "dtype"):
        if k == "flags":
            value = "".join(tag if bit else "-" for bit, tag in zip(before[k], "CFOWA"))
        else:
            value = before[k]
        if x["type" if k == "dtype" else k] != value:
            if k == "strides" and (a.size == 0 or all(s == t or n == 1 for s, t, n in zip(x[k], value, a.shape))):
                continue
            return "input-" + k
    if x["right"] != (right["hash"] if right else ""):
        return "input-right"
    if numpy_error or "error" in result:
        return "both-raise" if numpy_error and "error" in result else "one-raises"
    if not result["unchanged"]:
        return "mutation"
    if not result["outputIdentity"]:
        return "destination"
    if result["output"] != list(expected.shape):
        return "shape"
    t = NAMES[result["dtype"]]
    if np.dtype(TYPES.get(t, t)) != expected.dtype.newbyteorder("=") or result["native"] != expected.dtype.isnative:
        return "dtype"
    data = np.fromfile(path / "out.bin", dtype=expected.dtype).reshape(expected.shape)
    name = c.op.split(".")[0]
    if name in ("partition", "argpartition", "argsort") and a.ndim > 2:
        a = a.reshape(-1, a.shape[-1])
        expected = expected.reshape(a.shape)
        data = data.reshape(a.shape)
    if name in ("dot", "vdot", "einsum", "trace", "var", "std", "mean", "nanvar", "nanstd",
                "nanmean", "nansum", "nanprod", "cumprod", "cumsum"):
        name = "sum"
    if "fft" in name:
        name = "fft." + name
    return compare(name, a, expected, data, c_k(c))


def c_k(c):
    return c.shape[-1] // 2 if c.shape else 0


def signature(result):
    return {k: v for k, v in result.items() if k not in ("seen", "input")}


def batch(backend, count):
    start = time.time()
    if backend[0] == "np" and hasattr(backend[1], "time_batch"):
        ns = backend[1].time_batch(count)
    elif backend[0] == "np":
        fn = backend[1]
        t = time.perf_counter_ns()
        for _ in range(count):
            fn()
        ns = time.perf_counter_ns() - t
    else:
        ns = backend[1](count)["ns"]
    return (start, time.time(), ns, count)


def measure(sides, args, index):
    repeat = {k: 1 for k in sides}
    for ms in (0.1, args.ms, args.ms):
        for side in sides.items():
            _, _, ns, calls = batch(side, repeat[side[0]])
            repeat[side[0]] = min(500000, max(1, round(ms * 1e6 * calls / max(ns, 1))))
    rounds = []
    order = list(sides.items())
    for k in range(args.rounds):
        p = (index + k) % len(order)
        seq = order[p:] + order[:p]
        if (index + k + args.reverse) % 2:
            seq.reverse()
        sample = {}
        for key, fn in seq:
            if args.pause_ms:
                time.sleep(args.pause_ms / 1000)
            sample[key] = batch((key, fn), repeat[key])
        rounds.append(sample)
    return rounds


def check(i, c, args, path, workers):
    request, before, right, a, call = prepare(c, path)
    numpy_error = None
    try:
        expected = np.asarray(call())
    except (ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError) as e:
        numpy_error, expected = type(e).__name__, None
    row = {"id": i, "hash": before["hash"][:16], "flags": "".join(t if b else "-" for t, b in zip("CFOWA", before["flags"])),
           "strides": before["strides"], "reference": numpy_error or str(expected.dtype)}
    if right:
        row["right"] = right["hash"][:16]
    verdicts = {}
    for label, send in workers.items():
        result = send(request)
        if label.startswith("trace-"):
            mode = label[6:]
            row[label] = result.get("seen", 0)
            if signature(result) != verdicts[mode]:
                row[label+"-change"] = signature(result)
            continue
        sig = signature(result)
        if label == "stock":
            row["result"] = sig
        elif sig != verdicts["stock"]:
            row[label+"-change"] = sig
        verdicts[label] = sig
        row[label] = verify(c, path, before, right, a, expected, numpy_error, result)
    if args.rounds and c.mode not in ("alias", "overlap") and all(row[k] in ACCEPT for k in verdicts):
        row["rounds"] = measure({"np": call, **workers}, args, i)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Diagnostic copy, never timed")
    parser.add_argument("--baseline", type=Path, help="Stock uninstrumented pre-change binary")
    parser.add_argument("--modes", nargs="+", choices=OPTIONS, default=list(OPTIONS))
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--flat-arg", action="store_true")
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--ms", type=float, default=2)
    parser.add_argument("--pause-ms", type=float, default=0, help="Optional idle gap before each timed batch")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if np.__version__ != "2.5.4" or args.trace and args.rounds or args.modes[0] != "stock":
        parser.error("Use NumPy 2.5.4, stock first, and separate trace and timing runs")
    if args.baseline and (args.modes != ["stock"] or args.trace):
        parser.error("Compare revisions separately with --modes stock and no trace")
    pin(args.cpus)
    np.seterr(all="ignore")
    warnings.simplefilter("ignore", RuntimeWarning)
    warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
    selected = set(map(int, args.ids.read_text().split())) if args.ids else None
    done = set()
    if args.resume and args.output.exists():
        done = {json.loads(t)["id"] for t in args.output.read_text().splitlines()}
    tasks = [(i, c) for i, c in enumerate(cases(args.flat_arg)) if i % args.parts == args.part and i not in done
             and (selected is None or i in selected)]
    if args.reverse:
        tasks.reverse()
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack, args.output.open("a" if args.resume else "x") as out:
        path = Path(temp)
        workers = {}
        for mode in args.modes:
            for prefix, binary in [("", args.dll), ("trace-", args.trace)]:
                if binary is None:
                    continue
                send, info = stack.enter_context(worker(binary, mode, path))
                print(prefix+mode, info, flush=True)
                workers[prefix+mode] = send
        if args.baseline:
            send, info = stack.enter_context(worker(args.baseline, "stock", path))
            print("baseline", info, flush=True)
            workers["baseline"] = send
        for i, c in tasks:
            try:
                row = check(i, c, args, path, workers)
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            except Exception:
                print(i, c, file=sys.stderr, flush=True)
                raise


if __name__ == "__main__":
    main()
