"""NumPy-first profiles for log10, expm1 and cbrt, including view and promotion checks."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import warnings

import audit
from matrix import Case, CODES, LAYOUTS, TYPES, np, prepare, values

OPS = ("log10", "expm1", "cbrt")


def cases(suite, ops=OPS):
    for op in ops:
        for dt in CODES:
            if suite == "dense":
                for n in (1000, 100_000):
                    yield Case("random", op, dt, "C", (n,))
            elif suite == "broad":
                # Full-width integers also exercise the miss path. Keep the
                # mixed-domain control separate from the dashboard profiles.
                for layout, shape in (("C", (100_000,)), ("step-reverse", (33, 257)),
                                      ("permuted", (5, 33, 65)), ("F", (3, 7, 9, 65))):
                    yield Case("broad", op, dt, layout, shape)
            elif suite == "large":
                if dt in ("float16", "float32", "float64", "int32"):
                    yield Case("random", op, dt, "C", (10_000_000,))
            elif suite in ("grid", "repeat"):
                for layout in LAYOUTS:
                    yield Case("random" if suite == "grid" else "repeat", op, dt, layout, (33, 257))
            elif suite == "edges":
                for layout in ("step3", "back-step", "back-step3", "both-reverse", "outer-step",
                               "transpose-inner", "transpose-back", "transpose-both", "padded", "step-align-off",
                               "step-unaligned", "unaligned-readonly", "step-readonly"):
                    yield Case("random", op, dt, layout, (17, 257))
                for shape in ((), (1,), (1, 1), (0,), (0, 7), (2, 0, 3), (1, 3, 1, 7)):
                    yield Case("random", op, dt, "C", shape)
                for layout, shape in (("::7", (1025,)), ("::-7", (1025,)), ("permuted", (5, 33, 65)),
                                      ("step-reverse", (17, 511)), ("F", (2, 1, 65))):
                    yield Case("random", op, dt, layout, shape)
                for n in (2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                          127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097):
                    yield Case("random", op, dt, "C", (n,))
                if dt not in ("char", "decimal") and np.dtype(dt).itemsize > 1:
                    for layout in ("swapped", "decoded"):
                        yield Case("random", op, dt, layout, (7, 65))
                for mode in ("out", "masked", "out-step", "out-readonly", "alias", "overlap"):
                    for layout in ("C", "F", "step", "row"):
                        yield Case("destination", op, dt, layout, (9, 65), mode=mode)
                for dtype in ("bool", "int32", "float16", "float32", "float64", "complex128"):
                    yield Case("explicit", op, dt, "step", (7, 129), mode="dtype-" + dtype)
                if dt in ("float16", "float32", "float64", "complex128"):
                    for layout in ("C", "F", "step", "reverse", "row"):
                        for profile in ("special", "sparse", "tiny"):
                            yield Case(profile, op, dt, layout, (9, 519))
                if dt in ("int16", "uint16", "int32", "uint32", "int64", "uint64", "char"):
                    for layout in ("C", "step", "reverse"):
                        yield Case("limits", op, dt, layout, (17, 257))
                if dt == "float16":
                    yield Case("all-half", op, dt, "C", (65536,))
                if dt == "complex128":
                    yield Case("cancel", op, dt, "C", (257,))
            elif suite == "stress" and dt in ("float32", "float64"):
                for profile in ("random", "tiny", "sparse", "bits", "near", "mixed"):
                    yield Case(profile, op, dt, "C", (262147,))


def generate(c, shape, dt, op, special):
    t = np.dtype(TYPES.get(dt, dt))
    if c.profile in ("special", "repeat", "destination", "explicit"):
        return values(shape, dt, op, special)
    rng = np.random.RandomState(42)
    if c.profile == "broad":
        if dt == "bool":
            return rng.randint(0, 2, size=shape).astype(t)
        if t.kind in "iu":
            return np.frombuffer(rng.bytes(int(np.prod(shape)) * t.itemsize), t).reshape(shape).copy()
        if dt == "complex128":
            return (rng.uniform(-9, 9, shape) + 1j * rng.uniform(-4, 4, shape)).astype(t)
        if dt == "decimal":
            return rng.randint(1 if op == "log10" else -16384, 16384, size=shape) / 2048
        return rng.uniform(-8, 8, shape).astype(t)
    if c.profile == "all-half":
        return np.arange(65536, dtype=np.uint16).view(np.float16)
    if c.profile == "bits":
        return np.frombuffer(rng.bytes(int(np.prod(shape)) * t.itemsize), t).reshape(shape).copy()
    if c.profile == "cancel":
        return np.resize(np.array([.03125-.25j, .03125+.25j, -.025+.125j, .125+.5j, .001+.04j]), shape)
    if c.profile == "mixed":
        return (rng.random_sample(shape) * 2 - 1).astype(t)
    if c.profile == "near":
        x = np.resize(np.array([1., 10., 100., .5, .25, 2., 8., 27., .4054651081081644, -.6931471805599453], t), shape)
        return np.nextafter(x, np.where(rng.randint(2, size=shape), np.inf, -np.inf).astype(t))
    if c.profile == "tiny":
        return np.ldexp((rng.random_sample(shape) - .5), rng.randint(-70, -2, size=shape)).astype(t)
    if dt == "decimal":
        return (rng.randint(1, 300, size=shape) if op == "log10" else rng.randint(-150, 150, size=shape)) / 32
    if op == "expm1":
        x = (rng.random_sample(shape) * 10).astype(t)
    elif t.kind in "biu":
        if op == "log10":
            high = dict(bool=2, int8=100, uint8=256, char=127).get(dt, 1000 if t.kind == "i" else 2000)
            low = 1
        else:
            low, high = {"bool": (0, 2), "int8": (-100, 100), "uint8": (0, 256),
                         "char": (32, 127)}.get(dt, (-1000, 1000) if t.kind == "i" else (0, 2000))
        x = rng.randint(low, high, size=shape).astype(t)
    else:
        x = (rng.random_sample(shape) * 100 + (1 if op == "log10" else -50)).astype(t)
    if c.profile == "sparse":
        x.flat[::31] = np.resize(np.array([-0., np.inf, -np.inf, np.nan, np.finfo(t).smallest_subnormal], t),
                                 x.flat[::31].shape)
    if c.profile == "limits":
        info = np.iinfo(t)
        x.flat[[0, 2, 16, x.size // 2, -1]] = (info.max, info.min, 2048, 4096, info.min)
    return np.asarray(x)


def compare(c, i, path, workers, args, generate=generate):
    request, before, right, a, call = prepare(c, path, lambda *args: generate(c, *args))
    if c.mode.startswith("dtype-"):
        call = lambda: getattr(np, c.op)(a, dtype=c.mode[6:])
    err = expected = None
    try:
        expected = np.asarray(call())
    except (ValueError, TypeError, OverflowError) as ex:
        err = ex
    row = dict(id=i, **c._asdict(), **{k: before[k] for k in ("hash", "flags", "strides")})
    if err is not None:
        row["numpy_error"] = [type(err).__name__.lstrip("_"), str(err)]
    for label, fn in workers.items():
        got = fn(request)
        sig = audit.signature(got)
        if label == "stock":
            row["result"] = sig
        elif sig != row["result"]:
            row[label + "-change"] = sig
        if label == "trace":
            row["mask"] = got.get("seen", 0)
            continue
        v = audit.verify(c, path, before, right, a, expected, err, got)
        if v == "both-raise" and got["message"].replace("\r\n", "\n") != str(err):
            v = "error-detail"
        if v in ("exact", "ulp", "value", "tolerance", "zero", "nonfinite", "sign"):
            flags = "".join(ch if expected.flags[k] else "-" for ch, k in zip("CFOWA",
                ("C_CONTIGUOUS", "F_CONTIGUOUS", "OWNDATA", "WRITEABLE", "ALIGNED")))
            if expected.ndim and (got["flags"] != flags or got["strides"] != [
                    s * (2 if got["dtype"] == "Decimal" else 1) for s in expected.strides]):
                row["numpy_layout"] = [flags, list(expected.strides)]
                v = "layout"
            if v != "exact" and expected.dtype.kind in "fc":
                data = np.fromfile(path / "out.bin", dtype=expected.dtype)
                x = expected.ravel().view(expected.real.dtype)
                y = data.view(expected.real.dtype)
                bits = "u" + str(x.itemsize)
                ok = np.isfinite(x) & np.isfinite(y)
                u, w = x[ok].view(bits), y[ok].view(bits)
                row[label + "_ulp"] = int((np.maximum(u, w) - np.minimum(u, w)).max(initial=0))
                row[label + "_max_abs"] = float(np.max(abs(x[ok] - y[ok]), initial=0))
        row[label] = v
    if args.rounds and all(row[k] in ("exact", "ulp") or (c.dtype == "decimal" and row[k] == "value")
                           for k in workers) and not c.mode:
        row["rounds"] = audit.measure({"np": call, **workers}, args, i)
    return row


def main(cases=cases, generate=generate, description=__doc__):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("output", type=Path)
    cli.add_argument("--suite", choices=["dense", "grid", "edges", "repeat", "large", "stress", "broad"], required=True)
    cli.add_argument("--dll", type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--trace", type=Path, help="Instrumented build, never timed")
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
        if args.trace:
            if args.rounds:
                cli.error("Do not time a trace binary")
            builds.append(("trace", args.trace, "stock"))
        for label, dll, mode in builds:
            fn, info = stack.enter_context(audit.worker(dll, mode, Path(temp)))
            workers[label] = fn
            print(label, info, flush=True)
        for index, c in tasks:
            row = compare(c, index, Path(temp), workers, args, generate)
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
    print(len(tasks), "cases", flush=True)


if __name__ == "__main__":
    main()
