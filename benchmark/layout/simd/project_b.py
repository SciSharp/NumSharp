"""NumPy-first value-sort comparisons on frozen SimdAudit binaries."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import audit
from matrix import Case, CODES, LAYOUTS, TYPES, np, prepare, values


def inputs(shape, dtype, op, profile, seed=None):
    if profile == "special":
        return values(shape, dtype, op, True)
    # TypedBenchmarkBase.CreateRandomArray. Decimal uses exact dyadic values
    # here so the exported double can be compared bit for bit.
    gen = np.random.RandomState(42 if seed is None else seed)
    t = np.dtype(TYPES.get(dtype, dtype))
    if profile in ("constant-low", "constant-high", "constant-interior"):
        info = np.iinfo(t)
        value = {"constant-low": info.min, "constant-high": info.max,
                 "constant-interior": -17 if t.kind == "i" else 1 << 63}[profile]
        return np.full(shape, value, dtype=t)
    if profile == "constant-miss":
        info = np.iinfo(t)
        x = np.full(shape, info.max, dtype=t)
        x[..., -2] = info.min
        return x
    if profile == "prefix-ties":
        i = np.arange(shape[-1], dtype=np.uint64)
        x = ((i % 16) << 60) + (shape[-1] - i)
        return np.broadcast_to(x.view(t), shape).copy()
    if profile.startswith("run-"):
        # Physical F order. The exponent sample starts near -64. A step of
        # 1/1024 advances the 17-bit prefix by one, with jitter below half a step.
        n = int(np.prod(shape))
        i = np.arange(n, dtype=np.int64)
        mean = n >> 8
        capacity = (mean + 5 * int(mean**.5) + 3) | 1
        digits = 1 + i * 83 % 255
        high = 1 + i * 37 % 510
        mode = profile[4:]
        if mode == "same":
            digits[:] = 0
        elif mode == "cluster":
            high[:] = 1
        elif mode == "full":
            digits[-capacity:] = 0
        elif mode.startswith("last"):
            start = n - capacity - 1 - int(mode[4:])
            digits[start:start + capacity + 1] = 0
        elif mode == "first":
            digits[:capacity + 1] = 0
        elif mode == "pairs":
            digits = 1 + (i // 2) * 83 % 255
        else:
            digits[:capacity + 1] = 0
        x = (high * 256 + digits - 65536).astype("<f8") / 1024 + (n - i) * 2.**-42
        if mode == "zero":
            x[-2:] = (-0., 0.)
        elif mode == "nan":
            x.view("<u8")[-2:] = (0xfff8000000000042, 0x7ff8000000000073)
        elif mode == "range":
            x[-1] = 128.
        elif mode == "inf":
            x[-1] = np.inf
        return x.reshape(shape[::-1]).T
    if profile.startswith("miss-"):
        lane = int(profile.split("-")[1])
        x = gen.randint(0, 65536, size=shape).astype(t)
        if t.kind == "i":
            x -= 32768
        x[:, lane] = (np.iinfo(t).max, np.iinfo(t).min)
        return x
    if profile in ("grid-range", "grid-miss"):
        x = ((np.arange(shape[0]) * 83 % 256 - 128) / 32).astype(t)
        if profile == "grid-miss":
            x[-2] = 1.5 / 32
        return x
    if profile == "collisions" and len(shape) > 1:
        i = np.arange(np.prod(shape))
        x = 1.0 + ((i * 37) % 64) / 64 + (len(i) - i) * 2.**-49
        x[::2] *= -1
        return x.reshape(shape).astype(t)
    if profile.startswith("bucket-"):
        n, count = shape[0], int(profile.split("-")[1])
        blocks = max(2, (n + 103) // 104)
        i = np.arange(n, dtype=np.uint64)
        # All but the first interval receive roughly the same number of
        # values. Fill the first one at the end to exercise a late overflow.
        x = np.where(i >= n - count, n - i, (((i % (blocks - 1) + 1) << 32) // blocks) + i + 1)
        x = x.astype("u4")
        x[[1, 7]] = x[[7, 1]]
        if t.kind == "i":
            x ^= np.uint32(0x80000000)
        return x.view(t)
    if profile == "collisions":
        i = np.arange(shape[0])
        x = 1 + ((i * 37) % 64) / 64 + (shape[0] - i) * 2.**-49
        x[::2] *= -1
        return x.astype(t)
    if profile in ("interval", "late-miss"):
        # Three compact windows, including the two ends of the type. Each
        # starts at its midpoint, uses both endpoints and has many ties.
        info = np.iinfo(t)
        x = np.empty(shape, t)
        keys = np.arange(shape[1], dtype=np.int64) * 1771 % 4096
        keys[::11] = 2048
        keys[1:3] = (4095, 0)
        for row, origin in enumerate((int(info.min), int(info.max) - 4095, -2048 if t.kind == "i" else 8192)):
            x[row] = keys.astype(t) + t.type(origin)
        if profile == "late-miss":
            x[:, -1] = (info.max, info.min, info.max)
        return x
    if profile in ("eight-bins", "bin-miss"):
        # Both extrema of an eight-key block occur in each row. The late
        # outlier sits after the initial, middle and last-element probes.
        x = gen.randint(0, 8, size=shape).astype(t)
        x += t.type(int(np.iinfo(t).max) - 7)
        if profile == "bin-miss":
            x[..., -2] = np.iinfo(t).min
        return x
    if profile == "late-special":
        x = (gen.random_sample(shape) * 100 - 50).astype(t)
        x[..., -2] = -0.0
        x[..., -1] = np.nan
        return x
    if profile == "wide" and t.kind in "iu":
        x = np.frombuffer(gen.bytes(int(np.prod(shape)) * t.itemsize), t).reshape(shape).copy()
    elif t.kind in "biu":
        lo, hi = {"bool": (0, 2), "int8": (-100, 100), "uint8": (0, 256),
                  "char": (32, 127)}.get(dtype, (-1000, 1000) if t.kind == "i" else (0, 2000))
        x = gen.randint(lo, hi, size=shape).astype(t)
    elif dtype == "decimal":
        x = gen.randint(-1500, 1500, size=shape) / 32
    else:
        x = (gen.random_sample(shape) * 100 - 50).astype(t)
        if profile == "wide":
            if t.kind == "c":
                # The normal transform uses host libm and can change the low
                # bits across OSes. Keep identical complex bytes on both hosts.
                x.imag = 2 * gen.random_sample(shape) - 1
            else:
                k = np.finfo(t).maxexp - 7
                x = np.ldexp(x, gen.randint(-k, k, size=shape))
    if profile in ("sorted", "reversed"):
        x.sort()
        if profile == "reversed":
            x = x[..., ::-1].copy()
    if profile == "constant":
        x.fill(1)
    if profile == "few":
        x = values(shape, dtype, "sort", seed=123 if seed is None else seed)
    return x


def cases(suite):
    for t in CODES:
        def item(shape, layout="C", profile="random", axis=-1, kind="default", form="sort"):
            return Case(profile, "sort", t, layout, shape, mode=f"sort:{axis}:{kind}:{form}")
        if suite == "dense":
            for n in (1000, 100_000, 1_000_000):
                for form in ("sort", "copy", "inplace"):
                    yield item((n,), form=form)
        elif suite == "grid":
            for layout in LAYOUTS:
                yield item((33, 257), layout)
        elif suite == "rows":
            for n in (8, 16, 31, 32, 64, 128, 512):
                yield item((max(4, 8192 // n), n))
            for layout in ("F", "step", "reverse", "offset"):
                yield item((129, 32), layout, form="inplace")
            yield item((257, 33), axis=0)
            yield item((33, 257), "T", axis="flat")
            yield item((7, 11, 129), "permuted", axis=1)
        elif suite == "values":
            for mode in ("wide", "sorted", "reversed", "constant", "few"):
                yield item((16384,), profile=mode)
            for k in ("stable", "desc", "stable-desc"):
                yield item((16384,), kind=k)
        elif suite == "large":
            yield item((10_000_000,))
        elif suite == "partitions":
            if t not in ("int32", "uint32", "float32", "float64"):
                continue
            numeric = t.startswith("float")
            for n in (*range(4096, 4104), 16384, 32767, 32768, 32769):
                for layout in ("C", "offset", "readonly", "unaligned-readonly", "align-off", "reverse"):
                    yield item((n,), layout, profile="random" if numeric else "wide")
                yield item((2, n), "step-unaligned", profile="wide", form="inplace")
                yield item((2, n), "offset", "late-special" if numeric else "bin-miss",
                           kind="stable", form="inplace")
                yield item((3, n), "row", "wide" if numeric else "eight-bins", kind="desc")
            for n in (131071, 131072, 131073, 1048575, 1048576, 1048577):
                yield item((n,), "offset", "random" if numeric else "wide", kind="stable")
        elif suite in ("flatstage", "flatcheck"):
            if t == "float64":
                shapes = ((15, 273), (16, 256), (17, 241), (2, 2049), (3, 1369), (17, 271),
                          (9, 911), (32, 256), (33, 257), (64, 256), (151, 217), (128, 256), (3, 10923))
                if suite == "flatstage":
                    for shape in shapes:
                        for mode in ("full", "same", "pairs", "cluster", "first", "zero", "nan", "range", "inf",
                                     "last0", "last1", "last2", "last3", "last4", "last5"):
                            for layout in ("T", "F"):
                                yield item(shape, layout, "run-" + mode, axis="flat", kind="stable")
                        for layout in ("C", "offset", "reverse", "transpose-inner", "both-reverse",
                                       "row", "column", "scalar-broadcast", "unaligned-readonly"):
                            yield item(shape, layout, axis="flat")
                        for kind in ("default", "stable", "desc", "stable-desc"):
                            yield item(shape, "T", "run-full", axis="flat", kind=kind)
                    for shape in ((7, 13, 97), (15, 11, 49), (8, 8, 8, 64)):
                        for mode in ("full", "last0", "pairs", "nan"):
                            yield item(shape, "T", "run-" + mode, axis="flat", kind="stable")
                else:
                    for shape in ((16, 256), (33, 257), (128, 256)):
                        for profile in ("random", "run-pairs", "run-full", "run-same", "run-last0", "run-nan",
                                        "few", "wide", "sorted", "collisions"):
                            yield item(shape, "T", profile, axis="flat", kind="stable")
        elif suite == "adjacent":
            if t in ("int32", "uint32"):
                for n in (7, 8, 9, 15, 16, 17, 31, 32, 33):
                    for width in (3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 129):
                        for layout in ("F", "T", "transpose-inner", "transpose-back",
                                       "transpose-both", "transpose-padded"):
                            yield item((width, n), layout, "wide", kind="stable", form="inplace")
                        yield item((n, width), "both-reverse", "wide", axis=0, kind="desc", form="inplace")
                        yield item((n, width), "unaligned", axis=0, form="inplace")
                        yield item((n, width), "padded", "wide", axis=0, kind="stable-desc", form="inplace")
                    for layout in ("C", "offset", "readonly", "align-off", "row", "column", "scalar-broadcast"):
                        yield item((n, 33), layout, "wide", axis=0)
            if t == "float64":
                for shape in ((15, 273), (16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257),
                              (64, 256), (151, 217), (128, 256), (3, 10923)):
                    for profile in ("random", "collisions", "wide", "few", "late-special"):
                        for layout in ("T", "F"):
                            yield item(shape, layout, profile, axis="flat", kind="stable")
                    for layout in ("both-reverse", "unaligned-readonly", "offset", "column", "row"):
                        yield item(shape, layout, axis="flat")
        elif suite == "nearby":
            if t in ("int32", "uint32"):
                for n in (8, 16, 32):
                    for width in (17, 129):
                        for layout in ("F", "transpose-padded", "transpose-both"):
                            yield item((width, n), layout, "wide", form="inplace")
                        yield item((n, width), "C", axis=0, kind="stable", form="inplace")
                        yield item((n, width), "padded", "wide", axis=0, kind="desc", form="inplace")
                        yield item((width, n), "T", "wide", kind="stable")
            if t == "float64":
                for shape in ((16, 256), (17, 241), (2, 2049), (3, 1369), (33, 257), (64, 256),
                              (151, 217), (128, 256)):
                    for layout in ("T", "F"):
                        yield item(shape, layout, axis="flat")
                        yield item(shape, layout, axis="flat", kind="stable")
        elif suite == "short":
            if t in ("int16", "uint16", "int64", "uint64", "char"):
                for n in (7, 8, 9, 15, 16, 17, 28, 29, 30, 31, 32, 33):
                    for layout in ("C", "offset", "reverse", "step-unaligned"):
                        yield item((9, n), layout, kind="stable", form="inplace")
                    yield item((9, n), "F", "wide", kind="desc")
                    yield item((9, n), "unaligned-readonly", "wide")
                    yield item((9, n, 5), "permuted", axis=1, form="inplace")
                if t in ("int64", "uint64"):
                    for n in range(29, 33):
                        for lane in range(n):
                            yield item((2, n), "offset", f"miss-{lane}", kind="stable", form="inplace")
            if t == "float32":
                for n in (127, 128, 129, *range(252, 266), 511, 512, 513, 1023, 1024, 1025):
                    for layout in ("F", "T", "step", "back-step", "step-unaligned", "reverse"):
                        yield item((7, n), layout, form="inplace")
                    yield item((7, n), "F", "late-special", kind="stable", form="inplace")
                    yield item((7, n), "T", "wide", kind="stable")
                    yield item((7, n), "F", "collisions", kind="desc")
                for n in (4095, 4096, 4097, *range(16384, 16389)):
                    for profile in ("few", "grid-range", "grid-miss"):
                        yield item((n,), "offset", profile, kind="stable", form="inplace")
                        yield item((n,), "unaligned-readonly", profile)
            if t == "float64":
                for shape in ((15, 273), (16, 256), (17, 241), (33, 257), (151, 217), (128, 256), (3, 10923)):
                    for profile in ("random", "late-special", "collisions", "wide", "few", "sorted"):
                        yield item(shape, "T", profile, axis="flat", kind="stable")
                        yield item(shape, "F", profile, axis="flat", kind="desc")
                    yield item(shape, "F", "random", axis="flat")
                    yield item(shape, "T", "random", axis="flat")
                    yield item(shape, "step", "random", axis="flat")
        elif suite == "constants":
            if t in ("int64", "uint64"):
                for profile in ("constant-low", "constant-high", "constant-interior"):
                    yield item((16384,), profile=profile)
        elif suite == "lines":
            if t in ("float32", "float64"):
                for n in (524287, 524288, 524289, 1_000_000, 1048577):
                    yield item((n,), "offset", kind="stable", form="inplace")
                    yield item((n,), "C", form="inplace")
                for profile in ("collisions", "wide", "late-special", "sorted", "reversed", "few"):
                    yield item((524289,), "offset", profile, kind="stable", form="inplace")
                yield item((2, 524289), "C", kind="desc", form="inplace")
                yield item((2, 524289), "row", kind="stable")
                yield item((524289,), "unaligned-readonly", kind="stable")
                yield item((524289,), "reverse", form="inplace")
                yield item((524289,), "step", kind="stable", form="inplace")
            if t in ("int64", "uint64"):
                for n in (*range(511, 529), 16384, 16385):
                    for profile in ("constant", "constant-miss"):
                        yield item((n,), "offset", profile, kind="stable")
                        yield item((n,), "unaligned-readonly", profile, kind="desc")
                    yield item((n,), "step", "constant")
                for n in (4095, 4096, 4097, 16384, 32767, 32768, 32769):
                    for profile in ("wide", "prefix-ties"):
                        yield item((n,), "C", profile)
                        yield item((3, n), "reverse", profile, kind="stable", form="inplace")
                        yield item((3, n), "row", profile, kind="desc")
                        yield item((3, n), "step-unaligned", profile, form="inplace")
        elif suite == "buckets":
            if t in ("int8", "uint8", "int32", "uint32"):
                widths = range(8, 17) if t.endswith("8") else range(25, 33)
                for n in widths:
                    yield item((7, n, 13), "permuted", axis=1)
                    yield item((7, n), "step-unaligned", "wide", kind="stable", form="inplace")
                    yield item((7, n), "offset", kind="desc")
            if t in ("int32", "uint32"):
                for n in (4095, 4096, 4097, 16384, 32767, 32768, 32769):
                    for layout in ("offset", "unaligned-readonly"):
                        yield item((n,), layout, "wide", kind="stable")
                    if n <= 32768:
                        for count in (1, 7, 8, 31, 32, 33, 64, 65, 127, 128, 129, 144, 145):
                            yield item((n,), "C", f"bucket-{count}")
            if t in ("float32", "float64"):
                for n in (4194303, 4194304, 4194305):
                    yield item((n,), "offset", kind="stable")
                for profile in ("collisions", "late-special", "few", "wide"):
                    yield item((4194305,), "unaligned-readonly", profile, kind="stable")
            if t == "complex128":
                for n in (8191, 8192, 8193, 16384):
                    for layout in ("C", "F", "offset", "row", "step", "reverse", "unaligned-readonly"):
                        yield item((3, n), layout, "few", kind="stable")
                    yield item((3, n), "C", "few", kind="desc")
                    yield item((n,), "offset", "late-special", kind="stable")
        elif suite == "limits":
            # Exercise private padding, the packed merge, and both sides
            # of every crossover without changing historical suite IDs.
            for n in (9, 15, 24, 31, 35, 36, 37, 40, 63, 67, 68, 69, 72, 80, 96, 112,
                      127, 128, 129, 132, 133, 260, 261, 516, 517, 895, 896, 897,
                      999, 1000, 1001, 1023, 1024, 1025, 4095, 4096, 4097):
                yield item((2, n, 3), "permuted", axis=1, form="inplace")
                yield item((2, n), "step-unaligned", profile="wide", kind="stable", form="inplace")
            for layout in ("row", "column", "scalar-broadcast", "back-step", "unaligned-readonly"):
                yield item((3, 1024), layout, kind="stable")
            if t in ("int32", "uint32", "float32", "float64"):
                for n in (8191, 8192, 8193, 32767, 32768, 32769, 100003, 131071, 131072, 131073):
                    yield item((2, n), "offset", profile="wide", form="inplace")
                    yield item((2, n), "reverse", kind="stable", profile="wide")
            if t in ("float16", "float32", "float64", "complex128"):
                for n in (128, 1024, 4097, 16384):
                    yield item((2, n), "C", "special", kind="stable", form="inplace")
                    yield item((2, n), "step", "special", kind="stable")
        elif suite == "intervals":
            if t not in ("int16", "uint16", "int32", "uint32", "int64", "uint64", "char"):
                continue
            for n in (127, 128, 129, 257, 1000, 4095, 4096, 4097):
                for layout in ("C", "step-unaligned", "F", "reverse"):
                    yield item((3, n), layout, profile="interval", form="inplace")
                yield item((3, n), "step", profile="late-miss", kind="stable", form="inplace")
        elif suite == "edges":
            for n in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                      79, 80, 81, 119, 120, 121, 127, 128, 129, 255, 256, 257, 511, 512,
                      513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193):
                yield item((2, n), profile="wide")
                yield item((3, n), "step" if n % 2 else "reverse", kind="stable", form="inplace")
            for shape in ((), (0, 7), (1, 1), (2, 0, 3), (3, 1, 0), (2, 1, 3, 17)):
                for ax in (-1, "flat", 0):
                    yield item(shape, axis=ax)
            for layout in LAYOUTS + ("step3", "back-step", "back-step3", "both-reverse", "outer-step",
                                     "transpose-inner", "transpose-back", "transpose-both", "padded",
                                     "step-align-off", "step-unaligned", "unaligned-readonly", "step-readonly"):
                yield item((9, 33), layout, form="inplace")
                yield item((9, 33), layout, kind="stable", axis=0)
                yield item((9, 33), layout, kind="desc")
            for k in ("default", "stable", "desc", "stable-desc", "quicksort", "mergesort", "heapsort"):
                for ax in (-1, -2, 0, "flat"):
                    yield item((11, 3, 37), "permuted", axis=ax, kind=k)
                yield item((17, 1, 3, 9), "F", axis=2, kind=k, form="inplace")
            for k in ("bad", "stable", "default"):
                yield item((2, 19), axis=1 if k == "bad" else -3, kind=k)
            if t in ("float16", "float32", "float64", "complex128"):
                for layout in ("C", "F", "T", "step", "reverse", "row"):
                    for k in ("default", "stable", "desc", "stable-desc"):
                        yield item((5, 67), layout, "special", kind=k)
            if t not in ("char", "decimal") and np.dtype(t).itemsize > 1:
                for layout in ("swapped", "decoded"):
                    yield item((5, 67), layout)


def reference(c, a):
    _, ax, kind, form = c.mode.split(":")
    kw = dict(axis=None if ax == "flat" else int(ax))
    if kind in ("desc", "stable-desc"):
        kw.update(descending=True, stable=kind == "stable-desc")
    elif kind != "default":
        kw["kind"] = kind
    if form == "sort":
        return lambda: np.sort(a, **kw)
    if form == "copy":
        def copy_sort():
            x = a.copy()
            x.sort(**kw)
            return x
        return copy_sort

    original = a.copy()

    def in_place():
        a.sort(**kw)
        return a

    def batch(count):
        total = 0
        for _ in range(count):
            np.copyto(a, original)
            start = time.perf_counter_ns()
            in_place()
            total += time.perf_counter_ns() - start
        return total

    in_place.time_batch = batch
    return in_place


def compare(c, i, folder, engines, args):
    req, before, _, a, _ = prepare(c, folder, lambda shape, t, op, _: inputs(shape, t, op, c.profile, args.seed))
    call = reference(c, a)
    err = None
    try:
        expected = call()
    except (ValueError, IndexError, TypeError, RuntimeError) as ex:
        expected, err = None, ex
    result = dict(id=i, **c._asdict(), hash=before["hash"], flags=before["flags"], strides=before["strides"])
    if args.seed is not None:
        result["seed"] = args.seed
    for name, fn in engines.items():
        got = fn(req)
        sig = audit.signature(got)
        if name == "stock":
            result["result"] = sig
        elif sig != result["result"]:
            raise ValueError((i, c, name, sig, result["result"]))
        if name == "trace":
            result["mask"] = got.get("seen", 0)
            continue
        if c.layout == "swapped":
            if got.get("setup") != "NotSupportedException" or "non-native byte order" not in got["message"]:
                raise ValueError((c, got))
            result[name] = "unsupported"
            continue
        v = audit.verify(c, folder, before, None, a, expected, err, got)
        if v == "both-raise":
            if got["error"] != type(err).__name__.lstrip("_") or got["message"] != str(err):
                v = "error-detail"
                result["numpy_error"] = [type(err).__name__, str(err)]
                if isinstance(err, np.exceptions.AxisError) and got["error"] == "AxisError":
                    suffix = f" (Parameter 'axis')\nActual value was {err.axis}."
                    if got["message"].replace("\r\n", "\n") == str(err) + suffix:
                        v = "axis-suffix"
        elif v in ("exact", "ulp", "tolerance", "value", "nonfinite", "zero"):
            flags = "".join(tag if expected.flags[key] else "-" for tag, key in zip("CFOWA",
                ("C_CONTIGUOUS", "F_CONTIGUOUS", "OWNDATA", "WRITEABLE", "ALIGNED")))
            strides = [s * (2 if c.dtype == "decimal" else 1) for s in expected.strides]
            if flags != got["flags"] or strides != got["strides"]:
                v = "output-layout"
                result["numpy_layout"] = [flags, strides]
            elif v == "zero" and c.profile == "special" and c.mode == "sort:-1:default:sort":
                # A default unstable sort can permute the signs of equal zeros.
                # Require a byte match against stable NumPy, and check that the
                # only differing positions in the default reference are zeros.
                x = np.fromfile(folder / "out.bin", dtype=expected.dtype).reshape(expected.shape)
                if x.dtype.kind == "f" and np.sort(a, stable=True).tobytes() == x.tobytes():
                    same = x.view(f"u{x.itemsize}") == expected.view(f"u{x.itemsize}")
                    if np.all(same | ((x == 0) & (expected == 0))):
                        v = "stable-zero"
        result[name] = v
    if args.rounds and all(result[n] == "exact" for n in engines):
        result["rounds"] = audit.measure({"np": call, **engines}, args, i)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--dll", required=True, type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--trace", type=Path, help="Instrumented copy, diagnostics only")
    p.add_argument("--suite", choices=("dense", "grid", "rows", "values", "edges", "intervals", "large", "limits", "partitions", "buckets", "lines", "constants", "short", "adjacent", "nearby", "flatstage", "flatcheck"), required=True)
    p.add_argument("--cpus", type=int, nargs=2, required=True)
    p.add_argument("--rounds", type=int, default=0)
    p.add_argument("--ms", type=float, default=2)
    p.add_argument("--modes", nargs="+", choices=audit.OPTIONS, default=["stock"])
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--only", type=Path)
    p.add_argument("--seed", type=int, help="Override the random and few-value input seeds for sensitivity checks")
    args = p.parse_args()
    if np.__version__ != "2.5.4" or args.modes[0] != "stock":
        p.error("Use NumPy 2.5.4 and stock first")
    if args.trace and args.rounds:
        p.error("Never time a trace binary")
    args.pause_ms = 0
    audit.pin(args.cpus)
    np.seterr(all="ignore")
    ids = set(map(int, args.only.read_text().split())) if args.only else None
    tasks = [(i, c) for i, c in enumerate(cases(args.suite)) if ids is None or i in ids]
    if args.reverse:
        tasks.reverse()
    with TemporaryDirectory() as scratch, ExitStack() as stack, args.output.open("x") as out:
        folder = Path(scratch)
        engines = {}
        for name in args.modes + (["baseline"] if args.baseline else []):
            fn, info = stack.enter_context(audit.worker(args.baseline if name == "baseline" else args.dll,
                                                       "stock" if name == "baseline" else name, folder))
            engines[name] = fn
            print(name, info, flush=True)
        if args.trace:
            engines["trace"], _ = stack.enter_context(audit.worker(args.trace, "stock", folder))
        for i, c in tasks:
            row = compare(c, i, folder, engines, args)
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
    print(len(tasks), "cases")


if __name__ == "__main__":
    main()
