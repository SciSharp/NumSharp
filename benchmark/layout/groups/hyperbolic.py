"""Hyperbolic group replays. Preserve the original 594 case IDs."""
from cases import CODES, LAYOUTS, np, prepare


def campaign():
    for op in ("sinh", "cosh"):
        for n in (1_000, 100_000, 10_000_000):
            yield "official", op, "float64", "C", (n,), 0
        for dtype in CODES:
            for layout in LAYOUTS:
                if layout == "unaligned" and dtype == "decimal":
                    continue
                yield "views", op, dtype, layout, (33, 317), 0
        for n in (0, 1, 3, 4, 5, 511, 512, 513, 4095, 4096, 4097, 4100, 100003):
            for layout in ("C", "offset", "unaligned", "reverse"):
                yield "edge", op, "float64", layout, (n,), 0
        for mode in ("tiny", "upper", "lower", "split", "wide", "first", "middle", "last", "constant",
                     "special", "subnormal", "threshold"):
            for layout in ("C", "offset", "readonly", "step"):
                yield mode, op, "float64", layout, (65537,), 0

    for op in ("sinh", "cosh", "tanh"):
        for dtype in ("int32", "float16", "float32", "float64"):
            if op != "tanh" and dtype == "float64":
                continue
            for n in (1_000, 100_000, 10_000_000):
                yield "official", op, dtype, "C", (n,), 0
        for dtype in CODES:
            if op == "tanh":
                for layout in LAYOUTS:
                    if layout != "unaligned" or dtype != "decimal":
                        yield "views", op, dtype, layout, (33, 317), 0
            for shape in ((), (0,), (1,), (0, 33), (3, 1, 257), (3, 2, 1, 1237)):
                yield "shape", op, dtype, "C", shape, 0
            if dtype not in ("bool", "decimal", "float16", "float32", "float64", "complex128"):
                for layout in ("C", "step", "reverse"):
                    yield "full-width", op, dtype, layout, (257, 257), 0
            if dtype in ("int32", "uint32", "int64", "uint64"):
                for mode in ("constant", "almost", "extremes"):
                    yield mode, op, dtype, "C", (65537,), 0
        for dtype in ("float32", "float64"):
            if op == "tanh" or dtype == "float32":
                for n in (15, 16, 17, 511, 512, 513, 4095, 4096, 4097, 100003):
                    for layout in ("C", "offset", "unaligned", "reverse"):
                        yield "edge", op, dtype, layout, (n,), 0
                for mode in ("tiny", "upper", "lower", "split", "wide", "first", "middle", "last",
                             "constant", "special", "subnormal", "threshold"):
                    for layout in ("C", "offset", "readonly", "step"):
                        yield mode, op, dtype, layout, (65537,), 0
            for mode in ("nan-payloads", "sparse", "intervals", "outside", "negative", "bits", "midpoint"):
                for layout in ("C", "step", "unaligned"):
                    yield mode, op, dtype, layout, (65537,), 0
            for layout in LAYOUTS:
                yield "large", op, dtype, layout, (389, 257), 0
        for dtype in ("float16", "complex128"):
            for layout in ("C", "reverse", "row"):
                yield "special", op, dtype, layout, (33, 257), 0


def fixture(case, path):
    mode, op, dtype, _, shape, _ = case
    if mode == "official":
        rng = np.random.RandomState(42)
        for _ in range(3 if op == "tanh" else 4):
            rng.random_sample(shape)
        scale = 4 if op == "tanh" else 1
        a = (rng.random_sample(shape) * (2 * scale) - scale).astype(dtype)
        return prepare(case, path, lambda *args: a)
    if mode in ("shape", "full-width", "special") or (mode == "views" and dtype != "float64"):
        return prepare(case, path)
    if dtype in ("int32", "uint32", "int64", "uint64"):
        info = np.iinfo(dtype)
        a = np.full(shape, info.max, dtype=dtype)
        if mode == "almost":
            a[-1] = info.min
        if mode == "extremes":
            a = np.resize(np.array([info.min, info.max, 0, 1, 127, 128, 709, 710, 711, 1023, 1024],
                                   dtype=dtype), shape)
        return prepare(case, path, lambda *args: a)
    if dtype not in ("float32", "float64"):
        return prepare(case, path)
    rng = np.random.RandomState(42)
    a = rng.random_sample(shape) * 2 - 1
    if mode == "tiny":
        a *= 2. ** -30
    elif mode == "lower":
        a *= 0.33
    elif mode == "upper":
        a = np.copysign(0.35 + np.abs(a) * 0.64, a)
    elif mode == "split":
        a[::2] *= 0.125
        a[1::2] = 0.5 + 0.4 * a[1::2]
    elif mode == "wide":
        a *= 750.
    elif mode == "subnormal":
        a *= np.finfo(dtype).tiny
    elif mode == "constant":
        a.fill(-0.125)
    elif mode in ("first", "middle", "last"):
        a[{"first": 0, "middle": 32771, "last": -1}[mode]] = np.nan
    elif mode == "threshold":
        points = np.array([2. ** -28, float.fromhex("0x1.62e4300000000p-2"),
                           np.log(2.) - 0.25, np.nextafter(1., 0.)])
        edge = np.resize(points, shape)
        a = np.copysign(np.nextafter(edge, a), a)
    elif mode == "nan-payloads":
        a = np.resize(np.array([0, 0x80000000, 0x7fc01234, 0xff801234, 0x7f800000,
                                0xff800000], dtype=np.uint32).view(np.float32), shape)
    elif mode == "sparse":
        a[29::319] = np.nan
        a[61::223] = 1.001
    elif mode == "intervals":
        a = np.copysign(np.exp2(np.rint(a * 56) / 4), a)
    elif mode == "outside":
        a *= 4
    elif mode == "negative":
        a = -np.abs(a)
    elif mode == "bits":
        a = np.frombuffer(rng.bytes(int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype=dtype)
    elif mode == "midpoint":
        x = np.array([0.76807785, 0.27304873, 0.48698664, 0.21690823,
                      0.9442396, 0.5408122, 0.23191488, 1], dtype=dtype)
        a = np.copysign(np.resize(x, shape), a)
    return prepare(case, path, lambda *args: a.astype(dtype, copy=False))
