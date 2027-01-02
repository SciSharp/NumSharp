"""Logarithm workloads. Keep the official rows first."""
from cases import CODES, LAYOUTS, np, prepare, values

OPS = ("log", "log2", "log10", "log1p")


def campaign():
    for op in OPS:
        for dtype in ("int32", "float16", "float32", "float64"):
            for n in (1_000, 100_000, 10_000_000):
                yield "official", op, dtype, "C", (n,), 0

    for op in OPS:
        for dtype in CODES:
            for layout in LAYOUTS:
                if dtype != "decimal" or layout != "unaligned":
                    yield "views", op, dtype, layout, (33, 317), 0
            for shape in ((), (0,), (1,), (0, 33), (3, 1, 257), (3, 2, 1, 1237)):
                yield "shape", op, dtype, "C", shape, 0
            if dtype not in ("bool", "decimal", "float16", "float32", "float64", "complex128"):
                for layout in ("C", "step", "reverse"):
                    yield "full-width", op, dtype, layout, (257, 257), 0
            if dtype in ("int32", "uint32", "int64", "uint64"):
                for mode in ("first-miss", "late-miss", "extremes"):
                    yield mode, op, dtype, "C", (65537,), 0
        for dtype in ("float32", "float64"):
            for n in (15, 16, 17, 511, 512, 513, 4095, 4096, 4097, 100003):
                for layout in ("C", "offset", "unaligned", "reverse"):
                    yield "edge", op, dtype, layout, (n,), 0
            for mode in ("tiny", "negative", "unit", "near-one", "near-pole", "wide",
                         "sparse", "mixed", "first", "middle", "last", "constant", "special",
                         "subnormal", "threshold", "nan-payloads", "bits", "powers"):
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
        # create_positive_array(n, dtype, seed=42) in numpy_benchmark.py
        a = (np.random.RandomState(42).random_sample(shape) * 100 + 1).astype(dtype)
        return prepare(case, path, lambda *args: a)
    if mode in ("shape", "views"):
        def samples(dims, code, name, special):
            if code == "decimal":
                return values(dims, code, "log")
            if code in ("float32", "float64", "float16"):
                return np.asarray(np.random.default_rng(123).random(dims) * 100 + 1, dtype=code)
            return values(dims, code, name, special)
        return prepare(case, path, samples)
    if mode in ("special", "full-width", "first-miss", "late-miss"):
        return prepare(case, path)
    if mode == "extremes":
        info = np.iinfo(dtype)
        x = [info.min, info.max, 0, 1, 127, 128, 1023, 1024, 1025, info.max - 1]
        if info.min < 0:
            x += [-1, -2, -1024, -1025]
        a = np.resize(np.array(x, dtype=dtype), shape)
        return prepare(case, path, lambda *args: a)
    rng = np.random.default_rng(871)
    x = rng.random(shape)
    a = 1 + 100 * x
    if mode == "tiny":
        a = (x - 0.5) * 2. ** (-40 if dtype == "float32" else -70)
    elif mode == "negative":
        a = -a
    elif mode == "unit":
        a = x
    elif mode == "near-one":
        a = 1 + (x - 0.5) / 10
    elif mode == "near-pole":
        a = np.nextafter(np.full(shape, -1, dtype=dtype), np.where(x < 0.5, -2, 0).astype(dtype))
    elif mode == "wide":
        a = np.exp2((x - 0.5) * (240 if dtype == "float32" else 2000))
    elif mode == "subnormal":
        a = x * np.finfo(dtype).tiny
    elif mode == "constant":
        a.fill(21.75)
    elif mode in ("first", "middle", "last"):
        a[{"first": 0, "middle": 32771, "last": -1}[mode]] = np.nan
    elif mode == "threshold":
        pts = np.array([0.5, 0.6875, 0.9375, 1., 1.064697265625, 2., 3., 4., 127., 128.], dtype=dtype)
        a = np.nextafter(np.resize(pts, shape), np.where(x < 0.5, 0, np.inf).astype(dtype))
    elif mode == "sparse":
        a[29::319] = np.nan
        a[61::223] = -1
        a[107::311] = 0.
    elif mode == "mixed":
        a[a.size // 2:] *= -1
    elif mode == "nan-payloads":
        kind = np.uint32 if dtype == "float32" else np.uint64
        words = ([0x7fc01234, 0xff801234, 0x7f800000, 0xff800000] if dtype == "float32" else
                 [0x7ff8000000001234, 0xfff0000000001234, 0x7ff0000000000000, 0xfff0000000000000])
        a = a.astype(dtype)
        a[31::43] = np.resize(np.array(words, dtype=kind).view(dtype), a[31::43].shape)
    elif mode == "bits":
        a = np.frombuffer(rng.bytes(int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype=dtype)
    elif mode == "powers":
        a = np.resize(np.concatenate([np.exp2(np.arange(-120, 121)), np.power(10., np.arange(-34, 35))]), shape)
    return prepare(case, path, lambda *args: a.astype(dtype, copy=False))
