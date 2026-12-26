"""Exponential workloads. Keep the official rows first."""
from cases import CODES, LAYOUTS, np, prepare, values

OPS = ("exp", "exp2", "expm1")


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
            for mode in ("tiny", "negative", "unit", "central", "band", "wide",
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
        # The unary suite constructs a_positive first, then draws a_small.
        rng = np.random.RandomState(42)
        rng.random_sample(shape)
        a = (rng.random_sample(shape) * 10).astype(dtype)
        return prepare(case, path, lambda *args: a)
    if mode in ("shape", "views"):
        def samples(dims, code, name, special):
            if code == "decimal":
                return values(dims, code, name)
            if code in ("float32", "float64", "float16"):
                return np.asarray(np.random.default_rng(123).random(dims) * 10, dtype=code)
            return values(dims, code, name, special)
        return prepare(case, path, samples)
    if mode in ("special", "full-width", "first-miss", "late-miss"):
        return prepare(case, path)
    if mode == "extremes":
        info = np.iinfo(dtype)
        x = [info.min, info.max, 0, 1, 88, 89, 127, 128, 709, 710, 1023, 1024, 1025, info.max - 1]
        if info.min < 0:
            x += [-1, -2, -128, -150, -745, -1024, -1025, -1074, -1075]
        a = np.resize(np.array(x, dtype=dtype), shape)
        return prepare(case, path, lambda *args: a)
    rng = np.random.default_rng(871)
    x = rng.random(shape)
    a = 10 * x
    if mode == "tiny":
        a = (x - 0.5) * 2. ** (-40 if dtype == "float32" else -70)
    elif mode == "negative":
        a = -a
    elif mode == "unit":
        a = x
    elif mode == "central":
        a = (x - 0.5) / 2
    elif mode == "band":
        pts = np.array([-0.6931471805599453, -0.3465735912322998, 0.3465735912322998,
                        0.4054651081081644, -0., 0.], dtype=dtype)
        a = np.nextafter(np.resize(pts, shape), np.where(x < 0.5, -1, 1).astype(dtype))
    elif mode == "wide":
        a = (x - 0.5) * (320 if dtype == "float32" else 2200)
    elif mode == "subnormal":
        a = x * np.finfo(dtype).tiny
    elif mode == "constant":
        a.fill(21.75)
    elif mode in ("first", "middle", "last"):
        a[{"first": 0, "middle": 32771, "last": -1}[mode]] = np.nan
    elif mode == "threshold":
        pts = np.array([-1075, -1074, -1022, -745.1332191019411, -708.3964185322641,
                        -512, -150, -149, -103.972084, -87.33654, -16, 16, 88.72284, 128.,
                        512, 709.782712893384, 1024.], dtype=dtype)
        a = np.nextafter(np.resize(pts, shape), np.where(x < 0.5, -np.inf, np.inf).astype(dtype))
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
        # Exact binary powers and the half-step of each 1/128 reduction bin.
        a = np.resize(np.concatenate([np.arange(-150, 130), (np.arange(-900, 900) + .5) / 128]), shape)
    return prepare(case, path, lambda *args: a.astype(dtype, copy=False))
