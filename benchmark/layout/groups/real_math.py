"""Cross-host unary and arctan2 checks on the original streams and independent views."""
from cases import CODES, LAYOUTS, MATH, np, prepare, values

OPS = (*MATH, "sqrt", "cbrt", "square", "reciprocal")
TIERS = (1_000, 100_000, 10_000_000)
ANGLES = {"sin", "cos", "tan"}
UNIT = {"arcsin", "arccos", "sinh", "cosh"}
FAMILY = {"arctan", "arctan2", "arcsinh", "tanh"}
LOGS = {"log", "log2", "log10", "log1p", "sqrt", "cbrt", "square", "reciprocal"}


def campaign():
    for op in OPS:
        for dtype in ("int32", "float16", "float32", "float64"):
            for n in TIERS:
                yield "official", op, dtype, "C", (n,), 0

    for op in OPS:
        for dtype in CODES:
            for layout in LAYOUTS:
                if layout == "unaligned" and dtype == "decimal":
                    continue
                yield "views", op, dtype, layout, (17, 521), 0
            for shape in ((), (0,), (1,), (1, 33), (2, 1, 301), (3, 2, 1, 217)):
                layout = "step" if len(shape) > 1 else "C"
                yield "edge", op, dtype, layout, shape, 0
            if dtype in ("int32", "uint32", "int64", "uint64", "int16", "uint16", "char"):
                for layout in ("C", "reverse", "step"):
                    yield "full-width", op, dtype, layout, (19, 263), 0
                for profile in ("first-miss", "last-miss"):
                    yield profile, op, dtype, "C", (4099,), 0
            if op == "arctan2":
                for k in (1, 2):
                    yield "broadcast", op, dtype, "step", (17, 521), k
        for dtype in ("float16", "float32", "float64", "complex128"):
            for layout in ("C", "F", "step", "row"):
                yield "special", op, dtype, layout, (13, 263), 0
        for dtype in ("float32", "float64"):
            for n in (7, 8, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 511, 512, 513, 527,
                      528, 529, 1023, 1024, 1025, 4095, 4096, 4097, 65537):
                yield "boundary", op, dtype, "offset", (n,), 0
            for profile in ("ordinary", "narrow", "late", "discontinuity", "bits", "outliers", "constant"):
                for layout in ("C", "step", "reverse", "unaligned"):
                    yield profile, op, dtype, layout, (33, 521), 0


def discovery(op, dtype, shape, right=False):
    """Rebuild run_unary_benchmarks after its most recent seed reset."""
    stream = np.random.RandomState(42)
    if op in LOGS:
        skip, scale, shift = 0, 100., 1.
    elif op in ("exp", "exp2", "expm1"):
        skip, scale, shift = 1, 10., 0.
    elif op in ANGLES:
        skip, scale, shift = 2, 4., -2.
    elif op in FAMILY:
        skip, scale, shift = (7 if right else 3), 8., -4.
    elif op in UNIT:
        skip, scale, shift = 4, 2., -1.
    elif op == "arccosh":
        skip, scale, shift = 5, 8., 1.
    elif op == "arctanh":
        skip, scale, shift = 6, 1.8, -0.9
    else:
        raise ValueError(op)
    for _ in range(skip):
        stream.random_sample(shape)
    x = stream.random_sample(shape) * scale + shift
    if op in ANGLES:
        x *= np.pi
    return x.astype(dtype)


def fixture(case, path):
    profile, op, dtype, _, shape, _ = case

    def data(dims, dt, key, special=False, seed=123):
        if profile == "official":
            return discovery(op, dt, dims, seed != 123)
        if profile in ("views", "edge", "broadcast", "full-width", "first-miss", "last-miss", "special"):
            return values(dims, dt, key, special, seed)
        rng = np.random.default_rng(seed)
        if profile == "bits":
            return np.frombuffer(rng.bytes(np.prod(dims) * np.dtype(dt).itemsize), dt).reshape(dims)
        if profile == "discontinuity":
            centers = np.array([0., -0., -1., 1., -8., 8., 0.5, np.sqrt(2)-1, np.sqrt(2)+1,
                                *[np.pi * k/4 for k in range(-10, 11)], 71476.0625, 117435.9921875], dt)
            return np.resize(np.stack([centers, np.nextafter(centers, -np.inf),
                                       np.nextafter(centers, np.inf)]), dims).astype(dt)
        x = rng.uniform(-7.99, 7.99, dims).astype(dt)
        if op in UNIT or op == "arctanh":
            x *= 0.125
        if op in LOGS or op == "arccosh":
            x = np.abs(x) + 1
        if profile == "late":
            x.flat[-1] = np.finfo(dt).max
        if profile == "outliers":
            x.flat[::47] = np.inf
            x.flat[13::97] = np.nan
        if profile == "narrow":
            x *= 2. ** -30
        if profile == "constant":
            x.fill(0.25)
        return x

    return prepare(case, path, data)
