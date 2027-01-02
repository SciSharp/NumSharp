"""Append the implementation fixtures without changing the 7,693 survey IDs."""
from cases import CODES, FREQUENCIES, LAYOUTS, MATH, ORDER, cases, np, prepare

INTEGERS = ("bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")
RANGE_SIZES = (0, 1, 2, 3, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 66, 127, 128, 129, 257, 1025, 4096, 100000)
MISSES = ("full-width", "first-miss", "last-miss")


def layouts(dtype, names=LAYOUTS):
    # Decimal uses a float64 transport, which cannot represent this physical view.
    return (name for name in names if dtype != "decimal" or name != "unaligned")


def campaign():
    yield from cases(survey=True)
    for op, dtype in (("exp2", "float64"), ("cbrt", "int32")):
        for n in (1000, 100000, 10000000):
            yield "paired", op, dtype, "C", (n,), 0
    for op in ("exp2", "cbrt"):
        for dtype in CODES:
            if op == "cbrt" and dtype == "complex128":
                continue
            for layout in layouts(dtype):
                yield "unary", op, dtype, layout, (129, 513), 0
    for layout in ("C", "F", "offset", "step", "reverse", "outer-reverse", "T", "unaligned", "readonly"):
        for mode in ("irregular", "symmetric", "edges", "tie", "subnormal", "zero"):
            yield mode, "exp2", "float64", layout, (127, 257), 0
    for n in (0, 1, 4, 15, 16, 31, 32, 33, 511, 512, 513, 543, 1023, 1024, 1025, 4095, 4096, 4097, 65537):
        for layout in ("C", "offset", "unaligned", "reverse"):
            yield "irregular", "exp2", "float64", layout, (n,), 0
    for dtype in ("int16", "uint16", "char", "int32", "uint32", "int64", "uint64"):
        for mode in ("first-miss", "last-miss", "full-width"):
            yield mode, "cbrt", dtype, "C", (262147,), 0
    yield from products()
    yield from slices()
    yield from ranges_and_ordering()
    yield from transforms()
    for dtype in INTEGERS + ("char",):
        for layout in LAYOUTS:
            yield "angle-view", "arctan2", dtype, layout, (129, 257), 0
        for layout in ("step", "reverse"):
            if dtype != "bool":
                for mode in MISSES:
                    yield mode, "arctan2", dtype, layout, (4097,), 0
            for k in (1, 2):
                yield "broadcast", "arctan2", dtype, layout, (128, 257), k


def products():
    for dtype in CODES:
        for layout in layouts(dtype):
            yield "gevm", "vecmat", dtype, layout, (128, 257), 0
        for shape in ((127, 129), (129, 127), (513, 33), (257, 1), (1, 257), (16, 129)):
            yield "gevm", "vecmat", dtype, "T", shape, 0
    for dtype in ("float32", "float64"):
        for shape in ((1, 33), (3, 257), (4, 257), (7, 257), (8, 257), (15, 257), (16, 257),
                      (17, 257), (127, 128), (128, 128), (128, 129), (129, 128), (129, 129),
                      (129, 4), (129, 8), (255, 33), (256, 127), (257, 63), (511, 513),
                      (512, 512), (513, 513), (1024, 1024)):
            for layout in ("C", "T"):
                yield "gevm-accurate", "vecmat", dtype, layout, shape, 0
        for layout in ("F", "C", "T", "row", "column", "scalar-broadcast", "step", "reverse"):
            yield "special", "vecmat", dtype, layout, (257, 129), 0
    for dtype in ("float32", "float64"):
        for op in ("matmul", "matvec", "vecmat"):
            for layout in LAYOUTS:
                yield "control", op, dtype, layout, (128, 257), 0


def slices():
    for op in [name for name in MATH if name != "arctan2"] + ["cbrt"]:
        for dtype in INTEGERS + ("float16", "char"):
            for layout in ("step", "reverse", "offset", "outer-reverse"):
                yield "slice", op, dtype, layout, (33, 257), 0
            if dtype in ("int16", "uint16", "int32", "int64", "uint64", "char", "uint32"):
                for mode in MISSES:
                    yield mode, op, dtype, "step", (4097,), 0
            if dtype == "float16":
                for layout in ("step", "reverse"):
                    yield "special", op, dtype, layout, (41, 257), 0
                    yield "all-bits", op, dtype, layout, (262144,), 0


def ranges_and_ordering():
    for dtype in CODES:
        for n in RANGE_SIZES:
            yield "ranges", "arange", dtype, "C", (0,), n
    for dtype in ("int32", "float32", "float64", "int64"):
        for n in (1000, 1000000, 10000000):
            yield "ranges", "arange", dtype, "C", (0,), n
    for op in FREQUENCIES:
        for n in RANGE_SIZES + (1000000, 10000000):
            yield "ranges", op, "float64", "C", (0,), n
    for op in ("unique", "unique_values", *ORDER):
        for dtype in CODES:
            for layout in layouts(dtype, ("C", "F", "T", "offset", "step", "reverse", "outer-reverse", "row",
                                          "column", "scalar-broadcast", "readonly", "align-off", "unaligned")):
                yield "ordered", op, dtype, layout, (33, 257), 128 if op in ORDER else 0
            for layout in ("row", "column", "scalar-broadcast"):
                if dtype in ("float16", "float32", "float64", "complex128"):
                    yield "special", op, dtype, layout, (33, 129), 64 if op in ORDER else 0
                yield "ordered", op, dtype, layout, (389, 257), 128 if op in ORDER else 0


def transforms():
    for dtype in CODES:
        for op in ("fft.fft", "fft.rfft", "fft.ifft", "fft.fftn", "fft.rfft2"):
            if dtype == "complex128" and "rfft" in op:
                continue
            for layout in layouts(dtype):
                yield "pack", op, dtype, layout, (33, 129), 0
        if dtype in INTEGERS[1:] + ("char",):
            for op in ("fft.fft", "fft.rfft"):
                for layout in ("step", "C", "row"):
                    yield "full-width", op, dtype, layout, (16, 257), 0
    for dtype in ("int32", "float64", "complex128"):
        for op in ("fft.fft", "fft.rfft", "fft.fftn", "fft.rfft2"):
            if dtype == "complex128" and "rfft" in op:
                continue
            for layout in ("C", "F", "step", "T", "row", "column", "scalar-broadcast", "offset", "reverse"):
                yield "spectral", op, dtype, layout, (128, 768), 0


def fixture(case, path):
    mode, op, dtype, _, shape, _ = case
    if mode not in ("irregular", "symmetric", "tie", "edges", "zero", "subnormal", "paired", "gevm-accurate", "all-bits"):
        return prepare(case, path)
    rng = np.random.RandomState(42)

    def generate(dims, dt, distribution, special=False, seed=123):
        if mode == "all-bits":
            return np.arange(shape[0], dtype="u2").view("f2")
        if mode == "gevm-accurate":
            return rng.uniform(-1., 1., dims).astype(dt)
        if mode == "paired":
            if op == "cbrt":
                return (rng.random_sample(shape) * 100 + 1).astype(dtype)
            rng.random_sample(shape)  # Match the discovery fixture's second random draw.
        if mode in ("paired", "irregular"):
            return rng.random_sample(shape) * 10
        if mode == "symmetric":
            return rng.uniform(-1000, 1000, shape)
        if mode == "tie":
            return np.nextafter(rng.randint(-250000, 250000, shape) / 256., np.inf)
        if mode == "zero":
            return rng.uniform(-1, 1, shape) * 2**-52
        if mode == "subnormal":
            return rng.uniform(-1080, -1022, shape)
        return np.resize(np.array([np.inf, -np.inf, -0., 0., np.nan, -1074., -1075., -1022., 1024.,
                                   1023.5, 0.25, 1.234567, np.nextafter(-1075., 0.)]), shape)

    return prepare(case, path, generate)
