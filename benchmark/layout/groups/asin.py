"""Unary arcsin campaign. Keep case IDs stable for paired replays."""
from cases import CODES, LAYOUTS, np, prepare


def campaign():
    for dtype in ("float64", "float32", "float16", "int32"):
        for n in (1_000, 100_000, 10_000_000):
            yield "official", "arcsin", dtype, "C", (n,), 0

    for dtype in CODES:
        for layout in LAYOUTS:
            if dtype == "decimal" and layout == "unaligned":
                continue
            yield "layout", "arcsin", dtype, layout, (65, 257), 0
        for shape in ((), (0,), (1,), (0, 33), (3, 1, 257), (3, 2, 1, 37)):
            yield "shape", "arcsin", dtype, "C", shape, 0
        if dtype not in ("bool", "decimal", "float16", "float32", "float64", "complex128"):
            for layout in ("C", "step", "reverse"):
                yield "full-width", "arcsin", dtype, layout, (257, 257), 0

    for n in (31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 543, 544, 545,
              4095, 4096, 4097, 65537, 100003):
        for layout in ("C", "offset", "step", "reverse", "unaligned"):
            yield "tail", "arcsin", "float64", layout, (n,), 0
    for width in (63, 64, 65, 127, 128, 129, 511, 512, 513):
        for layout in ("offset", "step", "reverse", "outer-reverse"):
            yield "tile", "arcsin", "float64", layout, (85, width), 0

    for kind in ("tiny", "subnormal", "special", "lower", "upper", "midpoint", "near-one",
                 "near-half", "split", "outside", "sparse", "first", "last", "late", "constant",
                 "run", "sorted", "nonnegative", "negative", "nan-payloads", "bits"):
        for layout in ("C", "step", "offset", "unaligned", "reverse", "readonly"):
            yield kind, "arcsin", "float64", layout, (65537,), 0
    for dtype in ("float16", "float32", "complex128"):
        for layout in ("C", "F", "reverse", "row"):
            yield "special", "arcsin", dtype, layout, (33, 257), 0
    for layout in LAYOUTS:
        yield "layout-large", "arcsin", "float64", layout, (389, 257), 0
    for op in ("arccos", "arctan", "exp2"):
        for layout in ("C", "step", "reverse", "outer-reverse", "offset"):
            yield "control", op, "float64", layout, (65, 257), 0


def fixture(case, path):
    profile, op, dtype, _, shape, _ = case
    if profile in ("layout", "layout-large", "shape", "full-width", "special", "control"):
        return prepare(case, path)

    rng = np.random.RandomState(42)
    if profile == "official":
        for _ in range(4):
            rng.random_sample(shape)
    x = (rng.random_sample(shape) * 2 - 1).astype(dtype)
    if profile == "tiny":
        x *= 2. ** -35
    elif profile == "subnormal":
        x *= np.finfo(float).tiny
    elif profile == "lower":
        x *= 0.49
    elif profile == "upper":
        x = np.copysign(0.51 + 0.49 * np.abs(x), x)
    elif profile == "midpoint":
        # The first three inputs exposed a square-root correction error in a pilot.
        points = [0.5619047235520113, 0.5105209170889673, 0.6052182000154714,
                  0.3359375, 0.421875, 0.5390625, 0.765625, 0.984375]
        x = np.copysign(np.resize(points, shape), x)
    elif profile in ("near-half", "near-one"):
        center = 0.5 if profile == "near-half" else 1.
        steps = rng.randint(-256, 257, size=shape)
        x = np.copysign((np.array(center).view("i8") + steps).view("f8"), x)
    elif profile == "split":
        x[::2] *= 0.49
        x[1::2] = 0.5 + np.abs(x[1::2]) * 0.5
    elif profile == "outside":
        x *= 4
    elif profile == "sparse":
        x[::257] = np.nan
        x[1::239] = -np.inf
        x[2::223] = np.nextafter(1., 2.)
        x[3::211] = -0.
    elif profile in ("first", "last", "late"):
        start = {"first": 0, "last": -32, "late": 32768}[profile]
        x[start:][:32] = np.resize([2., -2., -0., 0., -1., 1., np.inf, -np.inf], 32)
    elif profile == "constant":
        x.fill(-0.125)
    elif profile == "run":
        x = np.repeat(x[::32], 32)[:x.size].copy()
    elif profile == "sorted":
        x.sort()
    elif profile == "nonnegative":
        x = np.abs(x)
    elif profile == "negative":
        x = -np.abs(x)
    elif profile == "nan-payloads":
        x[32::16].view("u8")[:] = 0xfff800000000003f
        x[36::16].view("u8")[:] = 0x7ff0000000000011
    elif profile == "bits":
        x = np.frombuffer(rng.bytes(x.nbytes), dtype="f8").copy()
    return prepare(case, path, lambda *args, **kwargs: x)
