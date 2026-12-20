"""Dense unit-interval workloads and controls for the host hyperbolic loops."""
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


def fixture(case, path):
    mode, _, dtype, _, shape, _ = case
    if dtype != "float64" or mode == "special":
        return prepare(case, path)
    rng = np.random.RandomState(42)
    if mode == "official":
        for _ in range(4):
            rng.random_sample(shape)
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
        a *= np.finfo(float).tiny
    elif mode == "constant":
        a.fill(-0.125)
    elif mode in ("first", "middle", "last"):
        a[{"first": 0, "middle": 32771, "last": -1}[mode]] = np.nan
    elif mode == "threshold":
        points = np.array([2. ** -28, float.fromhex("0x1.62e4300000000p-2"),
                           np.log(2.) - 0.25, np.nextafter(1., 0.)])
        edge = np.resize(points, shape)
        a = np.copysign(np.nextafter(edge, a), a)
    return prepare(case, path, lambda *args, **kwargs: a)
