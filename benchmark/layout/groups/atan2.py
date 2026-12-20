"""Focused arctan2 replay. The first three cases mirror the official Unary random stream."""
from cases import CODES, LAYOUTS, np, prepare


def campaign():
    for n in (1_000, 100_000, 10_000_000):
        yield "official", "arctan2", "float64", "C", (n,), 0
    for dtype in CODES:
        for layout in LAYOUTS:
            if layout == "unaligned" and dtype == "decimal":
                continue  # Decimal uses float64 transport. Test odd addresses in the managed suite.
            yield "layout", "arctan2", dtype, layout, (65, 257), 0
        for shape in ((), (0,), (1,), (0, 33), (3, 1, 257)):
            yield "edge", "arctan2", dtype, "C", shape, 0
        for k in (1, 2):
            yield "broadcast", "arctan2", dtype, "C", (65, 257), k
    for n in (4, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 159, 160, 161, 511, 512, 513, 4097, 65537):
        for layout in ("C", "offset", "reverse", "unaligned"):
            yield "tail", "arctan2", "float64", layout, (n,), 0
    for profile in ("near-bin", "near-tie", "special", "sparse", "zero", "skew", "huge", "tiny",
                    "late-bailout", "identical", "positive", "negative", "wide", "axes"):
        for layout in ("C", "offset", "unaligned", "step", "reverse", "readonly"):
            yield profile, "arctan2", "float64", layout, (65537,), 0


def fixture(case, path):
    profile, _, dtype, _, shape, _ = case
    if profile == "official":
        rng = np.random.RandomState(42)
        # create_positive_array resets the seed. Skip positive, small and angles.
        for _ in range(3):
            rng.random_sample(shape)
        y = rng.random_sample(shape) * 8 - 4
        for _ in range(3):
            rng.random_sample(shape)
        x = rng.random_sample(shape) * 8 - 4
        return prepare(case, path, lambda *args, seed=123, **kw: y if seed == 123 else x)
    if dtype != "float64" or profile in ("edge", "broadcast"):
        return prepare(case, path)

    def coordinates(dims, dtype, dist, special=False, seed=123):
        rng = np.random.default_rng(seed)
        v = rng.uniform(-4, 4, dims)
        if profile in ("near-bin", "near-tie"):
            if seed == 123:
                r = (rng.integers(0, 256, dims) + (0.5 if profile == "near-tie" else 0)) / 256
                v = np.copysign(np.nextafter(r, v), v)
            else:
                v = np.copysign(1., v)
        elif profile in ("special", "sparse", "late-bailout"):
            f = np.finfo(float)
            pool = [0., -0., np.inf, -np.inf, np.nan, 1., -1., f.max, f.min, f.tiny,
                    f.smallest_subnormal, -f.smallest_subnormal]
            if profile == "late-bailout":
                v[32768:32800] = 0.
            else:
                lanes = v[::1 if profile == "special" else 31]
                lanes[:] = rng.choice(pool, lanes.shape)
        elif profile == "zero":
            v.fill(-0. if seed == 123 else 0.)
        elif profile == "axes":
            lanes = v[::2] if seed == 123 else v[1::2]
            lanes[:] = np.copysign(0., lanes)
        elif profile == "skew":
            if seed == 123:
                v *= 2.**-50
        elif profile in ("huge", "tiny"):
            v *= 1e280 if profile == "huge" else 1e-280
        elif profile == "identical":
            v = np.random.default_rng(789).uniform(-4, 4, dims)
        elif profile in ("positive", "negative"):
            v = np.abs(v) if profile == "positive" else -np.abs(v)
        elif profile == "wide":
            v = np.ldexp(v, rng.integers(-1000, 1001, dims))
        return v

    return prepare(case, path, coordinates)
