"""Single and multiple order statistics on the original priority inputs and independent cases."""
from cases import CODES, LAYOUTS, np, prepare, values


def campaign():
    # Replay the exact arrays in the top-15 comparison, including its 1M cap.
    for dtype in ("int32", "int64", "float32", "float64"):
        for op in ("partition", "argpartition"):
            for tier in (1_000, 100_000, 10_000_000):
                n = min(tier, 1_000_000)
                yield "official", op, dtype, "C", (n,), n // 2
                if dtype in ("int32", "float64"):
                    yield "method", op, dtype, "C", (n,), n // 2
    for dtype in CODES:
        for op in ("partition", "argpartition"):
            for layout in LAYOUTS:
                if layout == "unaligned" and dtype == "decimal":
                    continue
                yield "views", op, dtype, layout, (3, 2051), 1025
                yield "axis0", op, dtype, layout, (1025, 3), -511
                yield "flat", op, dtype, layout, (5, 205), 512
                yield "many", op, dtype, layout, (3, 1031), 515
            for layout in ("C", "F", "step", "reverse", "row", "outer-reverse", "T"):
                yield "middle", op, dtype, layout, (2, 1027, 3), 355
            for n in (0, 1, 15, 31, 127, 143, 144, 145, 255, 256, 257, 511, 512, 513,
                      514, 515, 516, 517, 518, 519, 520, 575, 576, 577, 1023, 1024, 1025,
                      4095, 4096, 4097, 16383, 16384, 16385):
                yield "boundary", op, dtype, "offset", (n,), n // 2
            for profile in ("random", "full-width", "ascending", "descending", "constant", "binary",
                            "rotated", "organ-pipe", "sawtooth", "sparse", "nearly-sorted"):
                yield profile, op, dtype, "C", (65_537,), 32_768
            for k in (0, 1, 3, 16, 63, 64, 65, 99, 997, -257, -3, -1, 8193, -8194):
                yield "rank", op, dtype, "C", (8193,), k
            for shape in ((), (0, 3), (2, 0), (0, 0), (1, 1), (1, 1025, 1)):
                yield "shape", op, dtype, "C", shape, 0
            if dtype in ("float16", "float32", "float64", "complex128"):
                for profile in ("exceptional", "zero", "payload"):
                    for layout in ("C", "F", "step", "reverse", "row", "unaligned"):
                        yield profile, op, dtype, layout, (3, 4099), 2049

    # Also exercise the broader integer distribution in the standalone C# suite.
    for dtype in ("int32", "int64"):
        for op in ("partition", "argpartition"):
            for n in (1_000, 100_000, 1_000_000):
                yield "wide-domain", op, dtype, "C", (n,), n // 2


def original_key(case):
    profile, op, dtype, _, shape, _ = case
    if profile in ("official", "method"):
        prefix = "a" if profile == "method" else "np"
        tier = 10_000_000 if shape[0] == 1_000_000 else shape[0]
        return f"{prefix}.{op}|{dtype}|{tier}"


def data(profile, shape, dtype):
    t = np.dtype(dict(char="uint16", decimal="float64").get(dtype, dtype))
    if profile in ("official", "method"):
        rng = np.random.RandomState(42)
        if t.kind == "i":
            return rng.randint(-50, 50, shape, dtype=t)
        return (rng.random_sample(shape) * 100 - 50).astype(t)
    if profile == "wide-domain":
        return np.random.RandomState(42).randint(-1000, 1000, shape).astype(t)
    a = values(shape, dtype, "full-width" if profile == "full-width" else "partition")
    if profile == "exceptional":
        a = values(shape, dtype, "partition", special=True)
        if t.kind == "c":
            a.imag.flat[::7] = np.nan
    elif profile == "payload":
        real = a.real
        u = real.view("u" + str(real.itemsize))
        quiet = np.array([np.nan], dtype=real.dtype).view(u.dtype)[0]
        u.flat[::17] = quiet | 13
        u.flat[3::23] = quiet | 23 | (1 << (8 * real.itemsize - 1))
    elif profile == "zero":
        a.flat[::3] = 0.
        a.flat[1::3] = -0.
    elif profile in ("ascending", "descending", "rotated", "nearly-sorted", "organ-pipe"):
        a.sort()
        if profile == "descending":
            a = a[::-1]
        if profile == "rotated":
            a = np.roll(a, a.size // 2)
        if profile == "nearly-sorted":
            a[::151] = a[::151][::-1].copy()
        if profile == "organ-pipe":
            a = np.concatenate([a[::2], a[-2::-2]])
    elif profile == "constant":
        a.fill(1)
    elif profile == "binary":
        a = (a.real > 0).astype(t)
    elif profile == "sparse":
        a[np.arange(a.size) % 113 != 0] = 0
    elif profile == "sawtooth":
        a = (np.arange(a.size) % 101).astype(t)
    elif profile == "random":
        rng = np.random.default_rng(521)
        if t.kind == "f" and dtype != "decimal":
            a = rng.standard_normal(shape).astype(t)
        elif t.kind in "iu":
            a = rng.integers(np.iinfo(t).min, np.iinfo(t).max, shape, dtype=t)
    return a


def fixture(case, path):
    profile, op, dtype, layout, shape, k = case
    src = data(profile, shape, dtype)
    req, a, _, _ = prepare(case, path, lambda *args: src)
    if profile == "method":
        req["Op"] = "a." + op
        if op == "partition":
            def call():
                copy = a.copy()
                copy.partition(k)
                return copy
        else:
            call = lambda: a.argpartition(k)
    else:
        req["Axis"] = axis = {"axis0": 0, "middle": -2, "flat": None}.get(profile, -1)
        ranks = k
        if profile == "many":
            req["Ranks"] = ranks = [k, 3, -2, k, 117, -1]
        fn = getattr(np, op)
        call = lambda: fn(a, ranks, axis=axis)
    return req, a, None, call


def compare(request, a, expected, actual):
    """Unspecified positions may vary. Every bit, index, rank and partition boundary still matters."""
    axis = request.get("Axis", -1)
    if axis is None or not a.ndim:
        axis, a = -1, a.ravel()
    source = np.moveaxis(a, axis, -1)
    result = np.moveaxis(actual, axis, -1)
    reference = np.moveaxis(expected, axis, -1)
    n = source.shape[-1]
    if "argpartition" in request["Op"]:
        if not np.all(np.sort(result) == np.arange(n)):
            return "indices"
        result = np.take_along_axis(source, result, axis=-1)
        reference = np.take_along_axis(source, reference, axis=-1)
    else:
        bits = f"u{a.itemsize}" if a.itemsize <= 8 else "V16"
        if not np.array_equal(np.sort(source.view(bits)), np.sort(result.view(bits))):
            return "permutation"
    if result.size:
        # Sorting only within each side must recover the complete sorted line.
        # Separate real and imaginary NaNs in the complex order.
        order = np.sort(source)
        got = result.copy()
        start = 0
        for k in sorted(set(i % n for i in request.get("Ranks", [request["K"]]))):
            got[..., start:k].sort()
            start = k + 1
            if not equal(result[..., k], reference[..., k]):
                return "rank"
        got[..., start:].sort()
        if not equal(got, order):
            return "partition"
    return "exact" if expected.tobytes() == actual.tobytes() else "order"


def equal(x, y):
    if x.dtype.kind == "c":
        return np.array_equal(x.real, y.real, equal_nan=True) and np.array_equal(x.imag, y.imag, equal_nan=True)
    return np.array_equal(x, y, equal_nan=True)
