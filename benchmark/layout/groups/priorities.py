"""Fixed journey5 priority workloads and out-of-sample layouts. IDs start at zero."""
from cases import CODES, LAYOUTS, np, prepare
import radix

POWERS = {"power-square": 2, "power-cube": 3, "power-half": 0.5}
UNARY = ("sqrt", "cbrt", "reciprocal", "square")
TIERS = (1_000, 100_000, 10_000_000)


def campaign():
    # All 84 powers/roots combinations, including the unranked controls.
    for op in (*UNARY, *POWERS):
        for dtype in ("int32", "float16", "float32", "float64"):
            for n in TIERS:
                yield "official", op, dtype, "C", (n,), n

    # FFT vectors are capped at 1M. Only the 316x316 inverse cases
    # participated in the original ranked intersection.
    for dtype in ("int32", "float64", "complex128"):
        for tier in TIERS:
            n = min(tier, 1_000_000)
            side = int(n ** 0.5)
            for op in ("fft", "fft2", "fftn", "ifft2", "ifftn", "rfft", "ihfft",
                       "rfft2", "rfftn", "irfft2", "irfftn"):
                real = "rfft" in op or op == "ihfft"
                if real and dtype == "complex128":
                    continue
                inverse = op.startswith(("ifft", "irfft"))
                if inverse and tier != 100_000:
                    continue
                shape = (n,) if op in ("fft", "rfft", "ihfft") else (
                    side, side // 2 + 1 if op.startswith("ir") else side)
                yield "official-" + dtype, "fft." + op, "complex128" if inverse else dtype, "C", shape, tier

    for op in UNARY:
        for dtype in CODES:
            for layout in LAYOUTS:
                if dtype != "decimal" or layout != "unaligned":
                    yield "views", op, dtype, layout, (33, 317), 0
            for shape in ((), (0,), (1,), (3, 0, 2), (3, 1, 257), (3, 2, 1, 1237)):
                yield "shape", op, dtype, "C", shape, 0
            if dtype in ("float16", "float32", "float64", "complex128"):
                for layout in ("C", "F", "reverse", "step", "row", "unaligned"):
                    yield "special", op, dtype, layout, (17, 67), 0
            if op in ("reciprocal", "cbrt") and dtype not in (
                    "bool", "decimal", "float16", "float32", "float64", "complex128"):
                for layout in ("C", "F", "unaligned", "step", "reverse"):
                    yield "full-width", op, dtype, layout, (257, 257), 0
                for n in (1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512,
                          513, 4095, 4096, 4097, 65537):
                    for layout in ("C", "offset", "unaligned"):
                        yield "boundary", op, dtype, layout, (n,), 0
            if op == "cbrt" and dtype in ("int32", "uint32", "int64", "uint64"):
                for mode in ("first-miss", "late-miss"):
                    yield mode, op, dtype, "C", (65537,), 0

    for dtype in CODES:
        for layout in LAYOUTS:
            if dtype == "decimal" and layout == "unaligned":
                continue
            for op in ("fft", "ifft", "rfft", "irfft"):
                cols = 32 if op == "irfft" else 31
                yield "narrow", "fft." + op, dtype, layout, (31, cols), 0
    for case in radix.campaign():
        if not case[0].startswith("matrix-") or case[0] == "matrix-view":
            yield case
    for length in (11, 13, 17, 19, 23, 29, 31, 41, 47, 53, 71, 79, 83, 89, 97, 103):
        for scale in (1, 2, 3, 4, 5, 6, 8, 9):
            n = length * scale
            for op in ("fft", "ifft", "rfft", "irfft"):
                if op == "irfft" and n % 2:
                    continue
                for dtype in ("float32", "float64"):
                    cols = n // 2 + 1 if op == "irfft" else n
                    yield "prime", "fft." + op, dtype, "C", (17, cols), n
    for side in (31, 47, 79, 89, 128, 158, 316):
        for op in ("fft2", "fftn", "ifft2", "ifftn", "rfft2", "rfftn", "irfft2", "irfftn"):
            for dtype in ("int32", "float64", "complex128", "float32"):
                if dtype == "complex128" and op.startswith("r"):
                    continue
                shape = (side, side // 2 + 1 if op.startswith("irfft") else side)
                yield "grid", "fft." + op, dtype, "C", shape, side


def fixture(case, path):
    profile, op, dtype, layout, shape, k = case
    if profile.startswith("official"):
        rng = np.random.RandomState(42)
        code = dtype if profile == "official" else profile[9:]
        dims = (shape[0], shape[0]) if len(shape) == 2 else shape
        if op in UNARY or op == "power-half":
            a = (rng.random_sample(dims) * 100 + 1).astype(code)
        elif code == "int32":
            a = rng.randint(-50, 50, dims, dtype=code)
        else:
            a = (rng.random_sample(dims) * 100 - 50).astype(code)
        if op.startswith("fft.ir"):
            a = np.fft.rfft2(a)
        elif op.startswith("fft.if"):
            a = np.fft.fft2(a)
        if op in POWERS:
            request, x, _, _ = prepare((profile, "square", dtype, layout, shape, k),
                                       path, lambda *args: a)
            request["Op"] = op
            return request, x, None, lambda: np.power(x, POWERS[op])
        return prepare(case, path, lambda *args: a)
    if profile == "boundary":
        code = "uint16" if dtype == "char" else dtype
        info = np.iinfo(code)
        edges = [info.min, info.max, 1, 0, 2, 3]
        if info.min < 0:
            edges += [-1, -2]
        if info.max > 1024:
            edges += [1023, 1024, 1025]
            if info.min < 0:
                edges += [-1025, -1024, -1023]
        a = np.resize(np.array(edges, dtype=code), shape)
        return prepare(case, path, lambda *args: a)
    if op.startswith("fft."):
        return radix.fixture(case, path)
    if dtype == "decimal" and op == "reciprocal":
        # Decimal cannot represent 1/3 or Infinity. Use exact powers of two.
        return prepare(case, path, lambda *args: np.resize(np.array([1., -1., 2., -8.]), shape))
    return prepare(case, path)
