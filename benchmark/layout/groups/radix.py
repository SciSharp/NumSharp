"""Replay the Fourier discovery matrices and exercise the generic prime-radix passes."""
from cases import CODES, LAYOUTS, np, prepare


def campaign():
    for side in (316, 1000):
        for dtype in ("int32", "float64", "complex128"):
            if side == 1000 and dtype != "float64":
                continue
            for op in ("fft2", "fftn", "ifft2", "ifftn", "rfft2", "rfftn", "irfft2", "irfftn"):
                if "rfft" in op and dtype == "complex128":
                    continue
                shape = (side, side // 2 + 1) if op.startswith("irfft") else (side, side)
                actual = "complex128" if op.startswith("i") else dtype
                yield "matrix-" + dtype, "fft." + op, actual, "C", shape, 0

    for dtype in CODES:
        for layout in LAYOUTS:
            if layout == "unaligned" and dtype == "decimal":
                continue
            for op in ("fft", "ifft", "rfft", "irfft"):
                n = 159 if op == "irfft" else 316
                yield "views", "fft." + op, dtype, layout, (17, n), 0

    for op in ("fft", "ifft", "rfft", "irfft"):
        dtype = "float64" if op == "rfft" else "complex128"
        for n in (0, 1, 2, 13, 26, 28, 31, 44, 52, 76, 79, 104, 128, 156, 158, 164, 169,
                  212, 248, 312, 315, 316, 317, 318, 332, 428, 632, 1000, 1024, 1248, 2528,
                  3792, 10400, 16380, 16384, 16388, 32760, 32768, 32776, 80896, 323584):
            # irfft defaults to an even output length.
            if op == "irfft" and n % 2:
                continue
            width = n // 2 + 1 if op == "irfft" else n
            yield "length", "fft." + op, dtype, "C", (width,), n
        for profile in ("special", "signed-zero", "subnormal", "mixed-nan", "large"):
            for layout in ("C", "F", "step", "reverse", "unaligned", "row"):
                yield profile, "fft." + op, dtype, layout, (9, 159 if op == "irfft" else 316), 0

    for op in ("fft2", "ifft2", "rfft2", "irfft2", "fftn", "ifftn", "rfftn", "irfftn"):
        for layout in LAYOUTS:
            dtype = "float64" if op.startswith("r") else "complex128"
            shape = (52, 159 if op.startswith("irfft") else 316)
            yield "matrix-view", "fft." + op, dtype, layout, shape, 0


def fixture(case, path):
    profile, op, dtype, _, shape, _ = case
    if profile.startswith("matrix-") and profile != "matrix-view":
        seed_dtype = profile[7:]
        rng = np.random.RandomState(42)
        dims = (shape[0], shape[0])
        if seed_dtype == "int32":
            a = rng.randint(-50, 50, dims, dtype=seed_dtype)
        else:
            a = (rng.random_sample(dims) * 100 - 50).astype(seed_dtype)
        if op.startswith("fft.ir"):
            a = np.fft.rfft2(a)
        elif op.startswith("fft.i"):
            a = np.fft.fft2(a)
        return prepare(case, path, lambda *args, **kw: a)

    if profile in ("signed-zero", "subnormal", "mixed-nan", "large"):
        data = {
            "signed-zero": [0., -0., -0., 0.],
            "subnormal": [np.nextafter(0., 1.), -np.nextafter(0., 1.), 0., np.finfo(float).tiny],
            "mixed-nan": np.array([0x7ff8000000001234, 0xfff8000000000056, 0, 1], dtype="u8").view("f8"),
            "large": [1e281, -1e281, 2e280, -1e279]
        }[profile]
        a = np.resize(data, shape).astype(dtype)
        if dtype == "complex128":
            a.imag = np.roll(a.real, 1)
        return prepare(case, path, lambda *args, **kw: a)
    return prepare(case, path)
