"""Deterministic cases shared by the .NET and NumPy workers in run.py."""
import hashlib

import numpy as np

CODES = dict(bool="Boolean", int8="SByte", uint8="Byte", int16="Int16", uint16="UInt16",
             int32="Int32", uint32="UInt32", int64="Int64", uint64="UInt64", float16="Half",
             float32="Single", float64="Double", complex128="Complex", char="Char", decimal="Decimal")
LAYOUTS = ("C", "F", "T", "offset", "step", "reverse", "outer-reverse", "readonly",
           "align-off", "unaligned", "row", "column", "scalar-broadcast")
VECTORS = ("C", "offset", "step", "reverse", "readonly", "align-off", "unaligned", "scalar-broadcast")
MATH = "exp exp2 expm1 log log1p log2 log10 sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh arctan2".split()
FFT = "fft.fft fft.ifft fft.fft2 fft.ifft2 fft.rfft fft.irfft fft.rfft2 fft.irfft2 fft.fftn fft.ifftn fft.rfftn fft.irfftn fft.ihfft fft.hfft".split()
PRODUCTS = ["matmul", "matvec", "tensordot"]
ORDER = ["sort", "argsort", "partition", "argpartition"]
VECTORS_IN = ["diag", "diagflat", "vander"]
CREATION = ["eye", "identity", "arange"]
REPRESENTATIVES = "expm1 log1p sin arcsin sinh arcsinh arctan2".split()


def cases(expanded=False, survey=False):
    """Yield profile, operation, dtype, layout, logical shape, parameter."""
    for dtype in ("float64", "float32"):
        for op in MATH + PRODUCTS + ORDER + ["sum", "prod", "repeat", "tile"]:
            shape = (128, 257) if op in PRODUCTS else (389, 257)
            k = 128 if op in ORDER else 3
            for layout in LAYOUTS:
                yield "layout", op, dtype, layout, shape, k
        for op in VECTORS_IN:
            for layout in VECTORS:
                yield "layout", op, dtype, layout, (317,), 32 if op == "vander" else 0
        for op in CREATION:
            for k in (0, 1, 31, 32, 33, 317, 1024):
                yield "construct", op, dtype, "C", (0,), k if op != "arange" else k*k
    for op in FFT:
        # The managed engine stores Complex128. Use double precision for both twins.
        dtype = "float64" if op.startswith(("fft.r", "fft.ih")) else "complex128"
        for layout in LAYOUTS:
            yield "layout", op, dtype, layout, (128, 768), 0
    for dtype in CODES:
        for op in REPRESENTATIVES + ["fft.fft", "matmul", "partition", "diag", "sum", "prod"]:
            if op == "arctan2" and dtype == "complex128":
                continue
            for layout in ("C", "step", "reverse", "scalar-broadcast" if op == "diag" else "row"):
                yield "dtype", op, dtype, layout, (65,) if op == "diag" else (41, 257), 0 if op == "diag" else 128
    for n in (15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
        for op in REPRESENTATIVES + ["matvec", "partition", "fft.fft", "fft.rfft", "sum"]:
            for layout in ("C", "step"):
                yield "tail", op, "float64", layout, (17, n), n // 2
    for op in MATH + ["sum", "prod"]:
        for shape in ((), (0,), (1,), (0, 33), (3, 1, 33)):
            yield "edge", op, "float64", "step" if len(shape) == 3 else "C", shape, 0
        for dtype in ("float16", "float32", "float64"):
            yield "special", op, dtype, "reverse", (17, 257), 0
    for op in FFT + PRODUCTS + ORDER:
        for shape in ((0, 33), (3, 0), (1, 1), (3, 5, 33)):
            yield "edge", op, "float64", "C", shape, 0
    for op in VECTORS_IN:
        for n in (0, 1, 31, 32, 33, 129):
            for k in (-1, 0, 1) if op != "vander" else (0, 1, 7):
                yield "edge", op, "float64", "C", (n,), k
    if expanded or survey:
        yield from expanded_cases()
    if survey:
        yield from survey_cases()


def expanded_cases():
    """Keep the survey IDs stable. Add dtype, boundary and repeated-work checks for kernel changes."""
    for dtype in CODES:
        for op in MATH + ["matvec"]:
            if dtype == "complex128" and op == "arctan2":
                continue
            layouts = ("row", "column", "scalar-broadcast")
            if op == "arctan2":
                layouts = ("step", "reverse", "T")
            elif op == "matvec":
                layouts = ("F", "T", "C")
            for layout in layouts:
                yield "extra", op, dtype, layout, (128, 257), 0
    for dtype in ("float32", "float64"):
        for m, n in ((7, 17), (8, 17), (9, 17), (15, 33), (16, 33), (17, 33), (31, 33), (32, 33),
                     (33, 33), (127, 257), (129, 257), (131, 257), (320, 320), (1024, 1024),
                     (1024, 513), (8192, 8)):
            yield "vectors", "matvec", dtype, "F", (m, n), 0
        for op in ("arctan2", "matvec"):
            for layout in ("step", "reverse", "F", "T", "column", "row"):
                yield "special", op, dtype, layout, (65, 257), 0
    for dtype in CODES:
        for op in ("eye", "identity", "diag", "diagflat"):
            for m in (64, 317, 512):
                shape, k = ((0,), m) if op in CREATION else ((m,), 0)
                yield "diagonal", op, dtype, "C", shape, k
        for op in ("fft.fft", "fft.rfft", "fft.irfft"):
            if dtype == "complex128" and op == "fft.rfft":
                continue
            for layout in ("row", "scalar-broadcast"):
                yield "spectra", op, dtype, layout, (63, 257), 0
    for op in ("fft.fft", "fft.ifft", "fft.rfft", "fft.irfft"):
        for n in (15, 16, 17, 63, 64, 65, 127, 128, 129, 257, 1024):
            for layout in ("row", "column", "scalar-broadcast"):
                dtype = "float64" if op == "fft.rfft" else "complex128"
                yield "spectra", op, dtype, layout, (65, n), 0
    for dtype in ("int32", "float64"):
        for n in (127, 128, 129, 181, 182, 255, 256, 257, 511, 512, 513, 724, 725, 1024):
            yield "diagonal", "diag", dtype, "reverse", (n,), -1
            yield "diagonal", "eye", dtype, "C", (0,), n
    for dtype in CODES:
        for layout in ("C", "F", "T", "step", "reverse", "outer-reverse", "row", "column",
                       "scalar-broadcast", "offset", "readonly", "align-off", "unaligned"):
            if dtype == "decimal" and layout == "unaligned":
                continue
            yield "gemv", "matvec", dtype, layout, (129, 513), 0
        for m, n in ((1, 1), (3, 5), (7, 127), (31, 31), (32, 32), (33, 33),
                     (256, 0), (0, 32), (33, 1024)):
            for layout in ("C", "F"):
                yield "gemv", "matvec", dtype, layout, (m, n), 0
    for dtype in ("int32", "float16", "complex128", "decimal", "uint8"):
        for layout in ("C", "F", "step"):
            yield "gemv", "matmul", dtype, layout, (129, 33), 0
    for dtype in ("float32", "float64"):
        for m, n in ((31, 33), (389, 257), (10000, 1000)):
            for op, layout in (("arctan2", "step"), ("arctan2", "C"), ("matvec", "F"),
                               ("matvec", "C"), ("exp2", "column"), ("exp2", "scalar-broadcast")):
                yield "tier", op, dtype, layout, (m, n), 0
    for op in ("fft.fft", "fft.rfft", "fft.irfft"):
        for m, n in ((31, 33), (128, 768), (1000, 1000)):
            for layout in ("C", "row"):
                dtype = "float64" if op == "fft.rfft" else "complex128"
                yield "tier", op, dtype, layout, (m, n), 0
    for op in ("diag", "diagflat", "eye", "identity"):
        for n in (32, 316, 3162):
            shape, k = ((0,), n) if op in CREATION else ((n,), 0)
            yield "tier", op, "float64", "C", shape, k
    for dtype in ("bool", "int8", "uint8", "int16", "uint16", "char", "int32", "uint32", "int64", "uint64"):
        for n in (511, 512, 513, 1000, 100000, 10000000):
            yield "angles", "arctan2", dtype, "C", (n,), 0
        if dtype != "bool":
            for profile in ("first-miss", "last-miss"):
                yield profile, "arctan2", dtype, "C", (100000,), 0
    unary = "cos log exp sin exp2 cosh sinh log10 tan arctan".split()
    for dtype in ("bool", "int8", "uint8", "int16", "uint16", "char", "int32", "uint32", "int64", "uint64"):
        for op in unary:
            for n in (1000, 100000):
                yield "integer", op, dtype, "C", (n,), 0
            if dtype not in ("bool", "int8", "uint8"):
                yield "full-width", op, dtype, "C", (262145,), 0
                yield "late-miss", op, dtype, "C", (100000,), 0
        for op in ("cos", "log"):
            for n in (511, 512, 4095, 4096):
                yield "integer", op, dtype, "offset", (n,), 0
            for layout in ("F", "reverse", "readonly", "unaligned"):
                yield "integer", op, dtype, layout, (129, 513), 0
    for op in ("sin", "exp2"):
        yield "half-table", op, "float16", "C", (262145,), 0


# Append the cross-host survey without changing any of the first 5,035 IDs.
SURVEY_BINARY = ("add", "multiply", "equal", "greater", "maximum", "minimum", "power",
                 "stack", "concatenate", "vecdot", "vdot", "isclose")
SURVEY_PRODUCTS = ("einsum", "vecmat")
FREQUENCIES = ("fft.fftfreq", "fft.rfftfreq")


def survey_cases():
    """Probe additional families on the same layouts as the original math and FFT matrix."""
    unary = ("sqrt", "cbrt", "square", "reciprocal", "ceil", "floor", "abs", "negative",
             "copy", "flatten", "unique", "unique_values",
             "mean", "var", "std", "argmax", "argmin", "max", "min", "nanmean", "nanmax",
             "isin", "intersect1d", "digitize", "lexsort", "sort_complex", "isfinite", "isnan")
    for dtype in ("float32", "float64"):
        for op in unary + SURVEY_BINARY + SURVEY_PRODUCTS:
            shape = ((33, 257) if op in ("argmax", "argmin") else
                     (128, 257) if op in SURVEY_PRODUCTS else (127, 257))
            for layout in LAYOUTS:
                yield "layout", op, dtype, layout, shape, 0
        for op in ("add", "multiply"):
            for layout in LAYOUTS:
                for k in (1, 2):
                    yield "broadcast", op, dtype, layout, (127, 257), k
        for op in ("sqrt", "cbrt", "square", "reciprocal", "power", "var", "argmax", "argmin",
                   "isfinite", "isclose", "max", "min", "equal", "greater"):
            for layout in ("step", "T", "readonly", "row"):
                yield "special", op, dtype, layout, (33, 65), 0
            for shape in ((), (0,), (1,), (3, 0), (1, 31, 33)):
                yield "edge", op, dtype, "step" if len(shape) > 1 else "C", shape, 0
        for op in ("vecmat", "einsum"):
            for shape in ((0, 32), (31, 0), (1, 1), (33, 65)):
                for layout in ("F", "step", "reverse"):
                    yield "zero-axis", op, dtype, layout, shape, 0
    for op in FREQUENCIES:
        for n in (0, 1, 31, 32, 33, 257, 1000, 100000, 1000000):
            yield "construct", op, "float64", "C", (0,), n
    for dtype in ("int32", "int64"):
        for layout in VECTORS:
            yield "layout", "bincount", dtype, layout, (32769,), 0
    for dtype in CODES:
        for op in ("argmax", "argmin", "sort", "argsort", "square", "unique_values", "copy", "repeat",
                   "add", "multiply", "equal", "max", "min", "stack"):
            for layout in ("T", "step", "reverse", "scalar-broadcast"):
                yield "dtype", op, dtype, layout, (33, 65), 3 if op == "repeat" else 0
    for dtype in ("int32", "float64"):
        for n in (15, 16, 17, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025):
            for op in ("argmax", "argmin", "square", "greater", "stack", "partition"):
                for layout in ("T", "step"):
                    yield "boundary", op, dtype, layout, (33, n), n // 2 if op == "partition" else 0


def values(shape, dtype, op, special=False, seed=123):
    # Dyadic fractions keep fixtures equal across architectures, including Decimal controls.
    rng = np.random.default_rng(seed)
    t = np.dtype(dict(char="uint16", decimal="float64").get(dtype, dtype))
    if special:
        info = np.finfo(t)
        return np.resize(np.array([0., -0., np.inf, -np.inf, np.nan, 1., -1., info.max,
                                   info.min, info.tiny, info.smallest_subnormal, -info.smallest_subnormal],
                                  dtype=t), shape)
    if t.kind == "b":
        return rng.integers(0, 2, shape, dtype=t)
    if t.kind in "iu":
        if op == "full-width":
            # Every 16-bit encoding, followed by repetitions, or random full-width values.
            if t.itemsize == 2:
                return np.arange(np.prod(shape)).astype(t).reshape(shape)
            return np.frombuffer(rng.bytes(int(np.prod(shape)) * t.itemsize), dtype=t).reshape(shape)
        if op == "angles":
            return rng.integers(-8 if t.kind == "i" else 0, 8, shape, dtype=t)
        if op == "bincount":
            return rng.integers(0, 257, shape, dtype=t)
        hi = 2 if op in ("arcsin", "arctan2", "prod") else 8
        return rng.integers(-hi+1 if t.kind == "i" else 0, hi, shape, dtype=t)
    x = rng.integers(-1000, 1001, shape) / 1024.
    if t.kind == "c":
        x = x + 1j * (rng.integers(-1000, 1001, shape) / 1024.)
    if op in ("log", "log10", "log2", "sqrt", "power", "reciprocal"):
        x = x + 1.
    elif op == "arccosh":
        x = x + 2.
    elif op == "prod":
        x = 1 + x / 128.
        if dtype == 'decimal':
            x = np.rint(x * 4096.) / 4096.
    return np.asarray(x, dtype=t)


def layout_pair(x, layout):
    """Return physical parent and logical view. Slices end at the last parent element."""
    if layout == "T":
        base = x.T.copy()
        return base, base.T
    if layout in ("step", "offset"):
        n = x.shape[-1]
        width = max(0, 2*n - 1) if layout == "step" else n + 1
        base = np.zeros((*x.shape[:-1], width), dtype=x.dtype)
        view = base[..., ::2] if layout == "step" else base[..., 1:]
        view[...] = x
        return base, view
    if layout in ("reverse", "outer-reverse"):
        axis = -1 if layout == "reverse" else 0
        base = np.flip(x, axis=axis).copy()
        return base, np.flip(base, axis=axis)
    if layout in ("row", "column", "scalar-broadcast"):
        part = x[:1] if layout == "row" else x[:, :1] if layout == "column" else x.flat[0]
        base = np.array(part, copy=True)
        return base, np.broadcast_to(base, x.shape)
    if layout == "unaligned":
        buffer = bytearray(b"\0" + x.tobytes())
        return buffer, np.frombuffer(buffer, dtype=x.dtype, offset=1).reshape(x.shape)
    base = x.copy(order="F" if layout == "F" else "C")
    if layout == "readonly":
        base.setflags(write=False)
    if layout == "align-off":
        base.setflags(align=False)
    return base, base


def prepare(case, path, generate=values):
    profile, op, dtype, layout, shape, k = case
    distribution = "angles" if profile in ("angles", "first-miss", "last-miss") else op
    if profile == "full-width":
        distribution = profile
    base, a = layout_pair(generate(shape, dtype, distribution, profile == "special"), layout)
    if profile in ("first-miss", "last-miss", "late-miss"):
        a[0 if profile == "first-miss" else -1] = np.iinfo(a.dtype).max
    (path / "a.bin").write_bytes(base if layout == "unaligned" else base.tobytes())
    b = None
    if op in ("arctan2", "lexsort", "digitize", "isin", "intersect1d", *PRODUCTS, *SURVEY_BINARY, *SURVEY_PRODUCTS):
        right = shape
        if op == "matvec":
            right = (shape[-1],)
        elif op == "vecmat":
            right = (shape[0],)
        elif op in ("matmul", "tensordot", "einsum"):
            right = (shape[-1], 23)
        elif op in ("digitize", "isin", "intersect1d"):
            right = (33,)
        elif profile == "broadcast":
            right = (shape[-1],) if k == 1 else (shape[0], 1)
        b = generate(right, dtype, distribution, seed=456).copy()
        if op == "digitize":
            b.sort()
        (path / "b.bin").write_bytes(b.tobytes())
    request = dict(Op=op, Dtype=CODES[dtype], Layout=layout, Shape=shape, K=k,
                   Parent=shape if layout == "unaligned" else base.shape,
                   Right=None if b is None else b.shape)
    fn = getattr(np.fft, op[4:]) if op.startswith("fft.") else a.flatten if op == "flatten" else getattr(np, op)
    if op in FREQUENCIES:
        call = lambda: fn(k)
    elif op == "flatten":
        call = fn
    elif op in ("lexsort", "stack", "concatenate"):
        call = lambda: fn((a, b))
    elif op == "vecmat":
        call = lambda: fn(b, a)
    elif op == "einsum":
        call = lambda: fn("ij,jk->ik", a, b)
    elif op in CREATION:
        t = a.dtype
        call = lambda: fn(k, dtype=t)
    elif op in VECTORS_IN + ["partition", "argpartition", "repeat", "tile"]:
        call = lambda: fn(a, k)
    elif op == "tensordot":
        call = lambda: fn(a, b, axes=1)
    elif b is not None:
        call = lambda: fn(a, b)
    else:
        call = lambda: fn(a)
    return request, a, b, call


def state(a, dtype):
    f = a.flags
    step = 2 if dtype == "decimal" else 1
    return dict(shape=list(a.shape), strides=[n*step for n in a.strides], dtype=CODES[dtype],
                flags=[f.c_contiguous, f.f_contiguous, f.owndata, f.writeable, f.aligned],
                hash=hashlib.sha256(a.tobytes()).hexdigest().upper())
