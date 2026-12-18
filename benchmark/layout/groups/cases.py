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


def cases():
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
        hi = 2 if op in ("arcsin", "arctan2", "prod") else 8
        return rng.integers(-hi+1 if t.kind == "i" else 0, hi, shape, dtype=t)
    x = rng.integers(-1000, 1001, shape) / 1024.
    if t.kind == "c":
        x = x + 1j * (rng.integers(-1000, 1001, shape) / 1024.)
    if op in ("log", "log10", "log2"):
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


def prepare(case, path):
    profile, op, dtype, layout, shape, k = case
    base, a = layout_pair(values(shape, dtype, op, profile == "special"), layout)
    (path / "a.bin").write_bytes(base if layout == "unaligned" else base.tobytes())
    b = None
    if op == "arctan2" or op in PRODUCTS:
        right = shape if op == "arctan2" else (shape[-1],) if op == "matvec" else (shape[-1], 23)
        b = values(right, dtype, op, seed=456).copy()
        (path / "b.bin").write_bytes(b.tobytes())
    request = dict(Op=op, Dtype=CODES[dtype], Layout=layout, Shape=shape, K=k,
                   Parent=shape if layout == "unaligned" else base.shape,
                   Right=None if b is None else b.shape)
    fn = getattr(np.fft, op[4:]) if op in FFT else getattr(np, op)
    if op in CREATION:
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
