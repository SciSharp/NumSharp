"""Deterministic SIMD audit fixtures. Use the pinned NumPy first for every call."""
from pathlib import Path
from typing import NamedTuple
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "groups"))
from cases import CODES, LAYOUTS, np, layout_pair, state

UNARY = "negative absolute fabs sqrt exp log sin cos tan exp2 expm1 log2 log10 log1p sinh cosh tanh arcsin arccos arctan arcsinh arccosh arctanh sign ceil floor round trunc reciprocal square cbrt deg2rad rad2deg invert logical_not positive isfinite isnan isinf isposinf isneginf signbit conjugate spacing bitwise_count rint real imag angle".split()
BINARY = "add subtract multiply divide remainder bitwise_and bitwise_or bitwise_xor power floor_divide fmod left_shift right_shift arctan2 maximum minimum fmax fmin logaddexp logaddexp2 nextafter copysign hypot heaviside gcd lcm".split()
COMPARE = "equal not_equal less less_equal greater greater_equal logical_and logical_or logical_xor isclose".split()
REDUCE = "sum prod max min argmax argmin mean cumsum cumprod all any std var nansum nanprod nanmin nanmax nanmean nanvar nanstd count_nonzero ptp".split()
OTHER = "copy clip where repeat tile sort argsort partition argpartition median quantile diff flip roll ravel matvec matmul dot tensordot vdot einsum fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 fftn ifftn rfftn irfftn ascontiguousarray asfortranarray zeros_like ones_like full_like cast byteswap isreal iscomplex fix take diag trace".split()
FLAT = [s + ".flat" for s in "sum prod min max mean all any count_nonzero argmax argmin".split()]
OUTER = [s + ".axis0" for s in "sum prod min max mean argmax argmin all any cumsum cumprod std var".split()]
OPS = UNARY + BINARY + COMPARE + REDUCE + OTHER + FLAT + OUTER
MATRIX = set("matvec matmul dot tensordot einsum diag trace take fft2 rfft2 ifft2 irfft2".split())
BOTH = set(BINARY + COMPARE + "where matvec matmul dot tensordot vdot einsum".split())
TYPES = dict(char="uint16", decimal="float64")
MORE = ("nanmedian nanquantile percentile nanpercentile nanargmin nanargmax packbits "
        "diagonal rot90 argwhere flatnonzero allclose array_equal copyto "
        "concatenate pad sinc i0 trapezoid sort_complex resize").split()
BOTH.update(("allclose", "array_equal", "concatenate"))


class Case(NamedTuple):
    profile: str
    op: str
    dtype: str
    layout: str
    shape: tuple
    rhs: str = ""
    mode: str = ""


def flat_arg_cases():
    """A separate ID space for the flat argmin/argmax screen. Keep the original audit IDs stable."""
    for dtype in CODES:
        itemsize = 16 if dtype == "decimal" else np.dtype(TYPES.get(dtype, dtype)).itemsize
        tile = 16384 // itemsize
        for op in ("argmax.flat", "argmin.flat"):
            for layout in LAYOUTS + ("unaligned-readonly", "step-reverse"):
                yield Case("grid", op, dtype, layout, (33, 257))
            for layout, shape in (("C", ()), ("C", (0, 33)), ("C", (1, 1)), ("permuted", (5, 7, 33)),
                                  ("step-reverse", (17, 65)), ("offset", (513, 1)), ("T", (17, 31)),
                                  ("permuted", (37, 3, 1)), ("permuted", (5, 7, 819))):
                yield Case("boundary", op, dtype, layout, shape)
            for n in (2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513,
                      tile - 1, tile, tile + 1, 2 * tile + 3):
                for layout in ("step", "reverse"):
                    yield Case("line", op, dtype, layout, (n,))
            for n in (2, 3, 7, 15, 31, 32, 33, 64, 127, 256, 4097):
                for layout in ("offset", "step", "reverse", "F"):
                    yield Case("rows", op, dtype, layout, (max(3, 8192 // n), n))
            for layout in ("C", "offset", "F", "step", "reverse", "row", "column", "scalar-broadcast"):
                yield Case("large", op, dtype, layout, (127, 513))
            for layout in ("offset", "step", "reverse", "column", "row"):
                yield Case("late", op, dtype, layout, (33, 257))
            if dtype in ("float16", "float32", "float64", "complex128"):
                for layout in LAYOUTS + ("step-reverse",):
                    yield Case("special", op, dtype, layout, (17, 129))

    # Append to preserve the original flat-arg IDs 0..3801. The common random
    # inputs alone do not exercise frequent changes of winner or long ties.
    for op in ("argmax.flat", "argmin.flat"):
        for dtype in ("int64", "uint64"):
            for layout in ("step", "reverse"):
                for n in (17, 18, 19, 33, 34, 65, 4099, 65537):
                    for mode in ("full-range", "increasing", "decreasing", "ties", "last"):
                        yield Case("edge64", op, dtype, layout, (n,), mode=mode)
        for layout in ("offset", "step", "reverse", "F"):
            for n in (2, 3, 7, 15, 31, 32, 33, 63, 64):
                for mode in ("increasing", "decreasing", "ties", "imaginary", "last-nan", "infinities"):
                    yield Case("edgecomplex", op, "complex128", layout, (8192 // n, n), mode=mode)

    for op in ("argmax.flat", "argmin.flat"):
        for dtype in ("int64", "uint64"):
            for layout in ("::-2", "::3", "::-3", "::7", "::-7"):
                for n in (17, 18, 4099, 65537):
                    for mode in ("full-range", "increasing", "decreasing", "small-range"):
                        yield Case("edge64", op, dtype, layout, (n,), mode=mode)

    # Keep prior IDs. The first panel starts at 4874, the stride-three extension at 5938.
    views = ("step-readonly", "step-align-off", "step-unaligned", "back-step", "step3",
             "both-reverse", "transpose-back", "padded", "outer-step", "step-reverse")
    for layouts, patterns in ((views, ("offset", "step", "reverse", "F")), (("back-step3",), ("step3",))):
        for dtype in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "char", "bool"):
            for op in ("argmax.flat", "argmin.flat"):
                for layout in layouts:
                    yield Case("matrix-view", op, dtype, layout, (257, 33))
                if dtype == "bool":
                    continue
                for layout in patterns:
                    for n in (15, 65):
                        for mode in ("full-range", "rising", "falling", "ties", "last", "peak"):
                            yield Case("matrix-values", op, dtype, layout, (8192 // n, n), mode=mode)

    # Append the flat argmin probes after ID 6173. Check the first/last
    # candidate, no representable minimum, ties and full-width random values.
    for dtype, layouts, shapes in (
        ("uint32", ("offset", "padded", "outer-step"),
         [(33, n) for n in (31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 1024, 1025)]),
        ("int8", ("F", "transpose-back"),
         [(r, 15) for r in (63, 64, 65, 95, 96, 97, 546)] +
         [(546, n) for n in (4, 7, 16, 31, 32, 33, 64, 65, 127, 257)])):
        for layout in layouts:
            for shape in shapes:
                for mode in ("first", "early", "last", "absent", "ties", "full-range"):
                    yield Case("matrix-min", "argmin.flat", dtype, layout, shape, mode=mode)

    # Append after ID 6593. Preserve the original transposed int32 case at 1232.
    shapes = ([(r, 257) for r in (15, 16, 17, 24, 31, 32, 33, 65)] +
              [(33, n) for n in (15, 16, 17, 31, 32, 33, 256, 513, 1024, 1025)])
    for layout in ("T", "transpose-back", "transpose-inner", "transpose-both", "transpose-padded"):
        for shape in shapes:
            for mode in ("full-range", "early", "last", "lowest", "cross-ties", "rising", "falling"):
                yield Case("matrix-max", "argmax.flat", "int32", layout, shape, mode=mode)


def arg_values(case):
    """Data-dependent controls for integer blocks and lexicographic comparisons."""
    dtype = np.dtype(TYPES.get(case.dtype, case.dtype))
    size = int(np.prod(case.shape))
    mode = case.mode
    if mode == "small-range":
        return values(case.shape, case.dtype, case.op)
    if mode == "full-range":
        bounds = np.iinfo(dtype)
        return np.random.default_rng(345).integers(bounds.min, bounds.max, case.shape, dtype=dtype, endpoint=True)
    if case.profile == "matrix-max" and mode not in ("rising", "falling"):
        data = np.full(case.shape, np.iinfo(dtype).min, dtype=dtype)
        if mode == "early":
            data[0, 1] = np.iinfo(dtype).max
        elif mode == "last":
            data[-1, -1] = np.iinfo(dtype).max
        elif mode == "cross-ties":
            data[1, -1] = data[2, 0] = data[-2, 1] = data[-3, -1] = 7
        elif mode != "lowest":
            raise ValueError(mode)
        return data
    if case.profile == "matrix-min":
        data = np.ones(case.shape, dtype=dtype)
        low = np.iinfo(dtype).min
        if mode == "first":
            data[0, 0] = low
        elif mode == "early":
            data[0, 1] = low
        elif mode == "last":
            data[-1, -1] = low
        elif mode == "ties":
            # Earlier logical row wins even when it is later in memory.
            data[2, -1] = data[3, 0] = data[-1, -1] = low
        elif mode != "absent":
            raise ValueError(mode)
        return data
    if mode in ("rising", "falling", "peak"):
        # Stay within even int8 and uint8. The peak has a deliberately poor final sample.
        data = (np.arange(size, dtype=np.int64) * 120 // size).astype(dtype)
        if mode == "falling" or (mode == "peak" and case.op == "argmin.flat"):
            data = 119 - data
        if mode == "peak":
            data[-1] = data[0]
        return data.reshape(case.shape)
    if mode in ("increasing", "decreasing"):
        data = np.arange(size, dtype=dtype)
        if dtype.kind == "u":
            data += np.uint64(1 << 63)
        elif dtype.kind == "i":
            data -= size // 2
        return (data if mode == "increasing" else data[::-1]).reshape(case.shape)
    data = np.ones(case.shape, dtype=dtype)
    if mode == "last":
        data.flat[-1] = 2 if case.op == "argmax.flat" else 0
    elif mode == "imaginary":
        data.imag.flat[:] = np.arange(size) % 97
    elif mode == "last-nan":
        data.flat[0] = 2 if case.op == "argmax.flat" else 0
        data.flat[-1] = complex(1, np.nan)
    elif mode == "infinities":
        data.imag.flat[::2] = np.inf
        data.imag.flat[1::2] = -np.inf
    elif mode != "ties":
        raise ValueError(mode)
    return data


def cases(flat_arg=False):
    if flat_arg:
        yield from flat_arg_cases()
        return
    for dtype in CODES:
        for op in OPS:
            for layout in LAYOUTS:
                yield Case("grid", op, dtype, layout, (33, 257))
    for dtype in CODES:
        for op in OPS:
            for layout, shape in (("C", ()), ("C", (0, 33)), ("C", (1, 1)), ("permuted", (5, 7, 33)),
                                  ("step-reverse", (17, 65))):
                if (len(shape) != 2 and op in MATRIX) or (not shape and op in ("take", "roll", "diff")):
                    continue
                yield Case("boundary", op, dtype, layout, shape)
        for op in ("add", "maximum", "negative"):
            for mode in ("out", "masked", "out-step", "alias", "overlap", "out-readonly"):
                for layout in ("C", "step", "row"):
                    if mode in ("alias", "overlap") and layout == "row":
                        continue
                    yield Case("destination", op, dtype, layout, (33, 257), mode=mode)
        for layout in ("C", "F", "step", "reverse", "row", "column"):
            yield Case("destination", "sum", dtype, layout, (33, 257), mode="keepdims")
        for op in ("add", "multiply", "equal", "arctan2", "maximum"):
            for layout in ("C", "step"):
                for mode in ("scalar", "row", "column", "outer"):
                    yield Case("rhs", op, dtype, layout, (33, 257), mode=mode)
        for other in CODES:
            for op in ("add", "equal", "multiply", "cast"):
                for layout in ("C", "step", "row"):
                    yield Case("mixed", op, dtype, layout, (17, 129), rhs=other)
        for size in (7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            for op in ("add", "absolute", "sum", "equal", "cast", "argmax"):
                yield Case("tail", op, dtype, "step" if size % 2 == 0 else "C", (7, size))
    for dtype in ("float16", "float32", "float64", "complex128"):
        for op in UNARY + BINARY + COMPARE + REDUCE + ["clip", "sort", "cast", "where", "matvec"]:
            for layout in ("C", "step", "reverse", "row"):
                yield Case("special", op, dtype, layout, (17, 129))
    for dtype in CODES:
        for op in ("sum", "prod", "min", "max", "argmin", "argmax", "add", "multiply", "equal", "absolute",
                   "cast", "exp", "sin", "cos", "tanh", "sinh", "arctan2", "log10", "isclose", "repeat", "sort"):
            yield Case("large", op, dtype, "C", (389, 257))
    for dtype in CODES:
        for op in ("add", "equal", "copy", "sum", "cast", "isfinite", "negative", "matvec"):
            yield Case("layout", op, dtype, "unaligned-readonly", (33, 257))
    for dtype in CODES:
        for op in MORE:
            for layout in LAYOUTS:
                yield Case("extra", op, dtype, layout, (33, 257))
        if dtype not in ("char", "decimal") and np.dtype(dtype).itemsize > 1:
            for op in ("copy", "add", "negative", "equal", "sum", "cast", "sin", "sort", "isfinite", "abs"):
                yield Case("layout", "absolute" if op == "abs" else op, dtype, "swapped", (33, 257))
        itemsize = 16 if dtype == "decimal" else np.dtype(TYPES.get(dtype, dtype)).itemsize
        for n in (2, 3, 4, 5, 7, 8, 9, 16, 17):
            for layout in ("C", "reverse", "step"):
                yield Case("slab", "repeat.rows", dtype, layout, (517, 16 // itemsize), mode=str(n))
                if itemsize == 16:
                    yield Case("slab", "repeat", dtype, layout, (3, 521), mode=str(n))
                    yield Case("slab", "repeat.last", dtype, layout, (3, 521), mode=str(n))


def values(shape, dtype, op, special=False, seed=123):
    t = np.dtype(TYPES.get(dtype, dtype))
    rng = np.random.default_rng(seed)
    signed = t.kind == "i"
    if special:
        info = np.finfo(t)
        v = [0., -0., 1., -1., np.inf, -np.inf, np.nan, info.tiny, -info.tiny,
             info.smallest_subnormal, -info.smallest_subnormal, info.max, info.min]
        a = np.resize(np.array(v, dtype=t), shape)
        if t.kind == "c":
            a.imag[...] = np.resize(v[::-1], shape)
        return a
    if t.kind == "b":
        return rng.integers(0, 2, shape, dtype=t)
    if op in ("prod", "cumprod", "nanprod"):
        if t.kind in "ui" or dtype == "decimal":
            return rng.choice([1, -1] if signed else [0, 1], size=shape).astype(t)
        return (1 + rng.integers(-2, 3, shape) / 128).astype(t)
    if t.kind in "ui":
        lo = -7 if signed else 0
        if op in ("arccosh", "log", "log2", "log10", "sqrt", "power", "reciprocal"):
            lo = 1
        if seed != 123 and op in ("heaviside", "left_shift", "right_shift", "divide", "floor_divide", "remainder", "fmod"):
            lo = 1
        return rng.integers(lo, 5 if op == "power" else 8, shape, dtype=t)
    data = rng.integers(-29, 30, shape) / 32
    if op in ("sqrt", "log", "log2", "log10", "reciprocal", "power", "arccosh"):
        data = data + (2 if op == "arccosh" else 1)
    if seed != 123 and op in ("divide", "remainder", "fmod", "floor_divide"):
        data = data + 1
    if t.kind == "c":
        data = data + 1j * (rng.integers(-24, 25, shape) / 32)
    return np.asarray(data, dtype=t)


def arrange(x, layout):
    if layout in ("step-readonly", "step-align-off", "step-unaligned"):
        base, view = layout_pair(x, "step")
        if layout == "step-unaligned":
            _, base = layout_pair(base, "unaligned")
            view = base[:, ::2]
        elif layout == "step-readonly":
            view.setflags(write=False)
        else:
            view.setflags(align=False)
        return base, view
    if layout in ("back-step", "step3", "back-step3", "padded", "outer-step"):
        rows, cols = x.shape
        if layout == "outer-step":
            base = np.zeros((2 * rows - 1, cols), dtype=x.dtype)
            view = base[::2, :]
        elif layout == "padded":
            base = np.zeros((rows, cols + 19), dtype=x.dtype)
            view = base[:, 19:]
        else:
            s = {"back-step": -2, "step3": 3, "back-step3": -3}[layout]
            base = np.zeros((rows, abs(s) * (cols - 1) + 1), dtype=x.dtype)
            view = base[:, ::s]
        view[:] = x
        return base, view
    if layout == "both-reverse":
        base = x[::-1, ::-1].copy()
        return base, base[::-1, ::-1]
    if layout == "transpose-back":
        base = x[::-1, :].T.copy()
        return base, base.T[::-1, :]
    if layout == "transpose-inner":
        base = x[:, ::-1].T.copy()
        return base, base.T[:, ::-1]
    if layout == "transpose-both":
        base = x[::-1, ::-1].T.copy()
        return base, base.T[::-1, ::-1]
    if layout == "transpose-padded":
        base = np.full((x.shape[1], x.shape[0] + 3), np.iinfo(x.dtype).max, dtype=x.dtype)
        base[:, 3:] = x.T
        return base, base[:, 3:].T
    if layout.startswith("::"):
        step = int(layout[2:])
        base = np.zeros(abs(step) * (x.size - 1) + 1, dtype=x.dtype)
        view = base[::step]
        view[:] = x
        return base, view
    if layout in ("swapped", "decoded"):
        base = x.byteswap()
        view = base.view(base.dtype.newbyteorder())
        return base, view if layout == "swapped" else view.astype(x.dtype)
    if layout == "permuted":
        base = x.transpose(2, 0, 1).copy()
        return base, base.transpose(1, 2, 0)
    if layout == "step-reverse":
        base = np.zeros((x.shape[0], 2 * x.shape[1]), dtype=x.dtype)
        view = base[::-1, 1::2]
        view[...] = x
        return base, view
    if layout == "unaligned-readonly":
        base, view = layout_pair(x, "unaligned")
        view.setflags(write=False)
        return base, view
    return layout_pair(x, layout)


def prepare(c, path, generate=values):
    profile, op, dtype, layout, shape, rhs, mode = c
    name = op.split(".")[0]
    other = rhs or dtype
    special = profile == "special"
    logical = shape
    actual = (shape[0], 1) if mode == "outer" else shape
    data = (arg_values(c) if profile in ("edge64", "edgecomplex", "matrix-values", "matrix-min", "matrix-max")
            else np.asarray(generate(actual, dtype, name, special)))
    if profile == "late":
        # Move the first decisive Boolean or the only extremum to the end of the unique input.
        data.fill(0 if name == "argmax" else 1)
        data[0 if layout == "row" else -1, 0 if layout == "column" else -1] = 1 if name == "argmax" else 0
    base, a = arrange(data, layout)
    odd = layout in ("unaligned", "unaligned-readonly")
    (path / "a.bin").write_bytes(base if odd else (b"\x00" if layout == "step-unaligned" else b"") + base.tobytes())
    b = None
    if op in BOTH:
        sizes = {"row": (shape[-1],) if shape else (), "column": (shape[0], 1) if shape else (),
                 "outer": (1, shape[-1]) if shape else (), "scalar": ()}
        right = sizes.get(mode, logical) if profile == "rhs" else shape
        if name == "matvec":
            right = (shape[-1],)
        if name in ("dot", "matmul", "tensordot"):
            right = (shape[-1], 9)
        b = values(right, other, name, special, 456).copy()
        (path / "b.bin").write_bytes(b.tobytes())
    dst = None
    mask = None
    if mode in ("out", "masked", "out-readonly", "limits-out"):
        dst = a.copy()
        if mode == "out-readonly":
            dst.setflags(write=False)
    if mode == "out-step":
        dst = np.zeros((shape[0], shape[1] * 2), dtype=a.dtype)[:, 1::2]
    if mode == "alias":
        dst = a
    if mode == "overlap":
        dst = a[..., ::-1]
    if op == "copyto":
        dst = np.empty(a.shape, dtype=a.dtype)
    if op == "where" or mode == "masked":
        mask = (np.arange(a.size) % 3 == 0).reshape(a.shape)
        (path / "mask.bin").write_bytes(mask.tobytes())
    target = (rhs or ("int32" if dtype == "float64" else "float64")) if op == "cast" else ""
    k = (shape[-1] // 2 if shape else 0) if name in ("partition", "argpartition") else 3
    if profile == "slab":
        k = int(mode)
    request = dict(Op=op, Dtype=CODES[dtype], Layout=layout, Shape=actual, K=k, Mode=mode,
                   Parent=actual if odd else base.shape, Right=None if b is None else b.shape,
                   Other=CODES[other], Cast=CODES.get(target))
    if op == "copyto":
        def call():
            np.copyto(dst, a)
            return dst
    elif op == "concatenate":
        call = lambda: np.concatenate((a, b))
    elif op == "resize":
        call = lambda: np.resize(a, (2, a.size))
    elif op == "pad":
        call = lambda: np.pad(a, 1)
    elif op in ("nanargmin", "nanargmax"):
        fn = getattr(np, op)
        call = lambda: fn(a, axis=-1)
    elif op in ("repeat.rows", "repeat.last"):
        ax = 0 if op == "repeat.rows" else -1
        call = lambda: np.repeat(a, k, axis=ax)
    elif op == "clip" and mode in ("limits", "limits-out"):
        call = (lambda: np.clip(a, -10.0, 10.0)) if dst is None else (lambda: np.clip(a, -10.0, 10.0, out=dst))
    elif op == "clip" and dst is not None:
        lo, hi = np.zeros(1, dtype=a.dtype), np.ones(1, dtype=a.dtype)
        call = (lambda: np.clip(a, lo, hi, out=dst, where=mask)) if mask is not None else (lambda: np.clip(a, lo, hi, out=dst))
    elif dst is not None:
        fn = getattr(np, name)
        if b is None:
            call = (lambda: fn(a, out=dst, where=mask)) if mask is not None else (lambda: fn(a, out=dst))
        else:
            call = (lambda: fn(a, b, out=dst, where=mask)) if mask is not None else (lambda: fn(a, b, out=dst))
    elif op in REDUCE + FLAT + OUTER:
        fn = getattr(np, name)
        axis = None if op in FLAT else 0 if op in OUTER else -1
        if mode == "keepdims":
            call = lambda: fn(a, axis=axis, keepdims=True)
        else:
            call = lambda: fn(a, axis=axis)
    elif op in ("repeat", "roll", "partition", "argpartition"):
        fn = getattr(np, op)
        call = (lambda: fn(a, k, axis=-1)) if op == "roll" else (lambda: fn(a, k))
    elif op == "cast":
        t = np.dtype(TYPES.get(target, target))
        call = lambda: a.astype(t)
    elif op == "clip":
        # Probe allocates native bounds even for a byte-swapped input view.
        lo = np.zeros(1, dtype=a.dtype.newbyteorder("="))
        hi = np.ones(1, dtype=a.dtype.newbyteorder("="))
        call = lambda: np.clip(a, lo, hi)
    elif op == "take":
        indices = np.array([0, -1, 1])
        call = lambda: np.take(a, indices, axis=-1)
    elif op in ("quantile", "nanquantile", "percentile", "nanpercentile"):
        q = np.array([50. if "percent" in op else .5])
        fn = getattr(np, op)
        call = lambda: fn(a, q, axis=-1)
    elif op == "tile":
        call = lambda: np.tile(a, (1, k))
    elif op == "where":
        call = lambda: np.where(mask, a, b)
    elif op == "einsum":
        call = lambda: np.einsum("ij,ij->i", a, b)
    elif op == "tensordot":
        call = lambda: np.tensordot(a, b, axes=1)
    elif op == "full_like":
        call = lambda: np.full_like(a, 1)
    elif op == "byteswap":
        call = lambda: a.byteswap()
    elif b is not None:
        fn = getattr(np, op)
        call = lambda: fn(a, b)
    else:
        fn = getattr(np.fft if "fft" in op else np, op)
        call = lambda: fn(a)
    return request, state(a, dtype), state(b, other) if b is not None else None, a, call
