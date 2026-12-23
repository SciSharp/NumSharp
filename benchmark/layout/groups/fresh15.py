"""Post-partition survey. The IDs run independently of the discovery screen."""
from cases import CODES, LAYOUTS, MATH, VECTORS, layout_pair, np, prepare, values
from run import compare as standard_compare

GROUPS = {
    "Inverse hyperbolic": ("arcsinh", "arccosh", "arctanh"),
    "Inverse trig": ("arcsin", "arccos", "arctan", "arctan2"),
    "Circular trig": ("sin", "cos", "tan"),
    "Tensor products": ("matmul", "matvec", "vecmat", "einsum", "linalg.matrix_power",
                        "linalg.multi_dot", "tensordot"),
    "Unique": ("unique_values", "unique_counts"),
    "Sort": ("sort", "argsort", "sort_complex", "lexsort"),
    "Ranges and grids": ("indices", "meshgrid", "arange", "vander"),
    "Exponential": ("exp", "exp2", "expm1"),
    "Hyperbolic": ("sinh", "cosh", "tanh"),
    "Set algebra": ("intersect1d", "setdiff1d", "setxor1d", "union1d", "isin"),
    "Stack and join": ("stack", "dstack", "hstack", "vstack", "column_stack", "concatenate",
                       "append", "block", "c_", "r_", "stack-last", "join-last"),
    "Arithmetic": ("add", "subtract", "multiply", "divide", "floor_divide", "mod"),
    "Buffer conversion": ("array", "asarray_chkfinite", "ascontiguousarray", "asfortranarray",
                          "byteswap", "flatten", "require"),
    "Vector products": ("inner", "outer", "kron", "cross", "dot", "vecdot", "vdot"),
    "Logarithms": ("log", "log2", "log10", "log1p"),
}
GROUP = {op: g for g, ops in GROUPS.items() for op in ops}
SETS = GROUPS["Set algebra"] + GROUPS["Unique"]
JOINS = GROUPS["Stack and join"]
BINARY = GROUPS["Arithmetic"]
ORDER = GROUPS["Sort"] + SETS
TIERS = (1_000, 100_000, 10_000_000)


def view_shape(op):
    if op in ("vander", "meshgrid"):
        return (129,)
    if op in ("outer", "kron"):
        return (9, 17)
    if op == "cross":
        return (521, 3)
    if op in ("linalg.matrix_power", "linalg.multi_dot"):
        return (29, 29)
    if op in ("inner", "dot", "matmul", "tensordot", "einsum"):
        return (19, 31)
    if op in ORDER:
        return (7, 1031)
    return (17, 521)


def campaign():
    for op in GROUP:
        for dtype in CODES:
            if op in ("arange", "indices"):
                for n in (0, 1, 2, 3, 31, 32, 33, 127, 128, 129, 317):
                    yield "constructor", op, dtype, "C", (0,), n * n if op == "arange" else n
                continue
            shape = view_shape(op)
            for layout in VECTORS if len(shape) == 1 else LAYOUTS:
                if layout == "unaligned" and dtype == "decimal":
                    continue
                for k in ((0, 1) if op in ("meshgrid", "unique_counts") else (5 if op == "vander" else 0,)):
                    yield "view", op, dtype, layout, shape, k
            if op in BINARY + ("arctan2",):
                for layout in ("C", "step", "reverse", "F", "row", "column"):
                    for k in (1, 2):
                        yield "broadcast", op, dtype, layout, shape, k
            if op in ORDER:
                for n in (0, 1, 255, 256, 257, 511, 512, 513, 4097):
                    yield "boundary", op, dtype, "step", (n,), 0
                if dtype in ("float16", "float32", "float64", "complex128"):
                    yield "special", op, dtype, "reverse", (3, 1025), 0
                if dtype.startswith(("int", "uint")) or dtype == "char":
                    yield "full-width", op, dtype, "step", (3, 1031), 0
            if op in JOINS or op in GROUPS["Buffer conversion"]:
                for shape in ((0, 3), (1, 1), (2, 1, 33)):
                    yield "boundary", op, dtype, "C", shape, 0

    for op in ORDER:
        for dtype in (("int32", "float64") if op in SETS else ("int32", "int64", "float32", "float64")):
            for tier in TIERS:
                n = tier if op == "argsort" else min(tier, 1_000_000)
                yield "official", op, dtype, "C", (n,), tier
    for op in ("unique_values", "unique_counts", "sort", "argsort"):
        for dtype in ("int32", "int64", "uint32", "uint64", "float32", "float64"):
            for profile in ("random", "clustered", "late", "constant", "ascending", "descending"):
                yield profile, op, dtype, "C", (65537,), 0


    # Append these after the original IDs so prior measurements still
    # refer to exactly the same fixtures. The einsum equation is 2-D,
    # multi_dot requires matrices, and the constructors take no views.
    for op in GROUP:
        if op in ("arange", "indices", "meshgrid", "vander", "einsum", "linalg.multi_dot"):
            continue
        rows, cols = {
            "linalg.matrix_power": (9, 9), "cross": (37, 3),
            "outer": (3, 13), "inner": (3, 41), "kron": (3, 17),
        }.get(op, (7, 129))
        for dtype in CODES:
            for layout in ("step", "reverse", "column", "T"):
                # vecmat contracts its left vector with the penultimate
                # dimension. The shared fixture uses shape[0] for it.
                batch = rows if op == "vecmat" else 3
                shape = (batch, rows, cols) if layout != "T" else (batch, 2, rows, cols)
                yield "higher-rank", op, dtype, layout, shape, 0


    for dtype in CODES:
        for op in ("mod", "floor_divide", "multiply"):
            for layout in ("C", "offset", "step", "reverse"):
                for scalar in (0, 1, 2):
                    n = 65536 + 17 if dtype in ("int8", "uint8") else 4099
                    yield "division-edge", op, dtype, layout, (1 if scalar == 2 else n,), scalar


def division_fixture(case, path):
    _, op, dtype, layout, _, scalar = case
    physical = np.dtype(dict(char="uint16", decimal="float64").get(dtype, dtype))
    n = 65536 + 17 if dtype in ("int8", "uint8") else 4099
    rng = np.random.default_rng(61457)
    if dtype in ("int8", "uint8"):
        # Odd increment modulo 65536 visits every byte pair.
        ix = np.arange(n, dtype=np.uint32) * 40507
        x, b = ix.astype(physical), (ix >> 8).astype(physical)
    elif physical.kind in "iu":
        x, b = (row.copy() for row in np.frombuffer(
            rng.bytes(2 * n * physical.itemsize), physical).reshape(2, n))
        limits = np.iinfo(physical)
        x[-4:] = [limits.max, limits.min, limits.max, limits.min]
        b[-4:] = [0, limits.max if not limits.min else -1, 1, 3]
        x[:256] = np.arange(256)
        b[:256] = np.arange(256) % 7
        if physical.itemsize == 8:
            x[128:256] = (1 << 50) - np.arange(128, 0, -1)
            if physical.kind == "i":
                x[128:256:2] *= -1
                b[129:256:3] *= -1
    elif dtype == "decimal":
        x = rng.integers(-2048, 2048, n).astype(physical)
        b = rng.integers(1, 9, n).astype(physical)
    elif physical.kind == "f":
        b = rng.uniform(-7, 7, n).astype(physical)
        x = b * rng.integers(-256, 256, n).astype(physical)
        x[1::3] = np.nextafter(x[1::3], physical.type(np.inf))
        x[2::3] = np.nextafter(x[2::3], physical.type(-np.inf))
        cuts = np.array([-0., 0., -1., 1., -np.inf, np.inf, np.nan,
                         np.finfo(physical).max, np.finfo(physical).smallest_subnormal], dtype=physical)
        x[-81:] = np.repeat(cuts, 9)
        b[-81:] = np.tile(cuts, 9)
    else:
        x, b = values((n,), dtype, op), values((n,), dtype, op, seed=456)
    if scalar == 2:
        x = np.array([7], dtype=physical)
    if scalar == 1:
        b = np.array([.1 if physical.kind == "f" and dtype != "decimal" else 7], dtype=physical)
    base, a = layout_pair(x, layout)
    (path / "a.bin").write_bytes(base.tobytes())
    (path / "b.bin").write_bytes(b.tobytes())
    request = dict(Op=op, Dtype=CODES[dtype], Layout=layout, Shape=a.shape, K=0, Parent=base.shape, Right=b.shape)
    return request, a, b, lambda: getattr(np, op)(a, b)


def _ordered_data(case):
    profile, op, dtype, _, shape, _ = case
    stream = np.random.RandomState(42)
    if profile == "official" and op in SETS:
        high = max(2, shape[0] // 2)
        return [stream.randint(0, high, shape, dtype="int32").astype(dtype) for _ in range(2)]
    t = np.dtype(dtype)
    data = []
    for seed in (42, 43):
        stream = np.random.RandomState(seed)
        if t.kind == "f":
            a = (stream.random_sample(shape) * 100 - 50).astype(t)
        elif profile == "random":
            a = np.frombuffer(stream.bytes(t.itemsize * shape[0]), t).copy()
        else:
            a = stream.randint(-50 if t.kind == "i" else 0, 50, shape, dtype=t)
        if profile == "clustered":
            a = (a / 2**29 + 1).astype(t) if t.kind == "f" else a + t.type(70)
        if profile == "late":
            a = np.rint(a).astype(t) if t.kind == "f" else a
            a[-1] = -0. if t.kind == "f" else np.iinfo(t).max
        if profile == "constant":
            a.fill(1)
        if profile == "ascending":
            a.sort()
        if profile == "descending":
            a.sort()
            a = a[::-1].copy()
        data.append(a)
    return data


def fixture(case, path):
    profile, op, dtype, layout, shape, k = case
    if profile == "division-edge":
        return division_fixture(case, path)
    if op in MATH or op in ("matmul", "matvec", "vecmat", "einsum", "tensordot", "arange", "vander"):
        return prepare(case, path)

    pair = _ordered_data(case) if profile in ("official", "random", "clustered", "late", "constant",
                                              "ascending", "descending") else None
    key = "full-width" if profile == "full-width" else op
    x = pair[0] if pair else values(shape, dtype, key, profile == "special")
    base, a = layout_pair(x, layout)
    (path / "a.bin").write_bytes(base if layout == "unaligned" else base.tobytes())
    b = None
    if op in BINARY + JOINS + GROUPS["Set algebra"] + GROUPS["Vector products"] + ("lexsort", "meshgrid",
                                                                                   "linalg.multi_dot"):
        dims = shape
        if profile == "broadcast":
            dims = (shape[1],) if k == 1 else (shape[0], 1)
        elif op == "dot":
            dims = (shape[-1], 11)
        elif op == "kron":
            dims = (3, 4)
        elif op in GROUPS["Set algebra"] and not pair:
            dims = (257,)
        b = pair[1] if pair else values(dims, dtype, key, seed=456).copy()
        if op in ("mod", "divide", "floor_divide"):
            b[b == 0] = 1
        (path / "b.bin").write_bytes(b.tobytes())
    req = dict(Op=op, Dtype=CODES[dtype], Layout=layout, Shape=shape, K=k,
               Parent=shape if layout == "unaligned" else base.shape, Right=None if b is None else b.shape)
    if op == "lexsort" and profile == "official":
        req["Op"] = "lexsort-primary"
        call = lambda: np.lexsort((b, a))
    elif op in ("unique_counts", "meshgrid"):
        def call():
            result = np.unique_counts(a) if op == "unique_counts" else np.meshgrid(a, b)
            return result[1 if k == 1 else 0]
    elif op == "indices":
        call = lambda: np.indices((k, k), dtype=a.dtype)
    elif op == "linalg.multi_dot":
        call = lambda: np.linalg.multi_dot([a, b, a])
    elif op == "linalg.matrix_power":
        call = lambda: np.linalg.matrix_power(a, 3)
    elif op in ("byteswap", "flatten"):
        call = getattr(a, op)
    elif op == "require":
        call = lambda: np.require(a, requirements="C")
    elif op == "block":
        call = lambda: np.block([a, b])
    elif op in ("r_", "c_"):
        fn = getattr(np, op)
        call = lambda: fn[a, b]
    elif op in ("join-last", "stack-last"):
        fn = np.stack if op == "stack-last" else np.concatenate
        call = lambda: fn((a, b), axis=1)
    elif op in (*JOINS, "lexsort") and op != "append":
        fn = getattr(np, op)
        call = lambda: fn((a, b))
    else:
        fn = getattr(np, op)
        call = (lambda: fn(a, b)) if b is not None else (lambda: fn(a))
    return req, a, b, call


def compare(request, a, expected, actual):
    op = request["Op"]
    if op == "argsort":
        # NumSharp promises stable ties. The order of tied NumPy
        # quicksort indices is unspecified.
        if not np.array_equal(actual, np.argsort(a, kind="stable")):
            return "indices"
        return "exact" if actual.tobytes() == expected.tobytes() else "order"
    if op == "unique_values":
        if not np.array_equal(np.sort(expected), np.sort(actual), equal_nan=True):
            return "value"
        return "exact" if actual.tobytes() == expected.tobytes() else "order"
    if op in ("inner", "dot"):
        op = "matmul"
    return standard_compare(op, a, expected, actual, request["K"])
