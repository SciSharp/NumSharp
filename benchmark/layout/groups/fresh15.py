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
            dims = (shape[1], 11)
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
