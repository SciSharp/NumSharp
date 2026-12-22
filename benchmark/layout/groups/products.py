"""Reproduce the original tensor products and broadcast operands, then exercise view layouts."""
from cases import CODES, LAYOUTS, np, prepare, values

PRODUCTS = ("matmul", "einsum-vector", "matvec", "tensordot-vector", "vecmat",
            "linalg.matmul", "linalg.matrix_power", "linalg.multi_dot", "linalg.tensordot")
BROADCASTS = (("scalar", "add"), ("literal", "literal-multiply"), ("row", "add"),
              ("row", "multiply"), ("column", "add"), ("column", "multiply"), ("tensor", "add"))


def campaign():
    for dtype in ("int32", "float64"):
        for n in (1_000, 100_000, 10_000_000):
            side = int(n ** 0.5)
            for op in PRODUCTS:
                cap = 384 if op in ("matmul", "linalg.matmul", "matvec", "vecmat") else 128
                shape = (n,) if op.endswith("-vector") else (min(side, cap),) * 2
                yield "official", op, dtype, "C", shape, n
            for name, op in BROADCASTS:
                shape = (int(n ** (1/3)),) * 3 if name == "tensor" else (side, side)
                yield "official-" + name, op, dtype, "C", shape, n

    for dtype in CODES:
        for layout in LAYOUTS:
            if layout == "unaligned" and dtype == "decimal":
                continue
            yield "product", "matmul", dtype, layout, (35, 49), 37
            for op in ("add", "multiply"):
                for axis in (1, 2):
                    yield "broadcast", op, dtype, layout, (33, 257), axis
        for m, k, n in ((0, 8, 8), (8, 0, 8), (8, 8, 0), (1, 32, 32), (32, 32, 1), (7, 1, 17)):
            yield "edges", "matmul", dtype, "C", (m, k), n

    for dtype in ("int16", "uint16", "int32", "uint32", "char"):
        for n in (7, 8, 9, 15, 16, 17, 31, 32, 33, 95, 128, 129):
            for layout in ("C", "offset", "reverse", "unaligned", "step"):
                yield "full-width", "matmul", dtype, layout, (35, 67), n
    for dtype in ("float32", "float64"):
        for m, k, n in ((24, 128, 128), (31, 128, 128), (32, 128, 128), (64, 128, 64),
                        (64, 127, 64), (64, 96, 96), (64, 128, 96), (80, 80, 104),
                        (128, 128, 128), (128, 128, 127), (128, 128, 129), (128, 128, 136),
                        (128, 129, 128), (129, 128, 128), (128, 65, 128), (128, 64, 128)):
            for layout in ("C", "readonly", "unaligned", "reverse", "F"):
                yield "tile", "matmul", dtype, layout, (m, k), n
        for profile in ("special", "zeros", "extremes"):
            yield profile, "matmul", dtype, "C", (128, 128), 128
        for op in ("add", "multiply"):
            for layout in LAYOUTS:
                yield "special", op, dtype, layout, (21, 137), 1


def fixture(case, path):
    profile, op, dtype, layout, shape, k = case
    if profile == "broadcast":
        return prepare(case, path)
    if profile.startswith("official"):
        def random(dims, seed=42):
            rng = np.random.RandomState(seed)
            if dtype == "int32":
                return rng.randint(-50, 50, dims, dtype=dtype)
            return (rng.random_sample(dims) * 100 - 50).astype(dtype)

        a = random(shape)
        if op in ("einsum-vector", "tensordot-vector", "linalg.matrix_power", "literal-multiply"):
            b = None
        elif op in ("matvec", "vecmat") or profile == "official-row":
            b = random((shape[1],))
        elif profile == "official-scalar":
            b = np.array(42, dtype=dtype)
        elif profile == "official-column":
            b = random((shape[0], 1), 43)
        elif profile == "official-tensor":
            b = random(shape[1:], 43)
        else:
            b = random(shape, 43)
    else:
        source = "full-width" if profile == "full-width" else op
        a = values(shape, dtype, source, profile == "special")
        right = (shape[1], k) if op == "matmul" else (shape[1],)
        b = values(right, dtype, source, profile == "special", seed=456)
        if profile == "zeros":
            a[:, ::2] = -0.0
            a[:, 1::2] = 0.0
        elif profile == "extremes":
            a[0, 0] = np.finfo(dtype).max
            b[0, 0] = -2

    request, x, _, _ = prepare((profile, "square", dtype, layout, shape, k), path, lambda *args: a)
    request["Op"] = op
    if b is not None:
        b = b.copy(order="C")
        request["Right"] = b.shape
        (path / "b.bin").write_bytes(b.tobytes())
    if op == "einsum-vector":
        fn = lambda: np.einsum("i,i->", x, x)
    elif op == "tensordot-vector":
        fn = lambda: np.tensordot(x, x, axes=1)
    elif op == "vecmat":
        fn = lambda: np.vecmat(b, x)
    elif op == "linalg.matrix_power":
        fn = lambda: np.linalg.matrix_power(x, 3)
    elif op == "linalg.multi_dot":
        fn = lambda: np.linalg.multi_dot((x, b, x))
    elif op == "linalg.tensordot":
        fn = lambda: np.linalg.tensordot(x, b, axes=1)
    elif op == "linalg.matmul":
        fn = lambda: np.linalg.matmul(x, b)
    elif op == "literal-multiply":
        fn = lambda: x * 2.0
    else:
        fn = lambda: getattr(np, op)(x, b)
    return request, x, b, fn
