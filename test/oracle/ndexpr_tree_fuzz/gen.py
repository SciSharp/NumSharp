"""
gen.py - random NDExpr trees with NumPy's unfused answers (the np.evaluate contract).

The committed evaluate tier (gen_oracle.gen_evaluate) enumerates fixed templates. This generator draws RANDOM trees in
the same prefix grammar (gen_oracle._ev_eval), over random operands in random layouts, with random keywords, and
records what the pinned NumPy answers for the unfused statement sequence. replay.cs runs each case through np.evaluate
on several internal routes; triage.py sorts the differences.

Usage:
    python gen.py <seed> <count> <out.jsonl> [std|big]

A fixed seed on the same host gives an identical file. One JSON object per line:
    id, expr, operands[...]                       the tree and its operands (layout_catalog.describe descriptors)
    reduce {kind, axis, keepdims, ddof?, weights?} a root reduction over the tree ("average": a second tree, weights)
    out {descriptor, aliasOf?}, where, dtype, order, casting   the call's keywords
    expected {dtype, shape, buffer} | error {type, text}       NumPy's answer
    out_base   the out operand's whole base buffer after the call (a write outside the view shows here)
    cmp_mask   where= without out=: only the selected elements are defined
    np_flags   the layout of NumPy's fresh result (a computed, keyword-free tree only)

Value classes that are host-defined in NumPy are never drawn: a float -> integer cast outside the target's range
(finite_in_range). The grammar's known asymmetries are avoided rather than reported: a combinator takes at most one
literal argument, because the oracle's lambdas combine two literals with Python operators (weak) where the C# tree has
ufunc nodes (strong).
"""
import json
import os
import random
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
from layout_catalog import describe, _FLOAT_POOL, _INT_POOL  # noqa: E402
import gen_oracle as G  # noqa: E402
import numpy_pin  # noqa: E402

warnings.simplefilter("ignore")
np.seterr(all="ignore")

DTYPES = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
          "float16", "float32", "float64", "complex128"]
SUPPORTED = set(DTYPES)

UNARY = sorted(G._EV_UNARY.keys())
BINARY = sorted(G._EV_BINARY.keys())
COMB = sorted(G._EV_COMBINATOR.keys())
# The argument count of each combinator; -1 marks the variadic ones (switch, mux, bucketize).
COMB_ARITY = {
    "if": 3, "ifnot": 3, "when": 2, "unless": 2, "clampmin": 2, "clampmax": 2, "saturate": 1, "nanto": 2,
    "coalesce": 2, "relu": 1, "leakyrelu": 2, "elu": 2, "sigmoid": 1, "swish": 1, "softplus": 1, "gelu": 1,
    "hardsigmoid": 1, "step": 1, "nand": 2, "nor": 2, "xnor": 2, "implies": 2, "majority3": 3,
    "ispositive": 1, "isnegative": 1, "isinteger": 1, "isclose": 4, "samesign": 2, "between": 3, "cmp": 2,
    "steptoward": 3, "maxmagnitude": 2, "median3": 3, "threshold": 3, "lerp": 3,
    "switch": -1, "mux": -1, "bucketize": -1,
}
REDUCE = ["sum", "prod", "min", "max", "mean", "any", "all", "count_nonzero", "nansum", "nanprod", "ptp",
          "nanmin", "nanmax", "argmax", "argmin", "nanmean", "var", "std"]

LIT_INTS = [0, 1, 2, 3, -1, -2, 7, 127, 128, 255, 256, -128, -129, 32767, 65535, 65536, 2147483647, 2147483648,
            -2147483649, 4294967296, 9223372036854775807, -9223372036854775808]
LIT_FLOATS = ["0.5", "-0.5", "2.0", "0.0", "-0.0", "1.5", "nan", "inf", "-inf", "1e300", "1e-320", "3.0", "0.1",
              "-1.0", "1.0", "255.5", "65536.25", "1e39", "16777217.0"]


class Sub:
    """A generated subtree: its text in the corpus grammar, NumPy's value of it, and whether it holds no operand."""

    __slots__ = ("s", "v", "lit")

    def __init__(self, s, v, lit):
        """
        Args:
            s: The subtree in the prefix grammar.
            v: NumPy's value of the unfused statements (an array, a NumPy scalar or a Python scalar).
            lit: True when the subtree reads no operand (literals only).
        """
        self.s, self.v, self.lit = s, v, lit


def values(rng, n, dt, vclass):
    """
    Draw n values of one dtype.

    Args:
        rng: The case's random.Random.
        n: How many elements.
        dt: The dtype (name or np.dtype).
        vclass: "edge" (NaN, infinities, the dtype's extremes), "small" (near zero), "pos" (positive, for log / sqrt
            domains) or "rand" (wide magnitudes).

    Returns:
        A 1-D array of n elements of dtype dt.
    """
    dt = np.dtype(dt)
    if n == 0:
        return np.empty(0, dtype=dt)
    if dt.kind == "b":
        return np.array([rng.random() < 0.5 for _ in range(n)], dtype=dt)
    if vclass == "edge":
        if dt.kind == "f":
            pool = np.array(_FLOAT_POOL, dtype=np.float64).astype(dt)
        elif dt.kind == "c":
            fp = np.array(_FLOAT_POOL, dtype=np.float64)
            pool = (fp + 1j * np.roll(fp, 1)).astype(dt)
        else:
            info = np.iinfo(dt)
            ints = _INT_POOL + [info.min, info.max, info.max - 1, info.min + 1]
            # wrap through uint64 so every pool value lands in the dtype (two's complement), whatever its sign
            pool = np.array([int(x) & ((1 << (8 * dt.itemsize)) - 1) for x in ints], dtype=np.uint64).astype(dt)
        return pool[[rng.randrange(len(pool)) for _ in range(n)]].astype(dt)
    if vclass == "small":
        if dt.kind in "iu":
            return np.array([rng.randint(0 if dt.kind == "u" else -3, 5) for _ in range(n)], dtype=dt)
        if dt.kind == "f":
            return np.array([rng.randint(-8, 8) / 4.0 for _ in range(n)], dtype=dt)
        return np.array([complex(rng.randint(-4, 4) / 2.0, rng.randint(-4, 4) / 2.0) for _ in range(n)], dtype=dt)
    if vclass == "pos":
        if dt.kind in "iu":
            return np.array([rng.randint(1, 6) for _ in range(n)], dtype=dt)
        if dt.kind == "f":
            return np.array([rng.choice([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5]) for _ in range(n)], dtype=dt)
        return np.array([complex(rng.choice([0.5, 1.0, 2.0]), rng.choice([0.5, 1.0, 2.0])) for _ in range(n)], dtype=dt)
    if dt.kind in "iu":
        info = np.iinfo(dt)
        return np.array([rng.randint(int(info.min), int(info.max)) for _ in range(n)], dtype=dt)
    if dt.kind == "f":
        return np.array([rng.gauss(0, 1) * 10 ** rng.randint(-3, 4) for _ in range(n)], dtype=dt)
    return np.array([complex(rng.gauss(0, 1) * 10 ** rng.randint(-2, 3), rng.gauss(0, 1) * 10 ** rng.randint(-2, 3))
                     for _ in range(n)], dtype=dt)


def mk_view(rng, shape, dt, vclass, writeable=False, plain=False):
    """
    Build a fresh C-contiguous base and a view of it with the wanted shape, in a random layout.

    The layouts: contiguous, strided, reversed, offset, transposed, F-ordered, broadcast (stride 0, read-only), a
    combination, and "tail" (a view entered past the base's start that ENDS at its last element, so an over-read
    leaves the buffer).

    Args:
        rng: The case's random.Random.
        shape: The view's shape.
        dt: The dtype name.
        vclass: The value class (see values).
        writeable: True for an out= operand: no broadcast layout.
        plain: True to force the contiguous layout.

    Returns:
        (base, view, kind): the base array, the view of it, and the layout's name.
    """
    shape = tuple(int(d) for d in shape)
    nd = len(shape)
    if nd == 0:
        base = np.array(values(rng, 1, dt, vclass)[0], dtype=dt)
        return base, base, "0d"
    if 0 in shape:
        base = np.empty(shape, dtype=dt)
        return base, base, "empty"
    kinds = ["contig", "strided", "reversed", "offset", "transposed", "fcontig", "broadcast", "combo", "tail"]
    weights = [26, 12, 8, 10, 10, 8, 0 if writeable else 10, 12, 8]
    kind = "contig" if plain else rng.choices(kinds, weights=weights)[0]
    perm = list(range(nd))
    steps = [1] * nd
    lo = [0] * nd
    hi = [0] * nd
    bc = [False] * nd
    if kind in ("transposed", "combo") and nd >= 2:
        rng.shuffle(perm)
    if kind == "fcontig" and nd >= 2:
        perm = perm[::-1]
    if kind in ("strided", "combo"):
        for i in range(nd):
            steps[i] = rng.choice([1, 2, 3])
        if kind == "strided" and all(s == 1 for s in steps):
            steps[rng.randrange(nd)] = 2
    if kind in ("reversed", "combo"):
        flipped = False
        for i in range(nd):
            if rng.random() < 0.5:
                steps[i] = -steps[i]
                flipped = True
        if kind == "reversed" and not flipped:
            steps[rng.randrange(nd)] *= -1
    if kind in ("offset", "combo"):
        for i in range(nd):
            lo[i] = rng.choice([0, 1, 2])
            hi[i] = rng.choice([0, 0, 1])
    if kind == "tail":
        for i in range(nd):
            lo[i] = rng.choice([1, 2, 3])
            steps[i] = rng.choice([1, 1, 2])
    if kind == "broadcast" or (kind == "combo" and not writeable and rng.random() < 0.3):
        for i in range(nd):
            bc[i] = rng.random() < 0.5
        if kind == "broadcast" and not any(bc):
            bc[rng.randrange(nd)] = True
    # the base's extent along each VIEW axis: one element for a broadcast axis, else the stepped span plus padding
    ext = [1 if bc[i] else lo[i] + (shape[i] - 1) * abs(steps[i]) + 1 + hi[i] for i in range(nd)]
    bshape = [0] * nd
    for i in range(nd):
        bshape[perm[i]] = ext[i]
    n = 1
    for d in bshape:
        n *= d
    base = np.ascontiguousarray(values(rng, n, dt, vclass).reshape(bshape))
    v = base.transpose(perm)
    sl = []
    for i in range(nd):
        if bc[i]:
            sl.append(slice(None))
            continue
        s = steps[i]
        if s > 0:
            sl.append(slice(lo[i], lo[i] + (shape[i] - 1) * s + 1, s))
        else:
            start = lo[i] + (shape[i] - 1) * (-s)
            stop = lo[i] - 1
            sl.append(slice(start, stop if stop >= 0 else None, s))
    v = v[tuple(sl)]
    if any(bc):
        v = np.broadcast_to(v, shape)
    assert v.shape == shape, (v.shape, shape, kind)
    return base, v, kind


def pick_shape(rng, profile):
    """
    Draw the broadcast shape of a case.

    Args:
        rng: The case's random.Random.
        profile: "std" (0-d to 3-D, extents around the vector widths, some empty) or "big" (extents across the
            pairwise-sum and scratch-block boundaries, for the streamed reductions).

    Returns:
        The shape tuple.
    """
    if profile == "big":
        nd = rng.choices([1, 2, 3], weights=[50, 35, 15])[0]
        if nd == 1:
            return (rng.choice([127, 128, 129, 255, 257, 1000, 1023, 1025, 2049, 4097, 9000]),)
        if nd == 2:
            return (rng.choice([3, 8, 17, 33, 64]), rng.choice([3, 9, 33, 65, 130, 257]))
        return (rng.choice([2, 3, 5]), rng.choice([3, 8, 17]), rng.choice([7, 16, 33, 65]))
    r = rng.random()
    if r < 0.04:
        return ()
    if r < 0.08:
        return rng.choice([(0,), (0, 3), (2, 0), (3, 0, 2), (1, 0)])
    nd = rng.choices([1, 2, 3], weights=[45, 35, 20])[0]
    if nd == 1:
        return (rng.choice([1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 129]),)
    pool = [1, 2, 3, 4, 5, 8, 9, 17]
    return tuple(rng.choice(pool) for _ in range(nd))


def sub_shape(rng, bshape):
    """
    Draw a shape that broadcasts TO bshape: leading axes dropped, axes collapsed to 1, or 0-d.

    Args:
        rng: The case's random.Random.
        bshape: The case's broadcast shape.

    Returns:
        The operand's shape tuple.
    """
    s = list(bshape)
    r = rng.random()
    if r < 0.12:
        return ()
    if r < 0.30 and len(s) > 1:
        s = s[rng.randint(1, len(s) - 1):]
    return tuple(1 if (d != 0 and rng.random() < 0.12) else d for d in s)


def literal(rng):
    """
    Draw a literal leaf: a weak Python int, float, bool or complex, or a strong np.float16.

    Args:
        rng: The case's random.Random.

    Returns:
        The literal as a Sub.
    """
    r = rng.random()
    if r < 0.45:
        v = rng.choice(LIT_INTS)
        return Sub(f"li:{v}", v, True)
    if r < 0.50:
        v = rng.choice([9223372036854775808, 18446744073709551615, 12297829382473034410])
        return Sub(f"lu:{v}", v, True)
    if r < 0.85:
        t = rng.choice(LIT_FLOATS)
        return Sub(f"lf:{t}", float(t), True)
    if r < 0.92:
        b = rng.choice([0, 1])
        return Sub(f"lb:{b}", bool(b), True)
    if r < 0.96:
        re_, im_ = rng.choice(["0.5", "2.0", "-1.0", "0.0"]), rng.choice(["0.5", "1.0", "-2.0", "0.0"])
        return Sub(f"lc:{re_};{im_}", complex(float(re_), float(im_)), True)
    t = rng.choice(["0.5", "2.0", "-1.5", "nan", "inf", "100.0"])
    return Sub(f"lh:{t}", np.float16(float(t)), True)


def ok_value(v):
    """
    Whether NumPy's value has a dtype NumSharp has (complex64, for one, has none).

    Args:
        v: A NumPy or Python value.

    Returns:
        True when the value's dtype is one of the 13 the corpus carries.
    """
    return np.asarray(v).dtype.name in SUPPORTED


def finite_in_range(a, target):
    """
    Whether casting a to target is defined: a float or complex -> integer cast is C undefined behaviour for NaN,
    an infinity or a value outside the target's range, so NumPy's answer there is the host's and not a contract.

    Args:
        a: The value to cast.
        target: The target dtype name.

    Returns:
        True when the cast has one answer on every host.
    """
    a = np.asarray(a)
    t = np.dtype(target)
    if t.kind not in "iu" or a.dtype.kind not in "fc" or a.size == 0:
        return True
    re_ = np.real(a).astype(np.float64)
    if not np.all(np.isfinite(re_)):
        return False
    info = np.iinfo(t)
    # a strict interior: the truncated value never sits on the boundary's rounding
    return bool(np.all(re_ > float(info.min) + 1) and np.all(re_ < float(info.max) - 1025))


def round_in_range(a, decimals):
    """Return NumPy's rounded array, or None if the final integer cast is host-dependent."""
    if decimals < 0 and a.dtype.kind in "iu":
        # PyArray_Round divides, rounds and multiplies in float64, then casts back.
        # Check the range before that last conversion, which can vary even by SIMD width.
        rounded = np.round(a.astype(np.float64), decimals)
        info = np.iinfo(a.dtype)
        # The exclusive upper bound, unlike uint64.max, is exact in float64.
        if np.any(rounded < float(info.min)) or np.any(rounded >= float(int(info.max) + 1)):
            return None
    return np.round(a, decimals)


class TreeGen:
    """Builds random trees bottom-up over one case's operands, asking NumPy for every node's value as it goes."""

    def __init__(self, rng, views):
        """
        Args:
            rng: The case's random.Random.
            views: The case's operand views, addressed as in0, in1, ... by the grammar.
        """
        self.rng = rng
        self.views = views
        self.used = set()

    def leaf(self, allow_lit=True):
        """
        Draw a leaf.

        Args:
            allow_lit: False where the grammar needs an operand (a combinator's non-literal arguments, a root).

        Returns:
            An operand leaf, or a literal.
        """
        if allow_lit and self.rng.random() < 0.22:
            return literal(self.rng)
        k = self.rng.randrange(len(self.views))
        self.used.add(k)
        return Sub(f"in{k}", self.views[k], False)

    def gen(self, depth, allow_lit=True):
        """
        Draw a subtree of at most the given depth.

        A node NumPy refuses (no loop for the drawn children, an unsupported result dtype) is redrawn; after eight
        refusals the subtree is a leaf.

        Args:
            depth: The remaining depth.
            allow_lit: Passed to the leaves this call may return directly.

        Returns:
            The subtree.
        """
        rng = self.rng
        if depth <= 0 or rng.random() < 0.18:
            return self.leaf(allow_lit)
        for _ in range(8):
            kind = rng.choices(["unary", "binary", "where", "cast", "round", "comb", "clip"],
                               weights=[26, 40, 8, 6, 3, 14, 3])[0]
            try:
                node = self.node(kind, depth)
            except Exception:  # NumPy refused this node for these children: draw another
                continue
            if node is None or not ok_value(node.v):
                continue
            return node
        return self.leaf(allow_lit)

    def node(self, kind, depth):
        """
        Draw one node of a kind over fresh children.

        Args:
            kind: "unary", "binary", "where", "cast", "round", "clip" or "comb".
            depth: The node's depth; the children get depth - 1.

        Returns:
            The node, or None when the drawn children do not fit the kind.

        Raises:
            Exception: Whatever NumPy raises for the node (the caller redraws).
        """
        rng = self.rng
        if kind == "unary":
            name = rng.choice(UNARY)
            c = self.gen(depth - 1)
            return Sub(f"{name}({c.s})", G._EV_UNARY[name](c.v), c.lit)
        if kind == "binary":
            name = rng.choice(BINARY)
            a = self.gen(depth - 1)
            b = self.gen(depth - 1)
            return Sub(f"{name}({a.s},{b.s})", G._EV_BINARY[name](a.v, b.v), a.lit and b.lit)
        if kind == "where":
            c = self.gen(depth - 1)
            a = self.gen(depth - 1)
            b = self.gen(depth - 1)
            return Sub(f"where({c.s},{a.s},{b.s})", np.where(c.v, a.v, b.v), c.lit and a.lit and b.lit)
        if kind == "cast":
            c = self.gen(depth - 1)
            for _ in range(6):
                t = rng.choice(DTYPES)
                if finite_in_range(c.v, t):
                    return Sub(f"cast_{t}({c.s})", np.asarray(c.v).astype(np.dtype(t)), c.lit)
            return None
        if kind == "round":
            c = self.gen(depth - 1)
            d = rng.choice([1, 2, -1, -2, 3, 0])
            tok = f"round_m{-d}" if d < 0 else f"round_{d}"
            result = round_in_range(np.asarray(c.v), d)
            return None if result is None else Sub(f"{tok}({c.s})", result, c.lit)
        if kind == "clip":
            x = self.gen(depth - 1, allow_lit=False)
            lo = self.gen(depth - 1)
            hi = self.gen(depth - 1)
            if x.lit:
                return None
            return Sub(f"clip({x.s},{lo.s},{hi.s})", np.clip(x.v, lo.v, hi.v), False)
        # A combinator: at most ONE literal argument and none for a one-argument one. The oracle's lambdas join two
        # literals with Python operators (which keep them weak) where the C# tree has ufunc nodes (strong).
        name = rng.choice(COMB)
        ar = COMB_ARITY[name]
        if ar == -1:
            ar = 1 + 2 * rng.randint(1, 3) if name == "switch" else 1 + rng.randint(1, 3)
        lit_slot = rng.randrange(ar) if (ar >= 2 and rng.random() < 0.4) else -1
        args = []
        for i in range(ar):
            if i == lit_slot:
                args.append(literal(rng))
            else:
                c = self.gen(depth - 1, allow_lit=False)
                if c.lit:
                    return None
                args.append(c)
        v = G._EV_COMBINATOR[name](*[a.v for a in args])
        return Sub(f"{name}({','.join(a.s for a in args)})", v, False)


def arr_expected(r):
    """
    Serialize NumPy's result.

    Args:
        r: The result (an array or a scalar).

    Returns:
        {dtype, shape, buffer}: the dtype name, the shape and the C-ordered bytes in hex.
    """
    r = np.asarray(r)
    return {"dtype": r.dtype.name, "shape": [int(d) for d in r.shape],
            "buffer": np.ascontiguousarray(r).tobytes().hex()}


def exc(e):
    """
    Serialize NumPy's exception.

    Args:
        e: The exception.

    Returns:
        {type, text}: the Python class name and str(e).
    """
    return {"type": type(e).__name__, "text": str(e)}


def reduce_into(values, reduction, natural, out):
    """Repeat the reduction with out. Only functions without that keyword copy their natural result."""
    kind = reduction["kind"]
    if kind in ("average", "count_nonzero"):
        np.copyto(out, natural, casting="same_kind")
        return
    # In particular, _mean sums into out before dividing in place. With float16 out
    # this rounds the sum before the division.
    kwargs = {"ddof": reduction["ddof"]} if "ddof" in reduction else {}
    getattr(np, kind)(values, axis=reduction["axis"], keepdims=reduction["keepdims"], out=out, **kwargs)


def gen_case(rng, cid, profile):
    """
    Draw one case: operands, a tree, one feature (a root reduction, out=, where=, dtype=, order= or none) and NumPy's
    answer.

    Args:
        rng: The file's random.Random.
        cid: The case id.
        profile: The shape profile (see pick_shape).

    Returns:
        The case dict, or None when the draw produced nothing usable (the caller draws again).
    """
    bshape = pick_shape(rng, profile)
    nops = rng.choices([1, 2, 3, 4], weights=[25, 40, 25, 10])[0]
    mode = rng.random()
    if mode < 0.30:
        dts = [rng.choice(DTYPES)] * nops
    elif mode < 0.70:
        two = [rng.choice(DTYPES), rng.choice(DTYPES)]
        dts = [rng.choice(two) for _ in range(nops)]
    else:
        dts = [rng.choice(DTYPES) for _ in range(nops)]
    vclass = rng.choices(["edge", "small", "pos", "rand"], weights=[30, 30, 20, 20])[0]
    bases, views, kinds = [], [], []
    for k in range(nops):
        shp = bshape if k == 0 and rng.random() < 0.7 else sub_shape(rng, bshape)
        b, v, kind = mk_view(rng, shp, dts[k], vclass)
        bases.append(b)
        views.append(v)
        kinds.append(kind)
    case = {"id": cid, "vclass": vclass, "kinds": kinds}
    descs = [describe(b, v) for b, v in zip(bases, views)]

    depth = rng.choices([1, 2, 3, 4], weights=[25, 40, 25, 10])[0]
    tg = TreeGen(rng, views)
    root = None
    for _ in range(10):
        root = tg.gen(depth, allow_lit=False)
        if not root.lit and ok_value(root.v):
            break
        root = None
    if root is None:
        return None

    # A root NumPy refuses, kept on purpose now and then: the error-parity probe.
    if rng.random() < 0.03:
        name = rng.choice(BINARY + UNARY)
        s = None
        try:
            if name in G._EV_UNARY:
                s = f"{name}({root.s})"
                v = G._EV_UNARY[name](root.v)
            else:
                other = tg.leaf()
                s = f"{name}({root.s},{other.s})"
                v = G._EV_BINARY[name](root.v, other.v)
            if ok_value(v):
                root = Sub(s, v, False)
        except Exception as e:
            case["expr"] = s
            case["operands"] = descs
            case["error"] = exc(e)
            return case

    case["expr"] = root.s
    computed = "(" in root.s
    r = root.v
    feature = rng.random()
    try:
        if feature < 0.30:
            kind = rng.choice(REDUCE + ["average"])
            rnd = np.ndim(r)
            axis = None
            if rnd > 0 and rng.random() < 0.6:
                axis = rng.randrange(rnd)
                if rng.random() < 0.3:
                    axis -= rnd
            keepdims = rng.random() < 0.35
            red = {"kind": kind, "axis": axis, "keepdims": keepdims}
            case["reduce"] = red                 # before the reduction runs: a NumPy refusal belongs to it
            if kind in ("var", "std"):
                red["ddof"] = rng.choice([0, 0, 1, 2])
                rr = G._EV_REDUCE[kind](r, axis, keepdims, red["ddof"])
            elif kind == "average":
                rs = np.shape(r)
                wroot = None
                for _ in range(20):
                    wroot = tg.gen(rng.choice([0, 1, 2]), allow_lit=False)
                    # np.average takes weights of the values' shape, or 1-D ones along the axis, and refuses the rest. Trees over
                    # random operands rarely fit, so one that does not is kept only now and then, as an error case.
                    fits = np.shape(wroot.v) == rs or (axis is not None and np.shape(wroot.v) == (rs[axis],))
                    if not wroot.lit and ok_value(wroot.v) and (fits or rng.random() < 0.05):
                        break
                    wroot = None
                if wroot is None:
                    return None
                red["weights"] = wroot.s
                rr = np.average(np.asarray(r), axis=axis, weights=np.asarray(wroot.v), keepdims=keepdims)
            else:
                rr = G._EV_REDUCE[kind](r, axis, keepdims)
            if not ok_value(rr):
                return None
            r = rr
            if rng.random() < 0.15:
                ob, ov, _ = mk_view(rng, np.shape(r), np.asarray(r).dtype.name, "small", writeable=True)
                case["out"] = describe(ob, ov)
                reduce_into(root.v, red, rr, ov)
                case["out_base"] = ob.tobytes().hex()
                r = ov
        elif feature < 0.52:
            rdt = np.asarray(r).dtype
            rshape = np.shape(r)
            oshape = rshape
            if rng.random() < 0.08:
                oshape = (rng.choice([1, 2, 3]),) + tuple(rshape)
            pick = rng.random()
            casting = None
            if pick < 0.55:
                odt = rdt.name
            elif pick < 0.85:
                odt = rng.choice([d for d in DTYPES if np.can_cast(rdt, np.dtype(d), "same_kind")])
            else:
                odt = rng.choice(DTYPES)
                casting = rng.choice([None, "unsafe", "safe", "same_kind", "equiv", "no"])
            if casting == "unsafe" and not finite_in_range(r, odt):
                odt = rdt.name
            alias = None
            if rng.random() < 0.30 and oshape == rshape:
                # out= IS one of the tree's operands: the in-place call
                cands = [k for k in tg.used if views[k].dtype.name == odt and views[k].flags.writeable
                         and views[k].shape == rshape]
                if cands:
                    alias = rng.choice(cands)
            if alias is not None:
                ob, ov = bases[alias], views[alias]
                od = describe(ob, ov)
                od["aliasOf"] = alias
            else:
                ob, ov, _ = mk_view(rng, oshape, odt, "small", writeable=True)
                od = describe(ob, ov)
            case["out"] = od
            if casting is not None:
                case["casting"] = casting
            mask = None
            if rng.random() < 0.30:
                mshape = sub_shape(rng, oshape) if rng.random() < 0.7 else oshape
                mb, mv, _ = mk_view(rng, mshape, "bool", "small")
                case["where"] = describe(mb, mv)
                mask = mv
            rv = np.array(r, copy=True)          # the unfused result, read before any write (overlap-safe)
            if mask is None:
                np.copyto(ov, rv, casting=casting or "same_kind")
            else:
                np.copyto(ov, rv, casting=casting or "same_kind", where=mask)
            case["out_base"] = ob.tobytes().hex()
            r = ov
        elif feature < 0.60:
            rshape = np.shape(r)
            mshape = sub_shape(rng, rshape) if rng.random() < 0.7 else rshape
            mb, mv, _ = mk_view(rng, mshape, "bool", "small")
            case["where"] = describe(mb, mv)
            full = np.broadcast_to(mv, np.broadcast_shapes(rshape, mv.shape))
            r = np.broadcast_to(np.asarray(r), full.shape)
            case["cmp_mask"] = np.ascontiguousarray(full).tobytes().hex()
        elif feature < 0.70:
            for _ in range(8):
                t = rng.choice(DTYPES)
                if finite_in_range(r, t):
                    case["dtype"] = t
                    r = np.asarray(r).astype(np.dtype(t))
                    break
        elif feature < 0.78:
            case["order"] = rng.choice(["C", "F", "A", "K"])
    except Exception as e:
        case["operands"] = descs
        case["error"] = exc(e)
        return case

    case["operands"] = descs
    case["expected"] = arr_expected(r)
    plain = not any(k in case for k in ("reduce", "out", "where", "dtype", "order"))
    ra = np.asarray(r)
    if computed and plain and not any(np.may_share_memory(ra, b) for b in bases):
        # Only a computed, keyword-free result is a fresh array in NumPy whose layout the fused result should have. A bare
        # leaf is the operand itself there, and np.real of a real array or np.imag of a complex one a view of it.
        case["np_flags"] = {"c": bool(ra.flags.c_contiguous), "f": bool(ra.flags.f_contiguous)}
    return case


def main():
    """Write <count> cases for <seed> to <out.jsonl>; a generator failure on one draw is reported and skipped."""
    numpy_pin.require(np, "ndexpr_tree_fuzz/gen.py")
    seed = int(sys.argv[1])
    count = int(sys.argv[2])
    out = sys.argv[3]
    profile = sys.argv[4] if len(sys.argv) > 4 else "std"
    rng = random.Random(seed)
    n = 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        while n < count:
            cid = f"s{seed}/{n}"
            try:
                c = gen_case(rng, cid, profile)
            except Exception as e:  # one bad draw must not end the sweep
                sys.stderr.write(f"gen error {cid}: {type(e).__name__}: {e}\n")
                c = None
            if c is None:
                continue
            f.write(json.dumps(c, separators=(",", ":")) + "\n")
            n += 1
    print(f"wrote {n} cases to {out}")


if __name__ == "__main__":
    main()
