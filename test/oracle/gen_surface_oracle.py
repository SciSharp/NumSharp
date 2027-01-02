#!/usr/bin/env python3
"""
gen_surface_oracle.py -- oracle contracts for the APIs the coverage inventory lists as AVAILABLE but UNPROVEN.

The coverage artifact (coverage/generate_coverage.py over NumSharp.Tools.ApiInventory) joins every committed NumPy
oracle contract onto its API row. On 2026-10-08 it listed 40 headline APIs (and about 200 object attributes) that
NumSharp exposes but no contract proves: the np.linalg Array-API forms, the histogram family, array_equiv, the memory
predicates, broadcast_shapes, apply_along_axis / apply_over_axes, bmat, the text formatters, the ndarray attributes and
methods tolist / tofile / setfield / base / dtype / shape / device / to_device / data, the print and buffer options,
frompyfunc, numpy.cumulative_sum / cumulative_prod and numpy.shape, and the members of finfo, iinfo, dtype, ndarray.flags, poly1d,
np.broadcast, flatiter and np.nditer. Most were classified "sibling-owned" because the operand corpus had no form for
them (a tuple, a text, a shape list, a function argument, two views of one buffer, an object stepped k times); the
harness has had tuple, text, scalar and dtype results for a while, and this generator supplies the rest through params:

  * a FUNCTION argument is a name from a fixed menu both sides map to the same computation (APPLY_FUNCS, OVER_FUNCS,
    FROMPY_FUNCS);
  * two VIEWS of one buffer are recipes (VIEW_PAIRS, apply_steps) both sides apply to the same owner operand;
  * an object's state is its construction params plus a number of steps (the np.broadcast / flatiter / np.nditer
    members), and global options are set and restored inside the case (print options, buffer size);
  * a SHAPE list, a dtype string, a format option or a Python int is a param.

Every array operand is built in several ndarray KINDS (C, F, permuted, stepped and C views at an offset, reversed,
stepped-and-reversed, read-only, broadcast, 0-d, empty, an empty view inside a buffer) through the relayout tier's
transforms, so each API also meets the layouts the earlier tiers proved risky. NumPy computes every expected record
(or its exact error type and text) on operands rebuilt from the very descriptors NumSharp reconstructs.

Output (../NumSharp.Tests.Oracle/Fuzz/corpus/):

  surface.jsonl                 replayed by FuzzCorpusTests.Surface (valueclass "surface": ZERO registry excuses)
  gaps/surface_gaps.jsonl       the cases a carve rule (_gap_of) names: NumSharp is known to differ there; replayed by
                                an [OpenBugs] test that names each gap

Run (needs the pinned NumPy (numpy-version.txt, 2.5.4); deterministic: a rerun is byte-identical):
    python test/oracle/gen_surface_oracle.py [--uncarved DIR]
"""
import argparse
import builtins
import collections
import io
import itertools
import json
import math
import os
import sys
import tempfile
import warnings

import numpy as np
import numpy_pin  # noqa: E402  (test/oracle/numpy_pin.py: the one NumPy pin)

np.seterr(all="ignore")
warnings.simplefilter("ignore")

numpy_pin.require(np, "gen_surface_oracle.py")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from layout_catalog import describe  # noqa: E402
import gen_relayout_oracle as rl  # noqa: E402 -- the kind transforms, kind_of and rebuild, shared on purpose

FUZZ = os.path.normpath(os.path.join(HERE, "..", "NumSharp.Tests.Oracle", "Fuzz"))
CORPUS = os.path.join(FUZZ, "corpus")
GAP_DIR = os.path.join(CORPUS, "gaps")

INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
FLOATS = ["float16", "float32", "float64"]
ALL13 = ["bool"] + INTS + FLOATS + ["complex128"]

# =============================================================================================================
# Values and operands
# =============================================================================================================


def values(shape, dtype, seed=0, lo=-3, hi=5):
    """Deterministic values of ``shape`` in ``dtype``: small integers (with fractions for float / complex), so every
    dtype holds them exactly and a wrong element read shows as a wrong value.

    Parameters:
        shape: the array shape.
        dtype: a NumPy dtype name.
        seed: varies the pattern between operands.
        lo, hi: the integer range (unsigned dtypes take abs).

    Returns:
        A C-contiguous NumPy array.
    """
    n = int(np.prod(shape)) if len(shape) else 1
    k = np.arange(n, dtype=np.int64)
    span = hi - lo + 1
    ints = ((k * 7 + seed * 3) % span) + lo
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return ((k * 3 + seed) % 3 != 0).reshape(shape)
    if dt.kind == "u":
        return np.abs(ints).astype(dt).reshape(shape)
    if dt.kind == "i":
        return ints.astype(dt).reshape(shape)
    if dt.kind == "f":
        return (ints + ((k + seed) % 4) * 0.25).astype(dt).reshape(shape)
    if dt.kind == "c":
        return (ints + 1j * (((k * 5 + seed) % span) + lo) * 0.5).astype(dt).reshape(shape)
    raise ValueError(dtype)


# Kinds an operand can be rebuilt in. "c" is a view over a C buffer at offset 0 (how every corpus operand is rebuilt);
# "own" is an owner (descriptor flag own: true); the rest are the relayout tier's transforms.
VALUE_KINDS = ["c", "c_offset", "f", "f_offset", "permuted", "permuted_offset", "reversed", "strided",
               "strided_offset", "strided_neg", "readonly"]
DERIVED_KINDS = ["bcast", "bcast_offset", "scalar_bcast", "scalar_bcast_offset", "empty", "empty_view"]


def operand(vals, name):
    """One operand descriptor holding ``vals`` in ndarray kind ``name``.

    Parameters:
        vals: the logical values (a NumPy array).
        name: "c", "own" or a gen_relayout_oracle transform name.

    Returns:
        (kind, descriptor), or None when the transform does not apply to this shape (an F view of a 1-D array, a
        permuted view of a 2-D one, a stepped view of a 0-d one).
    """
    v = np.asarray(vals)
    if name in ("c", "own"):
        # np.array(copy, order='C'), not np.ascontiguousarray: the latter returns a (1,) array for a 0-d input.
        base = np.array(v, copy=True, order="C")
        d = describe(base, base)
        if name == "own":
            d["own"] = True
        return ("own" if name == "own" else rl.kind_of(d)[0]), d
    builder, min_nd, _ = rl.TRANSFORMS[name]
    if v.ndim < min_nd or (v.size == 0 and name not in ("empty", "empty_view")):
        return None
    try:
        base, view = builder(v)
        d = describe(base, view)
    except Exception:  # noqa: BLE001 -- the transform does not apply to this operand
        return None
    if name in rl.OWNING_TRANSFORMS:
        d["own"] = True
    kind = "readonly" if name == "readonly" else rl.kind_of(d)[0]
    if kind in ("c",) and name not in ("c",):
        return None  # e.g. a strided view of a one-element axis collapses to C: nothing new
    return kind, d


def kinds_of(vals, names):
    """Every applicable (kind, descriptor) of ``vals`` among ``names``, one per distinct kind."""
    out, seen = [], set()
    for name in names:
        r = operand(vals, name)
        if r is None or r[0] in seen:
            continue
        seen.add(r[0])
        out.append(r)
    return out


def np_ops(descs):
    """The NumPy operands the descriptors name, rebuilt exactly as the C# side rebuilds them."""
    return [rl.rebuild(d) for d in descs]


# =============================================================================================================
# Case emission
# =============================================================================================================

CASES = []
_N = itertools.count()


def _array_record(r):
    a = np.asarray(r)
    return {"dtype": a.dtype.name, "shape": [int(x) for x in a.shape], "buffer": np.ascontiguousarray(a).tobytes().hex()}


def emit(section, op, layout, descs, params, kind, fn):
    """Run ``fn`` (NumPy's call over operands rebuilt from ``descs``) and record the case.

    Parameters:
        section: the generator section (part of the id).
        op: the corpus op key (resolved by the coverage join and dispatched by OpRegistry.Surface.cs).
        layout: a short label of the operand kinds / variant (part of the id and the layout tag).
        descs: the operand descriptors.
        params: the case params (JSON-serializable).
        kind: the expected result kind: "array", "scalar", "tuple", "text" or "dtype".
        fn: callable(ops) -> NumPy's result: an array / scalar, a list of arrays (tuple), a str (text), or a
            dtype (dtype); it may raise (an error case, recorded verbatim).
    """
    n = next(_N)
    cid = f"surface/{section}/{op}/{layout}/{n}"
    case = {"id": cid, "op": op, "params": params, "operands": descs, "layout": f"surface:{section}:{layout}",
            "valueclass": "surface"}
    try:
        r = fn(np_ops(descs))
    except Exception as e:  # noqa: BLE001 -- NumPy's refusal is the outcome
        case["expected"] = {} if kind == "array" else {"kind": kind}
        case["expects_throw"] = True
        case["error"] = {"type": type(e).__name__, "text": str(e)}
        CASES.append(case)
        return case
    if kind == "array":
        case["expected"] = _array_record(r)
    elif kind == "scalar":
        case["expected"] = {"kind": "scalar", **_array_record(r)}
    elif kind == "tuple":
        case["expected"] = {"kind": "tuple", "slots": [_array_record(x) for x in r]}
    elif kind == "text":
        case["expected"] = {"kind": "text", "value": r}
    elif kind == "dtype":
        case["expected"] = {"kind": "dtype", "value": np.dtype(r).name}
    else:
        raise ValueError(kind)
    CASES.append(case)
    return case


# =============================================================================================================
# S1-S4: the np.linalg Array-API forms (last-two-axes / 1-D / 3-vector contracts, not the np.* forms)
# =============================================================================================================


def gen_linalg():
    """np.linalg.cross / diagonal / outer / trace over every dtype, operand kinds and their refusals."""
    # cross: (3,) vectors, stacks, a broadcast pair, axis=0, and the refusals.
    for dt in ["int8", "int16", "int32", "int64", "uint8", "uint32", "float16", "float32", "float64", "complex128",
               "bool"]:
        a, b = values((4, 3), dt, 1), values((4, 3), dt, 2)
        for kind, d in kinds_of(a, VALUE_KINDS + ["bcast", "scalar_bcast"]):
            emit("linalg", "linalg.cross", f"{dt}:{kind}@0", [d, operand(b, "c")[1]], {"axis": -1}, "array",
                 lambda o: np.linalg.cross(o[0], o[1], axis=-1))
        for kind, d in kinds_of(b, ["c_offset", "reversed", "strided_neg"]):
            emit("linalg", "linalg.cross", f"{dt}:{kind}@1", [operand(a, "c")[1], d], {"axis": -1}, "array",
                 lambda o: np.linalg.cross(o[0], o[1], axis=-1))
        emit("linalg", "linalg.cross", f"{dt}:vec", [operand(a[0], "c")[1], operand(b[1], "c")[1]], {"axis": -1},
             "array", lambda o: np.linalg.cross(o[0], o[1]))
        emit("linalg", "linalg.cross", f"{dt}:bcast_pair", [operand(a[:1], "c")[1], operand(b, "c")[1]],
             {"axis": -1}, "array", lambda o: np.linalg.cross(o[0], o[1]))
        emit("linalg", "linalg.cross", f"{dt}:axis0", [operand(a.T.copy(), "c")[1], operand(b.T.copy(), "c")[1]],
             {"axis": 0}, "array", lambda o: np.linalg.cross(o[0], o[1], axis=0))
        emit("linalg", "linalg.cross", f"{dt}:stack3d", [operand(values((2, 4, 3), dt, 3), "c")[1],
                                                         operand(b, "c")[1]],
             {"axis": -1}, "array", lambda o: np.linalg.cross(o[0], o[1]))
    i64 = values((4, 3), "int64")
    for label, x, y, axis in [("vec2", values((2,), "int64"), values((2,), "int64"), -1),
                              ("vec2x3", values((4, 2), "int64"), values((4, 3), "int64"), -1),
                              ("bcast_bad", i64, values((5, 3), "int64"), -1),
                              ("axis5", i64, i64, 5), ("axis_neg3", i64, i64, -3),
                              ("zerod", np.array(3), i64, -1),
                              ("empty_stack", values((0, 3), "float64"), values((0, 3), "float64"), -1),
                              ("mixed_i8_f4", values((4, 3), "int8"), values((4, 3), "float32", 1), -1),
                              ("mixed_u8_i8", values((4, 3), "uint8"), values((4, 3), "int8", 1), -1),
                              ("wrap_i8", np.full((2, 3), 100, np.int8), np.array([[100, -100, 7], [1, 2, 3]],
                                                                                  np.int8), -1)]:
        emit("linalg", "linalg.cross", label, [operand(x, "c")[1], operand(y, "c")[1]], {"axis": axis}, "array",
             lambda o, axis=axis: np.linalg.cross(o[0], o[1], axis=axis))

    # diagonal: the LAST two axes, any offset, every kind; a view in NumPy (values compared here).
    for dt in ALL13:
        for shape in [(3, 4), (2, 3, 4), (4, 3)]:
            x = values(shape, dt, 4)
            for kind, d in kinds_of(x, VALUE_KINDS + ["bcast", "bcast_offset", "empty_view"]):
                for off in ([0] if kind != "c" else [-3, -1, 0, 1, 2, 9]):
                    emit("linalg", "linalg.diagonal", f"{dt}:{shape}:{kind}:off{off}", [d], {"offset": off}, "array",
                         lambda o, off=off: np.linalg.diagonal(o[0], offset=off))
    for label, x in [("1d", values((3,), "int32")), ("0d", np.array(2.5)), ("4d", values((2, 2, 3, 3), "int16")),
                     ("empty_rows", values((0, 3), "float64")), ("empty_cols", values((3, 0), "int8"))]:
        for off in [0, 1, -1]:
            emit("linalg", "linalg.diagonal", f"{label}:off{off}", [operand(x, "c")[1]], {"offset": off}, "array",
                 lambda o, off=off: np.linalg.diagonal(o[0], offset=off))

    # outer: 1-D only; the result dtype is the multiply's promotion.
    for dt in ALL13:
        a, b = values((4,), dt, 5), values((3,), dt, 6)
        for kind, d in kinds_of(a, ["c", "c_offset", "reversed", "strided", "strided_offset", "strided_neg",
                                    "readonly", "scalar_bcast", "scalar_bcast_offset", "one_1d", "empty",
                                    "empty_view"]):
            emit("linalg", "linalg.outer", f"{dt}:{kind}@0", [d, operand(b, "c")[1]], {}, "array",
                 lambda o: np.linalg.outer(o[0], o[1]))
        for kind, d in kinds_of(b, ["c_offset", "strided_neg", "empty"]):
            emit("linalg", "linalg.outer", f"{dt}:{kind}@1", [operand(a, "c")[1], d], {}, "array",
                 lambda o: np.linalg.outer(o[0], o[1]))
    for label, x, y in [("2d", values((2, 2), "float64"), values((3,), "float64")),
                        ("0d", np.array(2.0), values((3,), "float64")),
                        ("both2d", values((2, 2), "int32"), values((2, 2), "int32")),
                        ("i8_f2", values((3,), "int8"), values((2,), "float16")),
                        ("u8_i16", values((3,), "uint8"), values((2,), "int16")),
                        ("b_c", values((3,), "bool"), values((2,), "complex128"))]:
        emit("linalg", "linalg.outer", label, [operand(x, "c")[1], operand(y, "c")[1]], {}, "array",
             lambda o: np.linalg.outer(o[0], o[1]))

    # trace: the LAST two axes, NumPy's sum promotion, dtype=.
    for dt in ALL13:
        for shape in [(3, 3), (2, 3, 4)]:
            x = values(shape, dt, 7)
            for kind, d in kinds_of(x, VALUE_KINDS + ["bcast", "empty_view"]):
                emit("linalg", "linalg.trace", f"{dt}:{shape}:{kind}", [d], {"offset": 0, "dtype": None}, "array",
                     lambda o: np.linalg.trace(o[0]))
        x = values((3, 4), dt, 8)
        for off in [-2, -1, 1, 3, 7]:
            emit("linalg", "linalg.trace", f"{dt}:off{off}", [operand(x, "c")[1]], {"offset": off, "dtype": None},
                 "array", lambda o, off=off: np.linalg.trace(o[0], offset=off))
        for req in ["int8", "uint8", "int64", "float32", "float64", "complex128", "bool"]:
            emit("linalg", "linalg.trace", f"{dt}:dtype={req}", [operand(x, "c")[1]], {"offset": 0, "dtype": req},
                 "array", lambda o, req=req: np.linalg.trace(o[0], dtype=req))
    for label, x in [("1d", values((3,), "int32")), ("0d", np.array(2)), ("empty", values((0, 0), "float64")),
                     ("empty_stack", values((2, 0, 0), "int64")), ("wrap_i8", np.full((3, 3), 100, np.int8))]:
        emit("linalg", "linalg.trace", label, [operand(x, "c")[1]], {"offset": 0, "dtype": None}, "array",
             lambda o: np.linalg.trace(o[0]))


# =============================================================================================================
# S5-S8: the histogram family (tuples over int / estimator / edge-array bins, range, density, weights)
# =============================================================================================================

ESTIMATORS = ["auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt"]


def _jf(x):
    """A float for a JSON param: the number itself, or "nan" / "inf" / "-inf" (strict JSON has no non-finite numbers;
    OpRegistry.Surface.PyFloat reads both forms)."""
    return x if np.isfinite(x) else repr(float(x))


def _hist_params(bins=None, bins_operand=None, rng=None, density=False, weights_operand=None):
    p = {"bins": bins, "range": None if rng is None else [_jf(r) for r in rng], "density": density}
    if bins_operand is not None:
        p["bins_operand"] = bins_operand
    if weights_operand is not None:
        p["weights_operand"] = weights_operand
    return p


def _hist_call(fn, o, p, density=True):
    kw = {}
    kw["bins"] = o[p["bins_operand"]] if "bins_operand" in p else (10 if p["bins"] is None else p["bins"])
    if p["range"] is not None:
        kw["range"] = tuple(float(r) for r in p["range"])
    if "weights_operand" in p:
        kw["weights"] = o[p["weights_operand"]]
    if density:
        kw["density"] = p["density"]
    return fn(o[0], **kw)


def gen_histogram():
    """np.histogram / np.histogram_bin_edges: every dtype, int and estimator bins, edge arrays, range, density,
    weights, operand kinds, the degenerate samples and every refusal."""
    sample = np.array([0.5, 1.5, 1.5, 2.25, 3.0, 9.0, -1.0, 4.5, 4.5, 4.5, 0.0, 2.0])
    for dt in ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16",
               "float32", "float64", "complex128"]:
        if dt == "bool":
            x = sample > 1.0
        elif np.dtype(dt).kind == "u":
            x = np.abs(sample).astype(dt)
        else:
            x = sample.astype(dt)
        for bins in [1, 3, 10]:
            p = _hist_params(bins)
            emit("histogram", "histogram", f"{dt}:bins{bins}", [operand(x, "c")[1]], p, "tuple",
                 lambda o, p=p: list(_hist_call(np.histogram, o, p)))
            emit("histogram", "histogram_bin_edges", f"{dt}:bins{bins}", [operand(x, "c")[1]], p, "array",
                 lambda o, p=p: _hist_call(np.histogram_bin_edges, o, p, density=False))
        for est in ESTIMATORS:
            p = _hist_params(est)
            emit("histogram", "histogram", f"{dt}:{est}", [operand(x, "c")[1]], p, "tuple",
                 lambda o, p=p: list(_hist_call(np.histogram, o, p)))
        p = _hist_params(4, rng=[0.0, 5.0])
        emit("histogram", "histogram", f"{dt}:range", [operand(x, "c")[1]], p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))
        p = _hist_params(4, density=True)
        emit("histogram", "histogram", f"{dt}:density", [operand(x, "c")[1]], p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))
        edges = np.array([-1.0, 0.0, 1.5, 4.5, 9.0])
        p = _hist_params(bins_operand=1)
        emit("histogram", "histogram", f"{dt}:edges", [operand(x, "c")[1], operand(edges, "c")[1]], p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))
        w = values(x.shape, "float64", 3)
        p = _hist_params(3, weights_operand=1)
        emit("histogram", "histogram", f"{dt}:weights", [operand(x, "c")[1], operand(w, "c")[1]], p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))
    # operand kinds of the sample (2-D samples are flattened), and of the weights / edges
    x2 = sample.reshape(3, 4)
    for kind, d in kinds_of(x2, VALUE_KINDS + DERIVED_KINDS):
        for bins in [4, "auto"]:
            p = _hist_params(bins)
            emit("histogram", "histogram", f"kind:{kind}:{bins}", [d], p, "tuple",
                 lambda o, p=p: list(_hist_call(np.histogram, o, p)))
        p = _hist_params(3)
        emit("histogram", "histogram_bin_edges", f"kind:{kind}", [d], p, "array",
             lambda o, p=p: _hist_call(np.histogram_bin_edges, o, p, density=False))
    w2 = values((3, 4), "int32", 2)
    for kind, d in kinds_of(w2, ["c_offset", "f", "reversed", "strided_neg", "bcast"]):
        p = _hist_params(3, weights_operand=1)
        emit("histogram", "histogram", f"weights:{kind}", [operand(x2, "c")[1], d], p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))
    edges = np.array([-1.0, 0.0, 1.5, 4.5, 9.0])
    for kind, d in kinds_of(edges, ["c_offset", "strided", "strided_neg", "readonly"]):
        p = _hist_params(bins_operand=1)
        emit("histogram", "histogram", f"edges:{kind}", [operand(sample, "c")[1], d], p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))
    # degenerate samples and refusals
    for label, x, p, extra in [
            ("all_equal", np.full(5, 2.0), _hist_params(4), []),
            ("all_equal_auto", np.full(5, 2.0), _hist_params("auto"), []),
            ("single", np.array([3.0]), _hist_params(3), []),
            ("empty", np.zeros(0), _hist_params(3), []),
            ("empty_auto", np.zeros(0), _hist_params("auto"), []),
            ("zerod", np.array(2.5), _hist_params(2), []),
            ("big_int64", np.array([2 ** 62, 2 ** 62 + 4096, -2 ** 62], np.int64), _hist_params(4), []),
            ("nan", np.array([1.0, np.nan, 2.0]), _hist_params(3), []),
            ("inf", np.array([1.0, np.inf]), _hist_params(3), []),
            ("nan_range", np.array([1.0, np.nan, 2.0]), _hist_params(3, rng=[0.0, 3.0]), []),
            ("bins0", sample, _hist_params(0), []),
            ("bins_neg", sample, _hist_params(-2), []),
            ("bogus", sample, _hist_params("bogus"), []),
            ("range_bad", sample, _hist_params(3, rng=[3.0, 1.0]), []),
            ("range_nan", sample, _hist_params(3, rng=[float("nan"), 1.0]), []),
            ("range_equal", sample, _hist_params(3, rng=[2.0, 2.0]), []),
            ("edges_desc", sample, _hist_params(bins_operand=1), [np.array([3.0, 1.0, 2.0])]),
            ("edges_2d", sample, _hist_params(bins_operand=1), [np.array([[0.0, 1.0], [2.0, 3.0]])]),
            ("weights_shape", sample, _hist_params(3, weights_operand=1), [np.ones(3)]),
            ("weights_density", sample, _hist_params(3, density=True, weights_operand=1), [values((12,), "float32")]),
            ("weights_complex", sample, _hist_params(3, weights_operand=1), [values((12,), "complex128")]),
            ("weights_bool", sample, _hist_params(3, weights_operand=1), [values((12,), "bool")]),
            ("edges_int", sample, _hist_params(bins_operand=1), [np.array([-1, 0, 2, 9], np.int64)]),
            ("estimator_range", sample, _hist_params("fd", rng=[0.0, 4.0]), []),
            ("estimator_weights", sample, _hist_params("auto", weights_operand=1), [np.ones(12)])]:
        descs = [operand(x, "c")[1]] + [operand(e, "c")[1] for e in extra]
        emit("histogram", "histogram", label, descs, p, "tuple",
             lambda o, p=p: list(_hist_call(np.histogram, o, p)))

    # histogram2d: two 1-D samples; bins int / pair / edges / pair of edges; range; density; weights.
    xs = np.array([0.5, 1.5, 1.5, 2.25, 3.0, 4.0])
    ys = np.array([1.0, 1.0, 2.5, 2.0, 0.5, 3.0])
    for dt in ["int16", "int64", "uint8", "float16", "float32", "float64"]:
        x, y = (np.abs(xs) if np.dtype(dt).kind == "u" else xs).astype(dt), ys.astype(dt)
        for label, p, extra in [("bins2", {"bins": 2}, []), ("bins_pair", {"bins": [2, 3]}, []),
                                ("range", {"bins": 2, "range": [[0.0, 4.0], [0.0, 3.0]]}, []),
                                ("density", {"bins": 3, "density": True}, []),
                                ("weights", {"bins": 2, "weights_operand": 2}, [values((6,), "float64", 4)]),
                                ("edges", {"bins_operand": 2}, [np.array([0.0, 1.0, 2.0, 5.0])]),
                                ("edges_pair", {"bins_operands": [2, 3]}, [np.array([0.0, 2.0, 5.0]),
                                                                           np.array([0.0, 1.0, 1.5, 4.0])])]:
            descs = [operand(x, "c")[1], operand(y, "c")[1]] + [operand(e, "c")[1] for e in extra]
            emit("histogram", "histogram2d", f"{dt}:{label}", descs, p, "tuple",
                 lambda o, p=p: list(_hist2d(o, p)))
    for kind, d in kinds_of(xs, ["c_offset", "reversed", "strided", "strided_neg", "readonly", "scalar_bcast",
                                 "empty", "empty_view"]):
        yy = ys[:0] if kind.startswith("empty") else ys
        emit("histogram", "histogram2d", f"kind:{kind}", [d, operand(yy, "c")[1]], {"bins": 2}, "tuple",
             lambda o: list(_hist2d(o, {"bins": 2})))
    for label, x, y, p in [("len_mismatch", xs, ys[:4], {"bins": 2}),
                           # A bins list whose length is not 2 is one edge list for BOTH axes. Floats on purpose: a
                           # Python int list is int64 edges, a C# int[] int32 ones (the language-wide literal width).
                           ("bins_edges3", xs, ys, {"bins_edges": [0.0, 2.0, 5.0]}),
                           ("nan", np.array([1.0, np.nan]), np.array([1.0, 2.0]), {"bins": 2})]:
        emit("histogram", "histogram2d", label, [operand(x, "c")[1], operand(y, "c")[1]], p, "tuple",
             lambda o, p=p: list(_hist2d(o, p)))

    # histogramdd: an (N, D) sample or a list of D 1-D samples; bins int / per-axis ints / per-axis edges.
    sd = np.stack([xs, ys, xs[::-1] * 0.5], axis=1)
    for dt in ["int32", "int64", "uint16", "float16", "float32", "float64"]:
        s = (np.abs(sd) if np.dtype(dt).kind == "u" else sd).astype(dt)
        for label, p, extra in [("bins2", {"bins": 2}, []), ("bins_list", {"bins": [2, 3, 1]}, []),
                                ("range", {"bins": 2, "range": [[0.0, 4.0], [0.0, 3.0], [0.0, 2.0]]}, []),
                                ("density", {"bins": 2, "density": True}, []),
                                ("weights", {"bins": 2, "weights_operand": 1}, [values((6,), "float64", 5)]),
                                ("edges_list", {"bins_operands": [1, 2, 3]},
                                 [np.array([0.0, 2.0, 5.0]), np.array([0.0, 1.0, 4.0]), np.array([0.0, 3.0])])]:
            descs = [operand(s, "c")[1]] + [operand(e, "c")[1] for e in extra]
            emit("histogram", "histogramdd", f"{dt}:{label}", descs, p, "tuple",
                 lambda o, p=p: _histdd(o, p))
        p = {"bins": 2, "sample_list": True}
        emit("histogram", "histogramdd", f"{dt}:sample_list",
             [operand(s[:, 0].copy(), "c")[1], operand(s[:, 1].copy(), "c")[1]], p, "tuple",
             lambda o, p=p: _histdd(o, p))
    for kind, d in kinds_of(sd, VALUE_KINDS + ["bcast", "empty", "empty_view"]):
        emit("histogram", "histogramdd", f"kind:{kind}", [d], {"bins": 2}, "tuple",
             lambda o: _histdd(o, {"bins": 2}))
    for label, s, p in [("bins_wrong_len", sd, {"bins": [2, 3]}), ("one_d_sample", xs, {"bins": 3}),
                        ("bins0", sd, {"bins": 0}), ("nan", np.array([[1.0, np.nan], [2.0, 3.0]]), {"bins": 2})]:
        emit("histogram", "histogramdd", label, [operand(s, "c")[1]], p, "tuple", lambda o, p=p: _histdd(o, p))


def _hist2d(o, p):
    kw = {}
    if "bins_operand" in p:
        kw["bins"] = o[p["bins_operand"]]
    elif "bins_operands" in p:
        kw["bins"] = [o[i] for i in p["bins_operands"]]
    elif "bins_edges" in p:
        kw["bins"] = list(p["bins_edges"])
    else:
        kw["bins"] = p["bins"]
    if p.get("range") is not None:
        kw["range"] = [tuple(r) for r in p["range"]]
    if p.get("density"):
        kw["density"] = True
    if "weights_operand" in p:
        kw["weights"] = o[p["weights_operand"]]
    h, xe, ye = np.histogram2d(o[0], o[1], **kw)
    return [h, xe, ye]


def _histdd(o, p):
    kw = {}
    if "bins_operands" in p:
        kw["bins"] = [o[i] for i in p["bins_operands"]]
    else:
        kw["bins"] = p["bins"]
    if p.get("range") is not None:
        kw["range"] = [tuple(r) for r in p["range"]]
    if p.get("density"):
        kw["density"] = True
    if "weights_operand" in p:
        kw["weights"] = o[p["weights_operand"]]
    sample = list(o) if p.get("sample_list") else o[0]
    h, edges = np.histogramdd(sample, **kw)
    return [h] + list(edges)


# =============================================================================================================
# S9-S11: array_equiv, the memory predicates over two views of one buffer, broadcast_shapes
# =============================================================================================================


def apply_steps(a, steps):
    """Apply a view recipe (VIEW_STEPS) to a NumPy array, exactly as OpRegistry.Surface.ApplySteps does in C#.

    Parameters:
        a: the owner.
        steps: a list of steps: ["s", "<NumSharp slice string>"], ["T"], ["r", [dims]], ["sw", a1, a2], ["rev"].

    Returns:
        The view (or, for a reshape NumPy must copy, the copy).
    """
    for st in steps:
        if st[0] == "s":
            a = a[_parse_index(st[1])]
        elif st[0] == "T":
            a = a.T
        elif st[0] == "r":
            a = a.reshape(tuple(st[1]))
        elif st[0] == "sw":
            a = a.swapaxes(st[1], st[2])
        elif st[0] == "rev":
            a = a[::-1]
        else:
            raise ValueError(st)
    return a


def _parse_index(text):
    """A NumSharp slice string ("1:5, ::2, 3") as a NumPy index tuple (start:stop:step parts or integers)."""
    out = []
    for part in text.split(","):
        part = part.strip()
        if ":" in part:
            bits = [b.strip() for b in part.split(":")]
            bits += [""] * (3 - len(bits))
            out.append(slice(*(int(b) if b else None for b in bits)))
        else:
            out.append(int(part))
    return tuple(out)


VIEW_PAIRS = [
    ("overlap", [["s", "0:6"]], [["s", "5:9"]]),
    ("disjoint", [["s", "0:6"]], [["s", "6:12"]]),
    ("interleaved", [["s", "0:12:2"]], [["s", "1:12:2"]]),
    ("same", [], []),
    ("rev_vs_fwd", [["rev"]], [["s", "3:4"]]),
    ("rows_cols", [["r", [3, 4]], ["s", ":, 0"]], [["r", [3, 4]], ["s", "1, :"]]),
    ("cols_even_odd", [["r", [3, 4]], ["s", ":, ::2"]], [["r", [3, 4]], ["s", ":, 1::2"]]),
    ("transposed", [["r", [3, 4]], ["T"]], [["s", "11:12"]]),
    ("empty", [["s", "3:3"]], [["s", "0:12"]]),
    ("swapaxes_block", [["r", [2, 2, 3]], ["sw", 0, 2], ["s", "0:1"]], [["r", [2, 2, 3]], ["s", "1:2"]]),
]


def gen_equiv_memory_shapes():
    """np.array_equiv over broadcast pairs; np.shares_memory / np.may_share_memory over two views of one owner;
    np.broadcast_shapes over shape lists."""
    for dt in ALL13:
        a = values((3,), dt, 1)
        b = np.broadcast_to(a, (2, 3)).copy()
        for label, x, y in [("bcast_eq", a, b), ("same", a, a.copy()), ("diff", a, values((3,), dt, 2)),
                            ("nonbcast", a, values((2, 4), dt)), ("empty", a[:0], b[:, :0]),
                            ("zerod", np.asarray(a[0]), np.full((2, 2), a[0])), ("bcast_ne", a, values((2, 3), dt))]:
            emit("memory", "array_equiv", f"{dt}:{label}", [operand(x, "c")[1], operand(y, "c")[1]], {}, "scalar",
                 lambda o: np.bool_(np.array_equiv(o[0], o[1])))
        for kind, d in kinds_of(b, VALUE_KINDS + ["bcast"]):
            emit("memory", "array_equiv", f"{dt}:{kind}", [operand(a, "c")[1], d], {}, "scalar",
                 lambda o: np.bool_(np.array_equiv(o[0], o[1])))
    for label, x, y in [("nan", np.array([np.nan, 1.0]), np.array([np.nan, 1.0])),
                        ("negzero", np.array([-0.0]), np.array([0.0])),
                        ("mixed", np.array([1, 2], np.int8), np.array([1.0, 2.0])),
                        ("cplx_real", np.array([1 + 0j]), np.array([1.0]))]:
        emit("memory", "array_equiv", label, [operand(x, "c")[1], operand(y, "c")[1]], {}, "scalar",
             lambda o: np.bool_(np.array_equiv(o[0], o[1])))

    owner = values((12,), "int64")
    for fn_name, fn in [("shares_memory", np.shares_memory), ("may_share_memory", np.may_share_memory)]:
        for label, va, vb in VIEW_PAIRS:
            for mw_label, mw in [("default", "absent"), ("exact", -1), ("bounds", 0), ("work1", 1), ("work1000", 1000)]:
                p = {"views": [va, vb]}
                if mw != "absent":
                    p["max_work"] = mw
                emit("memory", fn_name, f"{label}:{mw_label}", [operand(owner, "own")[1]], p, "scalar",
                     lambda o, p=p, fn=fn: np.bool_(_mem_call(fn, o, p)))
    for label, va, vb in [("f8_rows", [["r", [3, 4]], ["s", "0:1"]], [["r", [3, 4]], ["s", "1:3"]])]:
        p = {"views": [va, vb]}
        emit("memory", "shares_memory", f"f8:{label}", [operand(values((12,), "float64"), "own")[1]], p, "scalar",
             lambda o, p=p: np.bool_(_mem_call(np.shares_memory, o, p)))
    # The same view pairs over owners of other element sizes (the overlap test works in bytes).
    for dt in ["int8", "float32", "complex128", "bool"]:
        dt_owner = values((12,), dt, 1)
        for fn_name, fn in [("shares_memory", np.shares_memory), ("may_share_memory", np.may_share_memory)]:
            for label, va, vb in VIEW_PAIRS:
                p = {"views": [va, vb]}
                emit("memory", fn_name, f"{dt}:{label}", [operand(dt_owner, "own")[1]], p, "scalar",
                     lambda o, p=p, fn=fn: np.bool_(_mem_call(fn, o, p)))

    for label, shapes in [("pair", [[2, 1], [1, 3]]), ("three", [[1], [4, 1], [2, 1, 1]]), ("none", []),
                          ("one", [[5, 0]]), ("scalar_shape", [[], [3]]), ("zero_bcast", [[0, 1], [1, 4]]),
                          ("mismatch", [[2], [3]]), ("mismatch3", [[2, 3], [3, 3], [4, 3]]), ("neg", [[-1], [2]]),
                          ("high_rank", [[1, 2, 1, 4, 1, 6], [3, 1, 5, 1, 7, 1]]), ("zero_vs_one", [[0], [1]]),
                          ("zero_vs_two", [[0], [2]])]:
        p = {"shapes": shapes}
        emit("memory", "broadcast_shapes", label, [], p, "array",
             lambda o, p=p: np.array(np.broadcast_shapes(*[tuple(s) for s in p["shapes"]]), dtype=np.int64))


def _mem_call(fn, o, p):
    a = apply_steps(o[0], p["views"][0])
    b = apply_steps(o[0], p["views"][1])
    if "max_work" in p:
        return fn(a, b, max_work=p["max_work"])
    return fn(a, b)


# =============================================================================================================
# S12-S14: apply_along_axis / apply_over_axes (a menu of functions), bmat
# =============================================================================================================

# name -> NumPy callable on a 1-D slice. OpRegistry.Surface.cs maps each name to the same NumSharp computation.
APPLY_FUNCS = {
    "sum": np.sum,
    "mean": np.mean,
    "max": np.max,
    "cumsum": np.cumsum,
    "sort": np.sort,
    "first": lambda v: v[0],
    "outer": lambda v: np.outer(v, v),
    "diff": np.diff,
    "argmax": np.argmax,
    "double": lambda v: v * 2,
}

# name -> NumPy callable (a, axis) for apply_over_axes.
OVER_FUNCS = {
    "sum": np.sum,
    "mean": np.mean,
    "max": np.max,
    "min": np.min,
    "prod": np.prod,
    "cumsum": np.cumsum,
}


def gen_apply_bmat():
    """apply_along_axis / apply_over_axes over a function menu, every dtype and operand kinds; np.bmat's nested list
    and string forms."""
    for dt in ALL13:
        x = values((2, 3, 4), dt, 2)
        for fname in APPLY_FUNCS:
            for axis in [0, 1, -1]:
                p = {"func": fname, "axis": axis}
                emit("apply", "apply_along_axis", f"{dt}:{fname}:ax{axis}", [operand(x, "c")[1]], p, "array",
                     lambda o, p=p: np.apply_along_axis(APPLY_FUNCS[p["func"]], p["axis"], o[0]))
        for fname in OVER_FUNCS:
            for axes in [0, [0, 2], [-1], []]:
                p = {"func": fname, "axes": axes}
                emit("apply", "apply_over_axes", f"{dt}:{fname}:{axes}", [operand(x, "c")[1]], p, "array",
                     lambda o, p=p: np.apply_over_axes(OVER_FUNCS[p["func"]], o[0], p["axes"]))
    x = values((3, 4), "float64", 3)
    for kind, d in kinds_of(x, VALUE_KINDS + DERIVED_KINDS):
        for fname in ["sum", "cumsum", "first", "outer"]:
            p = {"func": fname, "axis": 1}
            emit("apply", "apply_along_axis", f"kind:{kind}:{fname}", [d], p, "array",
                 lambda o, p=p: np.apply_along_axis(APPLY_FUNCS[p["func"]], p["axis"], o[0]))
        p = {"func": "sum", "axes": [0]}
        emit("apply", "apply_over_axes", f"kind:{kind}", [d], p, "array",
             lambda o, p=p: np.apply_over_axes(OVER_FUNCS[p["func"]], o[0], p["axes"]))
    for label, arr, p in [("axis_oob", x, {"func": "sum", "axis": 2}), ("axis_neg_oob", x, {"func": "sum", "axis": -3}),
                          ("one_d", values((5,), "int32"), {"func": "cumsum", "axis": 0}),
                          ("zerod", np.array(3.0), {"func": "sum", "axis": 0}),
                          ("empty_iter", values((0, 3), "float64"), {"func": "sum", "axis": 1}),
                          ("empty_axis", values((3, 0), "float64"), {"func": "sum", "axis": 1})]:
        emit("apply", "apply_along_axis", label, [operand(arr, "c")[1]], p, "array",
             lambda o, p=p: np.apply_along_axis(APPLY_FUNCS[p["func"]], p["axis"], o[0]))
    for label, arr, p in [("axes_oob", x, {"func": "sum", "axes": [2]}), ("one_d", values((5,), "int32"),
                                                                           {"func": "sum", "axes": [0]}),
                          ("zerod", np.array(3.0), {"func": "sum", "axes": [0]})]:
        emit("apply", "apply_over_axes", label, [operand(arr, "c")[1]], p, "array",
             lambda o, p=p: np.apply_over_axes(OVER_FUNCS[p["func"]], o[0], p["axes"]))

    blocks = {
        "2x2": ([[0, 1], [2, 3]], [values((1, 2), "float64"), values((1, 1), "float64", 1),
                                   values((2, 2), "float64", 2), values((2, 1), "float64", 3)]),
        "row": ([0, 1], [values((2, 2), "int32"), values((2, 3), "int32", 1)]),
        "mixed": ([[0, 1]], [values((2, 2), "int8"), values((2, 1), "float32", 1)]),
        "bad": ([[0, 1], [2, 3]], [values((1, 2), "float64"), values((1, 1), "float64", 1),
                                   values((2, 1), "float64", 2), values((2, 1), "float64", 3)]),
        "single": ([[0]], [values((2, 3), "int16")]),
    }
    for label, (layout, arrs) in blocks.items():
        p = {"layout": layout}
        emit("apply", "bmat", f"list:{label}", [operand(a, "c")[1] for a in arrs], p, "array",
             lambda o, p=p: np.asarray(np.bmat(_bmat_obj(o, p["layout"]))))
    for kind, d in kinds_of(values((2, 2), "float64", 4), ["c_offset", "f", "reversed", "strided_neg", "readonly",
                                                           "bcast"]):
        p = {"layout": [[0, 1]]}
        emit("apply", "bmat", f"list:kind:{kind}", [d, operand(values((2, 1), "float64"), "c")[1]], p, "array",
             lambda o, p=p: np.asarray(np.bmat(_bmat_obj(o, p["layout"]))))
    for label, text, local, glob in [("both", "A,B;C,D", {"A": 0, "B": 1}, {"C": 2, "D": 3}),
                                     ("glob_only", "A B; C D", {}, {"A": 0, "B": 1, "C": 2, "D": 3}),
                                     ("local_shadows", "A,B", {"A": 1}, {"A": 0, "B": 1}),
                                     ("missing", "A,X", {"A": 0}, {"B": 1})]:
        arrs = [values((1, 1), "float64"), values((1, 1), "float64", 1), values((1, 1), "float64", 2),
                values((1, 1), "float64", 3)]
        p = {"string": text, "ldict": local, "gdict": glob}
        emit("apply", "bmat", f"str:{label}", [operand(a, "c")[1] for a in arrs], p, "array",
             lambda o, p=p: np.asarray(np.bmat(p["string"], ldict={k: o[v] for k, v in p["ldict"].items()},
                                               gdict={k: o[v] for k, v in p["gdict"].items()})))


def _bmat_obj(o, layout):
    if layout and isinstance(layout[0], list):
        return [[o[i] for i in row] for row in layout]
    return [o[i] for i in layout]


# =============================================================================================================
# S15-S21: the text formatters
# =============================================================================================================


def gen_text():
    """array2string with every non-default option, format_float_positional / format_float_scientific per float
    width, base_repr, binary_repr, typename, datetime_data."""
    opts = [({}, "default"), ({"separator": ", "}, "sep"), ({"prefix": "x(", "suffix": ")"}, "prefix_suffix"),
            ({"precision": 2}, "precision"), ({"suppress_small": True, "precision": 3}, "suppress"),
            ({"threshold": 5, "edgeitems": 1}, "threshold"), ({"max_line_width": 20}, "linewidth"),
            ({"sign": "+"}, "sign_plus"), ({"sign": " "}, "sign_space"), ({"floatmode": "fixed", "precision": 3},
                                                                          "fixed"),
            ({"floatmode": "unique"}, "unique"), ({"floatmode": "maxprec_equal", "precision": 4}, "maxprec_equal")]
    for dt in ALL13:
        x = values((3, 4), dt, 1)
        if np.dtype(dt).kind == "f":
            x = (x / 3).astype(dt)
        for p, label in opts:
            emit("text", "array2string", f"{dt}:{label}", [operand(x, "c")[1]], p, "text",
                 lambda o, p=p: np.array2string(o[0], **p))
        for kind, d in kinds_of(x, ["f", "c_offset", "reversed", "strided_neg", "bcast", "empty", "empty_view"]):
            emit("text", "array2string", f"{dt}:{kind}", [d], {}, "text", lambda o: np.array2string(o[0]))
        emit("text", "array2string", f"{dt}:zerod", [operand(np.asarray(x.flat[1]), "c")[1]], {}, "text",
             lambda o: np.array2string(o[0]))
        emit("text", "array2string", f"{dt}:zerod_view", [operand(np.asarray(x.flat[6]), "c_offset")[1]], {}, "text",
             lambda o: np.array2string(o[0]))
    for label, x in [("big", np.arange(2000, dtype=np.int64)), ("specials", np.array([np.nan, -np.inf, -0.0, 1e300])),
                     ("small", np.array([1e-20, 1.0])), ("cplx_specials", np.array([complex(np.nan, -0.0), 1j]))]:
        for p, lab in [({}, "default"), ({"threshold": 10, "edgeitems": 2}, "summ"), ({"precision": 3}, "p3")]:
            emit("text", "array2string", f"{label}:{lab}", [operand(x, "c")[1]], p, "text",
                 lambda o, p=p: np.array2string(o[0], **p))

    floats = [0.1, 1.0, 3.25, -2.5, 1e-5, 123456789.125, 1e300, 5e-324, 65504.0, float("nan"), float("inf"), -0.0]
    pos_opts = [({}, "default"), ({"precision": 3}, "p3"), ({"precision": 0}, "p0"), ({"unique": False, "precision": 5},
                                                                                       "nonunique"),
                ({"fractional": False, "precision": 3}, "nonfrac"), ({"trim": "-"}, "trim-"), ({"trim": "0"}, "trim0"),
                ({"trim": "."}, "trimdot"), ({"sign": True}, "sign"), ({"pad_left": 5, "pad_right": 4}, "pad"),
                ({"min_digits": 4}, "mindigits"), ({"precision": -1}, "prec_neg")]
    sci_opts = [({}, "default"), ({"precision": 3}, "p3"), ({"unique": False, "precision": 4}, "nonunique"),
                ({"trim": "-"}, "trim-"), ({"sign": True}, "sign"), ({"pad_left": 4}, "pad"), ({"exp_digits": 4},
                                                                                              "expdigits"),
                ({"min_digits": 3}, "mindigits"), ({"precision": -2}, "prec_neg")]
    for width in ["float16", "float32", "float64"]:
        for v in floats:
            xv = np.asarray(v, dtype=width)
            vlabel = f"{width}:{v!r}"
            for p, label in pos_opts:
                emit("text", "format_float_positional", f"{vlabel}:{label}", [operand(xv, "c")[1]], p, "text",
                     lambda o, p=p: np.format_float_positional(o[0][()], **p))
            for p, label in sci_opts:
                emit("text", "format_float_scientific", f"{vlabel}:{label}", [operand(xv, "c")[1]], p, "text",
                     lambda o, p=p: np.format_float_scientific(o[0][()], **p))
    # The precision cutoff's rounding (float64) under every trim mode: digits that carry through 9s (1.99999), round
    # down onto zeros (0.1001), tie (0.125, 2.675) or sit just below a power of ten (0.0999755859375).
    for v in [1.99999, 0.0995, 9.9999, 999.9996, 0.1001, 0.125, 2.675, 0.0999755859375, 9.999999747378752e-06]:
        xv = np.asarray(v, dtype="float64")
        for prec in [0, 1, 2, 3, 5]:
            for trim in ["k", ".", "0", "-"]:
                p = {"precision": prec, "trim": trim}
                emit("text", "format_float_positional", f"round:{v!r}:p{prec}:{trim}", [operand(xv, "c")[1]], p,
                     "text", lambda o, p=p: np.format_float_positional(o[0][()], **p))
                emit("text", "format_float_scientific", f"round:{v!r}:p{prec}:{trim}", [operand(xv, "c")[1]], p,
                     "text", lambda o, p=p: np.format_float_scientific(o[0][()], **p))

    for num in [0, 1, 255, -255, 2 ** 31, -2 ** 63, 2 ** 64 - 1, 3 ** 50, -(5 ** 40)]:
        for base in [2, 7, 16, 36]:
            for padding in [0, 3]:
                p = {"number": num, "base": base, "padding": padding}
                emit("text", "base_repr", f"{num}:{base}:{padding}", [], p, "text",
                     lambda o, p=p: np.base_repr(p["number"], p["base"], p["padding"]))
    for base in [1, 0, 37, -2]:
        p = {"number": 10, "base": base, "padding": 0}
        emit("text", "base_repr", f"bad_base{base}", [], p, "text",
             lambda o, p=p: np.base_repr(p["number"], p["base"], p["padding"]))
    for num in [0, 5, -5, 127, -128, 2 ** 40, -(2 ** 40), 2 ** 70, -1]:
        for width in [None, 1, 4, 8, 16, 80]:
            p = {"num": num, "width": width}
            emit("text", "binary_repr", f"{num}:{width}", [], p, "text",
                 lambda o, p=p: np.binary_repr(p["num"], width=p["width"]))
    for ch in ["S1", "?", "B", "D", "G", "F", "I", "L", "O", "Q", "S", "U", "V", "b", "c", "d", "f", "g", "h",
               "i", "l", "q", "e", "x", "", "s1"]:
        p = {"char": ch}
        emit("text", "typename", f"char:{ch or 'empty'}", [], p, "text", lambda o, p=p: np.typename(p["char"]))
    for spec in ["M8[ms]", "m8[5s]", "M8", "m8[W]", "M8[10us]", "m8[3D]", "f8", "i4", "M8[Y]", "m8[as]"]:
        p = {"dtype": spec}
        emit("text", "datetime_data", spec, [], p, "text", lambda o, p=p: repr(np.datetime_data(np.dtype(p["dtype"]))))


# =============================================================================================================
# S22-S27: ndarray methods and attributes (tolist, tofile, setfield, base, dtype, shape, device, to_device)
# =============================================================================================================


def _tofile(a, p):
    """NumPy's ndarray.tofile into a temporary file, read back: raw bytes (sep="") as uint8, text as str."""
    fd, path = tempfile.mkstemp(suffix=".bin")
    os.close(fd)
    try:
        a.tofile(path, sep=p["sep"], format=p["format"])
        with open(path, "rb") as f:
            data = f.read()
    finally:
        os.remove(path)
    if p["sep"] == "":
        return np.frombuffer(data, dtype=np.uint8).copy()
    return data.decode("latin-1")


def gen_ndarray():
    """The ndarray members: tolist (Python repr), tofile (raw and text), setfield, base, dtype, shape, device,
    to_device; over every dtype and operand kinds."""
    for dt in ALL13:
        x = values((2, 3), dt, 1)
        # "zerod_view" is a 0-d view at a non-zero offset (x.flat[2] of a buffer), the layout an integer index makes.
        for kind, d in kinds_of(x, VALUE_KINDS + DERIVED_KINDS) + [("zerod", operand(np.asarray(x.flat[2]), "c")[1]),
                                                                    ("zerod_view",
                                                                     operand(np.asarray(x.flat[2]), "c_offset")[1]),
                                                                    ("own", operand(x, "own")[1])]:
            emit("ndarray", "ndarray.tolist", f"{dt}:{kind}", [d], {}, "text", lambda o: repr(o[0].tolist()))
            emit("ndarray", "ndarray.dtype", f"{dt}:{kind}", [d], {}, "dtype", lambda o: o[0].dtype)
            emit("ndarray", "ndarray.shape", f"{dt}:{kind}", [d], {}, "array",
                 lambda o: np.array(o[0].shape, dtype=np.int64))
            emit("ndarray", "ndarray.tofile", f"{dt}:{kind}:raw", [d], {"sep": "", "format": "%s"}, "array",
                 lambda o: _tofile(o[0], {"sep": "", "format": "%s"}))
            if dt in ("int32", "float64", "bool", "uint8"):
                for sep, fmt in [(" ", "%s"), (",", "%.3f"), ("\n", "%d")]:
                    p = {"sep": sep, "format": fmt}
                    emit("ndarray", "ndarray.tofile", f"{dt}:{kind}:{sep!r}:{fmt}", [d], p, "text",
                         lambda o, p=p: _tofile(o[0], p))
        emit("ndarray", "ndarray.device", f"{dt}", [operand(x, "c")[1]], {}, "text", lambda o: o[0].device)
        for kind, d in kinds_of(x, ["c", "f", "reversed", "readonly", "bcast"]):
            emit("ndarray", "ndarray.to_device", f"{dt}:{kind}", [d], {"device": "cpu"}, "array",
                 lambda o: o[0].to_device("cpu"))
    for label, p in [("gpu", {"device": "gpu"}), ("stream", {"device": "cpu", "stream": 1}),
                     ("cuda", {"device": "cuda:0"})]:
        emit("ndarray", "ndarray.to_device", label, [operand(values((3,), "int32"), "c")[1]], p, "array",
             lambda o, p=p: o[0].to_device(p["device"], stream=p.get("stream")))
    for label, x in [("specials", np.array([np.nan, -np.inf, -0.0, 1e-5, 1e16, 0.1])),
                     ("specials_f4", np.array([np.nan, -0.0, 1e-5, 1e16, 0.1], dtype=np.float32)),
                     ("specials_f2", np.array([np.nan, -0.0, 1e-5, 65504, 0.1], dtype=np.float16)),
                     ("cplx", np.array([1 + 2j, complex(-0.0, -1), 0j, complex(np.nan, np.inf), 1e-5j, complex(1e16, 0)])),
                     ("int_extremes", np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max])),
                     ("u64_max", np.array([np.iinfo(np.uint64).max], dtype=np.uint64)),
                     ("deep", values((2, 1, 2, 1, 2), "int16")), ("empty_nested", np.zeros((2, 0, 3)))]:
        emit("ndarray", "ndarray.tolist", label, [operand(x, "c")[1]], {}, "text", lambda o: repr(o[0].tolist()))

    # setfield: write a field of another dtype into the bytes of each element.
    for dt, fields in [("int32", [("int16", 0), ("int16", 2), ("int8", 3), ("uint8", 1)]),
                       ("int64", [("int32", 4), ("float32", 0), ("int16", 6)]),
                       ("float64", [("float32", 4), ("int32", 0)]),
                       ("uint16", [("uint8", 1), ("int8", 0)]),
                       ("complex128", [("float64", 8), ("float64", 0)])]:
        x = values((2, 3), dt, 2)
        for fdt, off in fields:
            for val in [-1, 7, 0.5]:
                p = {"value": val, "dtype": fdt, "offset": off}
                emit("ndarray", "ndarray.setfield", f"{dt}:{fdt}@{off}:{val!r}", [operand(x, "own")[1]], p, "array",
                     lambda o, p=p: _setfield(o[0], p))
        for kind, d in kinds_of(x, ["c_offset", "f", "reversed", "strided"]):
            p = {"value": 3, "dtype": fields[0][0], "offset": fields[0][1]}
            emit("ndarray", "ndarray.setfield", f"{dt}:{kind}", [d], p, "array", lambda o, p=p: _setfield(o[0], p))
    for label, dt, p in [("too_big", "int32", {"value": 1, "dtype": "int16", "offset": 3}),
                         ("neg_offset", "int32", {"value": 1, "dtype": "int16", "offset": -1}),
                         ("wider", "int16", {"value": 1, "dtype": "int64", "offset": 0}),
                         ("readonly", "int32", {"value": 1, "dtype": "int16", "offset": 0})]:
        d = operand(values((3,), dt), "readonly" if label == "readonly" else "own")[1]
        emit("ndarray", "ndarray.setfield", label, [d], p, "array", lambda o, p=p: _setfield(o[0], p))
    p = {"value_operand": 1, "dtype": "int16", "offset": 0}
    emit("ndarray", "ndarray.setfield", "array_value", [operand(values((2, 3), "int32"), "own")[1],
                                                         operand(values((3,), "int16", 4), "c")[1]], p, "array",
         lambda o, p=p: _setfield(o[0], p, o[1]))

    # base: the owner a view of an owner reports (NumPy collapses the chain), or None for the owner itself.
    for dt in ["float64", "int8", "bool", "complex128"]:
        owner = values((12,), dt)
        for label, steps in [("owner", []), ("slice", [["s", "2:8"]]), ("reshape", [["r", [3, 4]]]),
                             ("chain", [["r", [3, 4]], ["s", "1:, ::2"], ["T"]]), ("rev", [["rev"]])]:
            p = {"views": [steps]}
            emit("ndarray", "ndarray.base", f"{dt}:{label}", [operand(owner, "own")[1]], p, "tuple",
                 lambda o, p=p: _base_slots(apply_steps(o[0], p["views"][0])))


def _setfield(a, p, val=None):
    a.setfield(p["value"] if val is None else val, p["dtype"], p["offset"])
    return a


def _base_slots(v):
    return [] if v.base is None else [v.base]


# =============================================================================================================
# S29-S34: the attributes of finfo, iinfo, dtype, ndarray.flags and poly1d
# =============================================================================================================

FINFO_FLOAT = ["eps", "epsneg", "max", "min", "tiny", "smallest_normal", "smallest_subnormal", "resolution"]
FINFO_INT = ["bits", "precision", "maxexp", "minexp"]
DTYPE_SPECS = ALL13 + ["b1", "u2", "f4", "c16", ">i4", "<f8", "=i2", "|u1", ">c16", "M8[ms]", "m8[5s]"]
# Spellings of the finfo / iinfo dtypes beyond the names (char codes, type-code strings, aliases): each must resolve to
# the same machine limits. Platform-dependent C-long codes ('l', 'L', 'long', 'ulong', 'g') are left out on purpose.
FINFO_SPECS = ["float16", "float32", "float64", "complex128", "int32", "bool", "uint8", "half", "e", "f2", "single",
               "f", "f4", "double", "d", "f8", "c16", "cdouble"]
IINFO_SPECS = INTS + ["bool", "float64", "complex128", "i1", "u2", "i8", "u8", "intp", "uintp", "short", "ushort",
                      "byte", "ubyte", "longlong", "ulonglong"]
DTYPE_ATTRS = ["alignment", "base", "byteorder", "char", "descr", "fields", "flags", "hasobject", "isbuiltin",
               "isnative", "itemsize", "kind", "metadata", "name", "names", "ndim", "num", "shape", "str", "subdtype",
               "newbyteorder"]
FLAG_ATTRS = ["aligned", "behaved", "c_contiguous", "carray", "contiguous", "f_contiguous", "farray", "fnc", "forc",
              "fortran", "num", "owndata", "writeable", "writebackifcopy"]


def _dtype_attr_text(dt, attr):
    """The Python repr of a dtype attribute, with strings shown raw (the C# side formats them the same way)."""
    v = dt.newbyteorder() if attr == "newbyteorder" else getattr(dt, attr)
    if isinstance(v, str):
        return v
    return repr(v)


def gen_attributes():
    """finfo / iinfo attributes per dtype (with the refusals), dtype attributes per dtype string, ndarray.flags
    attributes per operand kind, poly1d members."""
    for dt in FINFO_SPECS:
        for attr in FINFO_FLOAT:
            p = {"dtype": dt}
            emit("attrs", f"finfo.{attr}", dt, [], p, "scalar",
                 lambda o, attr=attr, dt=dt: np.float64(getattr(np.finfo(dt), attr)))
        for attr in FINFO_INT:
            p = {"dtype": dt}
            emit("attrs", f"finfo.{attr}", dt, [], p, "scalar",
                 lambda o, attr=attr, dt=dt: np.int64(getattr(np.finfo(dt), attr)))
        emit("attrs", "finfo.dtype", dt, [], {"dtype": dt}, "dtype", lambda o, dt=dt: np.finfo(dt).dtype)
    for dt in IINFO_SPECS:
        p = {"dtype": dt}
        emit("attrs", "iinfo.bits", dt, [], p, "scalar", lambda o, dt=dt: np.int64(np.iinfo(dt).bits))
        emit("attrs", "iinfo.min", dt, [], p, "scalar", lambda o, dt=dt: np.int64(np.iinfo(dt).min))
        emit("attrs", "iinfo.max", dt, [], p, "scalar",
             lambda o, dt=dt: (np.uint64 if np.dtype(dt).kind == "u" else np.int64)(np.iinfo(dt).max))
        emit("attrs", "iinfo.kind", dt, [], p, "text", lambda o, dt=dt: np.iinfo(dt).kind)
        emit("attrs", "iinfo.dtype", dt, [], p, "dtype", lambda o, dt=dt: np.iinfo(dt).dtype)
    for spec in DTYPE_SPECS:
        for attr in DTYPE_ATTRS:
            # A 4- or 8-byte integer's type char and type number follow the C long (int32 is 'l' / 7 on win-amd64, 'i'
            # / 5 on LP64), on NumPy's side and NumSharp's: host-pinned, so they stay out of the portable tier.
            if attr in ("char", "num") and np.dtype(spec).name in PLATFORM_FORMATS:
                continue
            p = {"dtype": spec}
            emit("attrs", f"dtype.{attr}", spec, [], p, "text",
                 lambda o, attr=attr, spec=spec: _dtype_attr_text(np.dtype(spec), attr))
    for dt in ["int32", "float64", "bool", "uint8", "float16", "complex128"]:
        x = values((3, 4), dt)
        for kind, d in kinds_of(x, VALUE_KINDS + DERIVED_KINDS) + [("own", operand(x, "own")[1]),
                                                                    ("zerod", operand(np.asarray(x.flat[0]), "c")[1]),
                                                                    ("zerod_view",
                                                                     operand(np.asarray(x.flat[5]), "c_offset")[1]),
                                                                    ("one_1d", operand(x.reshape(-1)[:1].copy(),
                                                                                       "c")[1])]:
            for attr in FLAG_ATTRS:
                emit("attrs", f"ndarray.flags.{attr}", f"{dt}:{kind}", [d], {}, "scalar",
                     lambda o, attr=attr: (np.int64 if attr == "num" else np.bool_)(getattr(o[0].flags, attr)))
    for dt in ["int64", "float64", "complex128", "int8", "float32"]:
        c = values((4,), dt, 1)
        if dt != "complex128":
            c[0] = 2
        for kind, d in kinds_of(c, ["c", "c_offset", "reversed", "strided_neg"]):
            emit("attrs", "poly1d.coeffs", f"{dt}:{kind}", [d], {}, "array", lambda o: np.poly1d(o[0]).coeffs)
            for attr in ["c", "coef", "coefficients"]:
                emit("attrs", f"poly1d.{attr}", f"{dt}:{kind}", [d], {}, "array",
                     lambda o, attr=attr: getattr(np.poly1d(o[0]), attr))
            for attr in ["order", "o"]:
                emit("attrs", f"poly1d.{attr}", f"{dt}:{kind}", [d], {}, "scalar",
                     lambda o, attr=attr: np.int64(getattr(np.poly1d(o[0]), attr)))
            for m in [0, 1, 2, 5]:
                emit("attrs", "poly1d.deriv", f"{dt}:{kind}:m{m}", [d], {"m": m}, "array",
                     lambda o, m=m: np.poly1d(o[0]).deriv(m).coeffs)
            for m, k in [(1, None), (2, None), (2, [1.0, -2.0]), (1, [3.0])]:
                p = {"m": m, "k": k}
                emit("attrs", "poly1d.integ", f"{dt}:{kind}:m{m}:k{k}", [d], p, "array",
                     lambda o, m=m, k=k: np.poly1d(o[0]).integ(m, k=0 if k is None else k).coeffs)
        for var in [None, "z", "t"]:
            p = {"variable": var}
            emit("attrs", "poly1d.variable", f"{dt}:{var}", [operand(c, "c")[1]], p, "text",
                 lambda o, var=var: np.poly1d(o[0], variable=var).variable)
    for label, c, p in [("leading_zeros", np.array([0.0, 0.0, 1.0, 2.0]), {"m": 1}),
                        ("zero_poly", np.array([0.0]), {"m": 1}), ("deriv_neg", np.array([1.0, 2.0]), {"m": -1}),
                        ("scalar_coeff", np.array([5.0]), {"m": 2})]:
        emit("attrs", "poly1d.deriv", label, [operand(c, "c")[1]], p, "array",
             lambda o, p=p: np.poly1d(o[0]).deriv(p["m"]).coeffs)
    # poly1d.r / poly1d.roots = np.roots(coeffs): only the polynomials whose stripped coefficients have at most one
    # term, so np.roots never builds a companion matrix (eigvals needs a LAPACK backend, which this portable tier does
    # not load): the trailing zeros are the roots, a constant has none, the zero polynomial has none.
    for cname, coeffs in [("const", [5.0]), ("linear0", [3.0, 0.0]), ("pow2", [2.0, 0.0, 0.0]), ("lead0", [0.0, 4.0]),
                          ("lead0pow", [0.0, 0.0, 7.0, 0.0]), ("neg", [-2.5]), ("zero", [0.0]), ("zeros", [0.0, 0.0]),
                          ("pow5", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])]:
        for dt in ["float64", "int64", "complex128", "float32", "int8"]:
            c = np.array(coeffs, dtype=dt)
            for kind, d in kinds_of(c, ["c", "c_offset", "reversed", "strided_neg"]):
                for attr in ["r", "roots"]:
                    emit("attrs", f"poly1d.{attr}", f"{cname}:{dt}:{kind}", [d], {}, "array",
                         lambda o, attr=attr: getattr(np.poly1d(o[0]), attr))


# =============================================================================================================
# S35-S42: the iteration objects (np.broadcast, flatiter, np.nditer), the print and buffer options, ndarray.data
# (the memoryview), dtype.type and np.frompyfunc
# =============================================================================================================

# label -> operand values broadcast together (an empty list is np.broadcast() with no operand: a 0-d broadcast).
BCAST_SETS = [
    ("row_col", [values((3,), "int64", 1), values((2, 1), "int64", 2)]),
    ("three", [values((2, 1, 3), "float64", 1), values((4, 1), "float64", 2), values((3,), "float64", 3)]),
    ("scalar", [np.asarray(np.int32(5)), values((2, 2), "int32")]),
    ("one", [values((2, 3), "int16")]),
    ("mixed", [values((2, 3), "uint8"), values((3,), "complex128", 1)]),
    ("empty", [values((0, 3), "float32"), values((3,), "float32")]),
    ("none", []),
]


def _bcast_after(o, k):
    """np.broadcast(*o) advanced k steps (next(b) k times)."""
    b = np.broadcast(*o)
    for _ in range(k):
        next(b)
    return b


def _bcast_reset(o, k):
    """[index after reset] + the first value tuple after reset (as 0-d arrays; none for an empty broadcast)."""
    b = _bcast_after(o, k)
    b.reset()
    slots = [np.int64(b.index)]
    if b.size:
        slots += [np.asarray(v, dtype=o[i].dtype) for i, v in enumerate(next(b))]
    return slots


def _flat_after(a, k):
    """a.flat advanced k steps (next(f) k times)."""
    f = a.flat
    for _ in range(k):
        next(f)
    return f


# label -> np.nditer keyword arguments (flags / op_flags / op_dtypes / order / casting), as params.
NDITER_CONFIGS = [
    ("plain", {"flags": []}),
    ("multi", {"flags": ["multi_index"]}),
    ("c_index", {"flags": ["c_index"]}),
    ("f_index", {"flags": ["f_index"]}),
    ("extloop", {"flags": ["external_loop"]}),
    ("order_c", {"flags": [], "order": "C"}),
    ("order_f", {"flags": ["multi_index"], "order": "F"}),
    ("buffered", {"flags": ["buffered"], "op_dtypes": ["float64"], "casting": "safe"}),
    ("ranged", {"flags": ["ranged"]}),
]


def _nditer(o, p):
    """np.nditer over the operands with the case's keyword params."""
    kw = {"flags": list(p.get("flags", [])), "order": p.get("order", "K"), "casting": p.get("casting", "safe")}
    if p.get("op_dtypes") is not None:
        kw["op_dtypes"] = list(p["op_dtypes"]) * len(o)
    if p.get("op_flags") is not None:
        kw["op_flags"] = [list(f) for f in p["op_flags"]]
    if p.get("buffersize"):
        kw["buffersize"] = p["buffersize"]
    return np.nditer(list(o) if len(o) > 1 else o[0], **kw)


def _nd_values(it):
    """nditer.value as tuple slots (NumPy returns a bare array for one operand): copies, so they outlive the iterator."""
    v = it.value
    return [np.array(x, copy=True) for x in (v if isinstance(v, tuple) else (v,))]


def _nditer_attr(o, p):
    """One np.nditer member after the case's steps: the value NumPy returns, shaped as the case's result kind."""
    it = _nditer(o, p)
    with it:
        for _ in range(p.get("steps", 0)):
            it.iternext()
        # "next": elements consumed through the Python iteration protocol (NumPy's __next__ advances ON ENTRY: after k
        # calls the cursor is at element k - 1, the one last returned).
        for _ in range(p.get("next", 0)):
            next(it)
        attr = p["attr"]
        if attr == "iternext":
            return np.bool_(it.iternext())
        if attr == "value":
            return _nd_values(it)
        if attr in ("operands", "itviews"):
            return [np.array(x, copy=True) for x in getattr(it, attr)]
        if attr == "copy":
            c = it.copy()
            return [np.int64(c.iterindex)] + _nd_values(c)
        if attr == "reset":
            it.reset()
            return [np.int64(it.iterindex)] + _nd_values(it)
        if attr == "remove_axis":
            it.remove_axis(p["axis"])
            return np.array(it.shape, dtype=np.int64)
        if attr == "remove_multi_index":
            # The value at the first four positions after the removal shows the order the iterator then follows.
            it.remove_multi_index()
            slots = [np.bool_(it.has_multi_index), np.array(it.shape, dtype=np.int64)]
            for _ in range(4):
                slots += _nd_values(it)
                it.iternext()
            return slots
        if attr == "enable_external_loop":
            it.enable_external_loop()
            return _nd_values(it)
        if attr == "shape":
            return np.array(it.shape, dtype=np.int64)
        if attr == "multi_index":
            return np.array(it.multi_index, dtype=np.int64)
        if attr in ("iterrange", "dtypes"):
            return repr(getattr(it, attr))
        if attr in ("finished", "has_index", "has_multi_index", "has_delayed_bufalloc", "iterationneedsapi"):
            return np.bool_(getattr(it, attr))
        return np.int64(getattr(it, attr))  # ndim, nop, itersize, iterindex


# The configs the dtype variants of the C operand run under (the buffered float64 cast would refuse complex).
DTYPE_CONFIGS = {"plain", "multi", "extloop", "order_f"}

NDITER_KINDS = {"iternext": "scalar", "value": "tuple", "operands": "tuple", "itviews": "tuple", "copy": "tuple",
                "reset": "tuple", "remove_axis": "array", "remove_multi_index": "tuple", "enable_external_loop": "tuple",
                "shape": "array", "iterrange": "text", "dtypes": "text", "multi_index": "array"}

# The print options NumSharp's set_printoptions / printoptions take, with values NumPy accepts and refuses.
PRINT_OPTS = [({"precision": 3}, "p3"), ({"threshold": 5, "edgeitems": 1}, "summ"), ({"linewidth": 20}, "lw20"),
              ({"suppress": True}, "suppress"), ({"nanstr": "NaN", "infstr": "Inf"}, "naninf"), ({"sign": "+"}, "sign+"),
              ({"sign": " "}, "sign_sp"), ({"floatmode": "fixed", "precision": 2}, "fixed"),
              ({"floatmode": "unique"}, "unique"), ({"floatmode": "maxprec_equal", "precision": 3}, "maxprec_eq"),
              ({"precision": 0}, "p0"), ({"precision": -1}, "p_neg"), ({"sign": "x"}, "sign_bad"),
              ({"floatmode": "bogus"}, "fm_bad"), ({"threshold": 3, "edgeitems": 0}, "edge0")]
PRINT_KEYS = ["precision", "threshold", "edgeitems", "linewidth", "suppress", "nanstr", "infstr", "sign", "floatmode",
              "legacy", "formatter", "override_repr"]

# name -> (nin, nout, NumPy callable). OpRegistry.Surface.FromPyFunc maps each name to the same C# delegate over doubles.
FROMPY_FUNCS = {
    # float(): NumSharp's delegate takes doubles, so an int element is a double there (-float(0) is -0.0, -0 is 0).
    "add": (2, 1, lambda x, y: float(x) + float(y)),
    "neg": (1, 1, lambda x: -float(x)),
    "addmul": (2, 2, lambda x, y: (float(x) + float(y), float(x) * float(y))),
}

MEMVIEW_ATTRS = ["tobytes", "itemsize", "ndim", "nbytes", "readonly", "shape", "strides", "c_contiguous",
                 "f_contiguous", "contiguous", "hex", "format"]
MEMVIEW_KINDS = {"tobytes": "array", "shape": "array", "strides": "array", "hex": "text", "format": "text",
                 "readonly": "scalar", "c_contiguous": "scalar", "f_contiguous": "scalar", "contiguous": "scalar"}
# The struct codes of these dtypes are platform-dependent ('l' is a C long), so their memoryview.format is host-pinned.
PLATFORM_FORMATS = {"int32", "uint32", "int64", "uint64"}


def _memview_attr(a, attr):
    m = a.data
    if attr == "tobytes":
        return np.frombuffer(m.tobytes(), dtype=np.uint8).copy()
    if attr in ("shape", "strides"):
        return np.array(getattr(m, attr), dtype=np.int64)
    if attr == "hex":
        return m.hex()
    if attr == "format":
        return m.format
    if attr in ("readonly", "c_contiguous", "f_contiguous", "contiguous"):
        return np.bool_(getattr(m, attr))
    return np.int64(getattr(m, attr))


def gen_objects():
    """np.broadcast / flatiter / np.nditer members after k steps over operand kinds, set_printoptions /
    printoptions / get_printoptions, setbufsize / getbufsize, ndarray.data, dtype.type and np.frompyfunc."""
    # ---- np.broadcast ------------------------------------------------------------------------------------------
    for label, vals in BCAST_SETS:
        descs = [operand(v, "c")[1] for v in vals]
        for attr in ["nd", "ndim", "size", "numiter"]:
            emit("objects", f"broadcast.{attr}", label, descs, {}, "scalar",
                 lambda o, attr=attr: np.int64(getattr(np.broadcast(*o), attr)))
        size = np.broadcast(*np_ops(descs)).size
        for k in sorted({0, 1, size // 2, size} - ({1} if size == 0 else set())):
            p = {"steps": k}
            emit("objects", "broadcast.index", f"{label}:k{k}", descs, p, "scalar",
                 lambda o, k=k: np.int64(_bcast_after(o, k).index))
            emit("objects", "broadcast.reset", f"{label}:k{k}", descs, p, "tuple", lambda o, k=k: _bcast_reset(o, k))
            if vals:
                emit("objects", "broadcast.iters", f"{label}:k{k}", descs, p, "tuple",
                     lambda o, k=k: [np.array(list(it), dtype=o[i].dtype)
                                     for i, it in enumerate(_bcast_after(o, k).iters)])
    x = values((2, 3), "float64", 2)
    for kind, d in kinds_of(x, VALUE_KINDS + ["bcast", "empty_view"]):
        descs = [d, operand(values((3,), "float64", 3), "c")[1]]
        emit("objects", "broadcast.iters", f"kind:{kind}", descs, {"steps": 0}, "tuple",
             lambda o: [np.array(list(it), dtype=o[i].dtype) for i, it in enumerate(np.broadcast(*o).iters)])
        emit("objects", "broadcast.size", f"kind:{kind}", descs, {}, "scalar", lambda o: np.int64(np.broadcast(*o).size))

    # ---- flatiter ------------------------------------------------------------------------------------------------
    for dt in ["int16", "float64", "complex128", "bool"]:
        x = values((2, 3), dt, 1)
        for kind, d in kinds_of(x, VALUE_KINDS + DERIVED_KINDS) + [
                ("zerod", operand(np.asarray(x.flat[2]), "c")[1]),
                ("zerod_view", operand(np.asarray(x.flat[2]), "c_offset")[1])]:
            n = rl.rebuild(d).size
            for k in sorted({0, 1, n // 2, n} - ({1} if n == 0 else set())):
                p = {"steps": k}
                emit("objects", "flatiter.index", f"{dt}:{kind}:k{k}", [d], p, "scalar",
                     lambda o, k=k: np.int64(_flat_after(o[0], k).index))
                emit("objects", "flatiter.coords", f"{dt}:{kind}:k{k}", [d], p, "text",
                     lambda o, k=k: repr(_flat_after(o[0], k).coords))
            emit("objects", "flatiter.copy", f"{dt}:{kind}", [d], {}, "array", lambda o: o[0].flat.copy())
            emit("objects", "flatiter.base", f"{dt}:{kind}", [d], {}, "array", lambda o: o[0].flat.base)

    # ---- np.nditer -----------------------------------------------------------------------------------------------
    x = values((2, 3), "int32", 4)
    operand_sets = [(f"one:{kind}", [d]) for kind, d in kinds_of(x, ["c", "f", "reversed", "strided", "bcast",
                                                                      "c_offset"])]
    operand_sets.append(("pair", [operand(x, "c")[1], operand(values((3,), "int32", 5), "c")[1]]))
    operand_sets.append(("pair_f", [operand(x, "f")[1], operand(values((2, 1), "int16", 6), "c")[1]]))
    # The C operand in other dtypes (one:<dtype>), under the configs that need no cast (DTYPE_CONFIGS).
    operand_sets += [(f"one:{dt}", [operand(values((2, 3), dt, 7), "c")[1]])
                     for dt in ["bool", "uint8", "float16", "float64", "complex128", "int64"]]
    for set_label, descs in operand_sets:
        for cfg_label, cfg in NDITER_CONFIGS:
            if set_label.split(":")[-1] in ALL13 and cfg_label not in DTYPE_CONFIGS:
                continue
            label = f"{set_label}:{cfg_label}"
            multi = "multi_index" in cfg["flags"]
            buffered = "buffered" in cfg["flags"]
            for attr in ["ndim", "nop", "shape", "itersize", "iterrange", "has_index", "has_multi_index",
                         "has_delayed_bufalloc", "iterationneedsapi", "dtypes", "operands"]:
                p = {**cfg, "attr": attr}
                emit("objects", f"nditer.{attr}", label, descs, p, NDITER_KINDS.get(attr, "scalar"),
                     lambda o, p=p: _nditer_attr(o, p))
            if not buffered:
                p = {**cfg, "attr": "itviews"}
                emit("objects", "nditer.itviews", label, descs, p, "tuple", lambda o, p=p: _nditer_attr(o, p))
            for k in [0, 1, 3, 100]:
                for attr in ["iterindex", "finished", "value", "iternext", "copy", "reset"]:
                    if attr in ("value", "copy") and k == 100:
                        continue  # past the end: NumPy's value read is its own error, covered by close below
                    p = {**cfg, "attr": attr, "steps": k}
                    emit("objects", f"nditer.{attr}", f"{label}:k{k}", descs, p, NDITER_KINDS.get(attr, "scalar"),
                         lambda o, p=p: _nditer_attr(o, p))
            if multi:
                for axis in [0, 1]:
                    p = {**cfg, "attr": "remove_axis", "axis": axis}
                    emit("objects", "nditer.remove_axis", f"{label}:ax{axis}", descs, p, "array",
                         lambda o, p=p: _nditer_attr(o, p))
                p = {**cfg, "attr": "remove_multi_index"}
                emit("objects", "nditer.remove_multi_index", label, descs, p, "tuple", lambda o, p=p: _nditer_attr(o, p))
            elif cfg_label in ("plain", "order_c"):
                p = {**cfg, "attr": "enable_external_loop"}
                emit("objects", "nditer.enable_external_loop", label, descs, p, "tuple",
                     lambda o, p=p: _nditer_attr(o, p))
    # refusals and the closed / delayed iterator
    single = [operand(x, "c")[1]]
    for label, p in [("remove_axis_no_multi", {"flags": [], "attr": "remove_axis", "axis": 0}),
                     ("ext_with_multi", {"flags": ["multi_index"], "attr": "enable_external_loop"}),
                     ("delayed_value", {"flags": ["buffered", "delay_bufalloc"], "op_dtypes": ["float64"],
                                        "attr": "value"}),
                     ("delayed_reset", {"flags": ["buffered", "delay_bufalloc"], "op_dtypes": ["float64"],
                                        "attr": "reset"}),
                     ("delayed_flag", {"flags": ["buffered", "delay_bufalloc"], "op_dtypes": ["float64"],
                                       "attr": "has_delayed_bufalloc"})]:
        emit("objects", f"nditer.{p['attr']}", label, single, p, NDITER_KINDS.get(p["attr"], "scalar"),
             lambda o, p=p: _nditer_attr(o, p))
    for after in ["iternext", "ndim", "value", "iterindex"]:
        p = {"flags": [], "after": after}
        emit("objects", "nditer.close", f"then:{after}", single, p,
             {"iternext": "scalar", "value": "tuple"}.get(after, "scalar"), lambda o, p=p: _nditer_closed(o, p))
    # The iteration protocol: k next() calls (C#: k MoveNext of the enumerator), then iterindex / value / multi_index.
    proto_vals = np.arange(6, dtype=np.float32).reshape(2, 3)
    for cfg_label, cfg in [("plain", {"flags": []}), ("multi", {"flags": ["multi_index"]}),
                           ("buffered", {"flags": ["buffered"], "op_dtypes": ["float64"], "casting": "same_kind"})]:
        for k in [1, 2, 3, 6]:
            for attr in ["iterindex", "value"] + (["multi_index"] if cfg_label == "multi" else []):
                p = {**cfg, "next": k, "attr": attr}
                emit("objects", f"nditer.{attr}", f"protocol:{cfg_label}:next{k}", [operand(proto_vals, "c")[1]], p,
                     NDITER_KINDS.get(attr, "scalar"), lambda o, p=p: _nditer_attr(o, p))
    # close() resolves the write-backs: a copy (updateifcopy) reaches the operand only at close, a buffered operand by the
    # end of the loop, a plain readwrite one directly. Each config writes x * 2 + 1 through the iterator and records the
    # operand after the loop ("before" close) and after close() — called twice (NumPy allows it).
    wb_vals = np.arange(6, dtype=np.float32).reshape(2, 3)
    for cfg_label, cfg, vals in [
            ("updateifcopy", {"flags": [], "op_flags": [["readwrite", "updateifcopy"]], "op_dtypes": ["float64"],
                              "casting": "same_kind"}, wb_vals),
            ("buffered", {"flags": ["buffered"], "op_flags": [["readwrite"]], "op_dtypes": ["float64"],
                          "casting": "same_kind"}, wb_vals),
            ("buffered_ext", {"flags": ["buffered", "external_loop"], "op_flags": [["readwrite"]],
                              "op_dtypes": ["float64"], "casting": "same_kind", "buffersize": 4}, wb_vals),
            ("plain", {"flags": [], "op_flags": [["readwrite"]]}, wb_vals),
            # A plain readwrite iterator over other dtypes: no copy, no cast, the writes land directly.
            ("plain_f8", {"flags": [], "op_flags": [["readwrite"]]}, wb_vals.astype(np.float64)),
            ("plain_i8", {"flags": [], "op_flags": [["readwrite"]]}, wb_vals.astype(np.int64)),
            ("plain_i2", {"flags": [], "op_flags": [["readwrite"]]}, wb_vals.astype(np.int16)),
            ("plain_u1", {"flags": [], "op_flags": [["readwrite"]]}, wb_vals.astype(np.uint8)),
            ("int_unsafe", {"flags": [], "op_flags": [["readwrite", "updateifcopy"]], "op_dtypes": ["float64"],
                            "casting": "unsafe"}, np.arange(6, dtype=np.int32).reshape(2, 3)),
            ("int_same_kind", {"flags": [], "op_flags": [["readwrite", "updateifcopy"]], "op_dtypes": ["float64"],
                               "casting": "same_kind"}, np.arange(6, dtype=np.int32).reshape(2, 3))]:
        for kind, d in kinds_of(vals, ["c", "f", "reversed", "strided_offset", "c_offset", "readonly"]):
            for when in ["before", "after"]:
                p = {**cfg, "writeback": when}
                emit("objects", "nditer.close", f"writeback:{cfg_label}:{kind}:{when}", [d], p, "array",
                     lambda o, p=p: _nditer_writeback(o, p))

    # ---- print options -------------------------------------------------------------------------------------------
    arrays = [("f8", np.array([1 / 3, 1e-9, np.nan, np.inf, -2.5, 1e5])), ("i4", np.arange(12, dtype=np.int32)),
              ("c16", np.array([1 + 1j / 3, complex(np.nan, 1), -2j])), ("f4_2d", (np.arange(6, dtype=np.float32) / 7)
                                                                         .reshape(2, 3))]
    for alabel, arr in arrays:
        d = [operand(arr, "c")[1]]
        for opts, olabel in PRINT_OPTS:
            emit("print", "set_printoptions", f"{alabel}:{olabel}", d, {"opts": opts}, "text",
                 lambda o, opts=opts: _with_set_printoptions(opts, lambda: np.array2string(o[0])))
            emit("print", "printoptions", f"{alabel}:{olabel}", d, {"opts": opts, "phase": "inside"}, "text",
                 lambda o, opts=opts: _in_printoptions(opts, lambda: np.array2string(o[0])))
        emit("print", "printoptions", f"{alabel}:restored", d, {"opts": {"precision": 2, "sign": "+"},
                                                               "phase": "after"}, "text",
             lambda o: _after_printoptions({"precision": 2, "sign": "+"}, lambda: np.array2string(o[0])))
    for opts, olabel in [({}, "default")] + PRINT_OPTS[:11]:
        for key in PRINT_KEYS:
            emit("print", "get_printoptions", f"{olabel}:{key}", [], {"opts": opts, "key": key}, "text",
                 lambda o, opts=opts, key=key: _in_printoptions(opts, lambda: repr(np.get_printoptions()[key])))
        emit("print", "get_printoptions", f"{olabel}:keys", [], {"opts": opts, "key": None}, "text",
             lambda o, opts=opts: _in_printoptions(opts, lambda: repr(sorted(np.get_printoptions()))))

    # ---- buffer size ---------------------------------------------------------------------------------------------
    for n in [16, 4096, 8192, 10_000_000, 10_000_016, 4, 17, -1, 0, 8, 160]:
        emit("print", "setbufsize", f"n{n}", [], {"size": n}, "scalar", lambda o, n=n: _with_bufsize(n, lambda old: old))
        emit("print", "getbufsize", f"after{n}", [], {"size": n}, "scalar",
             lambda o, n=n: _with_bufsize(n, lambda old: np.int64(np.getbufsize())))
    emit("print", "getbufsize", "default", [], {"size": None}, "scalar", lambda o: np.int64(np.getbufsize()))

    # ---- ndarray.data (the memoryview) ---------------------------------------------------------------------------
    for dt in ALL13:
        x = values((2, 3), dt, 3)
        for kind, d in kinds_of(x, ["c", "c_offset", "f", "reversed", "strided", "strided_neg", "bcast", "readonly",
                                    "empty", "empty_view"]) + [("zerod", operand(np.asarray(x.flat[1]), "c")[1]),
                                                               ("zerod_view",
                                                                operand(np.asarray(x.flat[4]), "c_offset")[1])]:
            for attr in MEMVIEW_ATTRS:
                if attr == "format" and dt in PLATFORM_FORMATS:
                    continue
                emit("ndarray", "ndarray.data", f"{dt}:{kind}:{attr}", [d], {"attr": attr},
                     MEMVIEW_KINDS.get(attr, "scalar"), lambda o, attr=attr: _memview_attr(o[0], attr))

    # ---- dtype.type ----------------------------------------------------------------------------------------------
    for spec in DTYPE_SPECS:
        emit("attrs", "dtype.type", spec, [], {"dtype": spec}, "text", lambda o, spec=spec: repr(np.dtype(spec).type))

    # ---- np.frompyfunc -------------------------------------------------------------------------------------------
    for dt in ["float64", "int32", "float32", "int8", "uint8", "int64", "float16"]:
        a = values((2, 3), dt, 1)
        b = values((3,), dt, 2)
        for name, (nin, nout, f) in FROMPY_FUNCS.items():
            kind_list = kinds_of(a, ["c", "f", "reversed", "strided", "bcast", "empty"]) + [
                ("zerod", operand(np.asarray(a.flat[1]), "c")[1])]
            for kind, d in kind_list:
                descs = [d] if nin == 1 else [d, operand(b if rl.rebuild(d).ndim else np.asarray(b[0]), "c")[1]]
                p = {"func": name, "nin": nin, "nout": nout}
                emit("objects", "frompyfunc", f"{dt}:{name}:{kind}", descs, p, "tuple" if nout > 1 else "array",
                     lambda o, f=f, nin=nin, nout=nout: _frompy(f, nin, nout, o))


def gen_aliases():
    """numpy.cumulative_sum / cumulative_prod and numpy.shape (the family keeps its first name: the inventory once
    credited them through np.cumsum / np.cumprod and NDArray.shape; NumSharp has the three functions since 2026-11-11):
    every dtype and operand kind, the axis forms, include_initial on a 1-D input, dtype= and the refusals. The 2-D
    include_initial rows are gen_cumulative_initial's (emitted last, so the earlier case ids keep their numbers)."""
    for op, fn in [("cumulative_sum", np.cumulative_sum), ("cumulative_prod", np.cumulative_prod)]:
        for dt in ALL13:
            x1 = values((5,), dt, 1, lo=-2, hi=3)
            x2 = values((2, 3), dt, 2, lo=-2, hi=3)
            for kind, d in kinds_of(x1, ["c", "c_offset", "reversed", "strided", "strided_neg", "readonly",
                                         "scalar_bcast", "empty", "empty_view"]):
                emit("aliases", op, f"{dt}:1d:{kind}", [d], {"axis": None}, "array", lambda o, fn=fn: fn(o[0]))
            for kind, d in kinds_of(x2, ["c", "f", "reversed", "strided", "bcast"]):
                for axis in [0, 1, -1]:
                    emit("aliases", op, f"{dt}:2d:{kind}:ax{axis}", [d], {"axis": axis}, "array",
                         lambda o, fn=fn, axis=axis: fn(o[0], axis=axis))
            emit("aliases", op, f"{dt}:2d:noaxis", [operand(x2, "c")[1]], {"axis": None}, "array",
                 lambda o, fn=fn: fn(o[0]))
            emit("aliases", op, f"{dt}:zerod", [operand(np.asarray(x1[1]), "c")[1]], {"axis": None}, "array",
                 lambda o, fn=fn: fn(o[0]))
            emit("aliases", op, f"{dt}:include_initial", [operand(x1, "c")[1]], {"axis": None, "include_initial": True},
                 "array", lambda o, fn=fn: fn(o[0], include_initial=True))
        for req in ["float32", "int64", "complex128", "int8", "bool"]:
            emit("aliases", op, f"dtype={req}", [operand(values((5,), "int32", 3), "c")[1]],
                 {"axis": None, "dtype": req}, "array", lambda o, fn=fn, req=req: fn(o[0], dtype=req))
        emit("aliases", op, "axis_oob", [operand(values((5,), "int32", 3), "c")[1]], {"axis": 1}, "array",
             lambda o, fn=fn: fn(o[0], axis=1))
    for dt in ALL13:
        x = values((2, 3), dt, 4)
        for kind, d in kinds_of(x, ["c", "f", "strided", "bcast", "empty", "empty_view"]) + [
                ("zerod", operand(np.asarray(x.flat[1]), "c")[1])]:
            emit("aliases", "shape", f"{dt}:{kind}", [d], {}, "array",
                 lambda o: np.array(np.shape(o[0]), dtype=np.int64))


def gen_cumulative_initial():
    """numpy.cumulative_sum / cumulative_prod with include_initial along every axis of a 2-D operand, in every dtype and
    2-D kind: the identity block NumPy concatenates in front (full_like + concat), the route gen_aliases' 1-D
    include_initial row does not reach. Its own section, emitted after every other, so adding it renumbered no
    existing case (API-parity batch 1, 2026-11-11)."""
    for op, fn in [("cumulative_sum", np.cumulative_sum), ("cumulative_prod", np.cumulative_prod)]:
        for dt in ALL13:
            x2 = values((2, 3), dt, 2, lo=-2, hi=3)
            for kind, d in kinds_of(x2, ["c", "f", "reversed", "strided", "bcast"]):
                for axis in [0, 1, -1]:
                    emit("aliases", op, f"{dt}:2d:{kind}:ax{axis}:initial", [d], {"axis": axis, "include_initial": True},
                         "array", lambda o, fn=fn, axis=axis: fn(o[0], axis=axis, include_initial=True))


def gen_ndim():
    """numpy.ndim(a) over every dtype and the operand kinds of the shape rows (a 0-d operand included): the rank as an
    int64 0-d result. Emitted after every other section, so adding it renumbered no existing case (API-parity batch 1,
    2026-11-11, when NumSharp gained np.ndim)."""
    for dt in ALL13:
        x = values((2, 3), dt, 4)
        for kind, d in kinds_of(x, ["c", "f", "strided", "bcast", "empty", "empty_view"]) + [
                ("zerod", operand(np.asarray(x.flat[1]), "c")[1])]:
            emit("aliases", "ndim", f"{dt}:{kind}", [d], {}, "array", lambda o: np.array(np.ndim(o[0]), dtype=np.int64))


def _frompy(f, nin, nout, o):
    """np.frompyfunc's object result(s) as float64 arrays (NumSharp's typed analog returns the delegate's double)."""
    r = np.frompyfunc(f, nin, nout)(*o)
    if nout == 1:
        return np.asarray(r).astype(np.float64)
    return [np.asarray(x).astype(np.float64) for x in r]


def _nditer_closed(o, p):
    """np.nditer closed, then one member read: NumPy's answer for a closed iterator."""
    it = _nditer(o, p)
    it.close()
    after = p["after"]
    if after == "iternext":
        return np.bool_(it.iternext())
    if after == "value":
        return _nd_values(it)
    return np.int64(getattr(it, after))


def _nditer_writeback(o, p):
    """np.nditer over the operand with the case's params, x[...] = x * 2 + 1 for every element (or chunk), then the
    operand copied after the loop (writeback "before" close) or after close() called twice (writeback "after")."""
    it = _nditer(o, p)
    for x in it:
        x[...] = x * 2 + 1
    if p["writeback"] == "before":
        snap = np.array(o[0], copy=True)
        it.close()
        return snap
    it.close()
    it.close()
    return np.array(o[0], copy=True)


def _with_set_printoptions(opts, fn):
    """np.set_printoptions(**opts), then fn(), the previous options restored either way."""
    with np.printoptions():
        np.set_printoptions(**opts)
        return fn()


def _in_printoptions(opts, fn):
    """fn() inside np.printoptions(**opts)."""
    with np.printoptions(**opts):
        return fn()


def _after_printoptions(opts, fn):
    """fn() after a np.printoptions(**opts) block has exited (the options it set must be gone)."""
    with np.printoptions(**opts):
        pass
    return fn()


def _with_bufsize(n, fn):
    """np.setbufsize(n) (its return value handed to fn as a 0-d int64), then the previous size restored."""
    prev = np.getbufsize()
    try:
        old = np.setbufsize(n)
        return fn(np.int64(old))
    finally:
        np.setbufsize(prev)


# =============================================================================================================
# Carving (filled from the replay of the uncarved matrix)
# =============================================================================================================

# gap id -> description. FuzzCorpusTests.Surface.cs replays gaps/surface_gaps.jsonl under [TestCategory("OpenBugs")].
# When a gap is fixed, drop its rule and regenerate.
# Redrawn 2026-10-12, when branch strings was rebased onto journey4: its fixes made SU1 (axis normalization), SU25-SU34,
# SU41 and SU42 (np.nditer's descriptors, construction checks and iteration protocol) and SU40 match NumPy, and
# SU4 for the 'auto' / 'fd' estimators; those rules are dropped (the replay of the gap file found which).
# Redrawn 2026-10-18: the port of NumPy's dragon4.c (unit 8 of docs/plans/numpy-polynomial-remaining-compute.md) made
# SU6-SU9, SU18 and SU19 (np.format_float_positional / np.format_float_scientific) match NumPy; their rule and its
# model of the old double-only formatter are dropped. SU5 (np.apply_along_axis over a stride-0 view at an offset) went
# with them: 287c3e2e's ClampToBuffer in UnmanagedStorage.GetData fixed it, and the gap replay reported its 4 cases
# matching.
# SU38 (np.cumsum / np.cumprod into a complex128 dtype= over an integer input) matches NumPy since 2026-10-24: the scan
# kernels cast the input to a float16 / complex128 accumulator first (DefaultEngine.ScanElementwiseFlat / ReduceCumAdd).
# SU39 (np.cumsum(x, dtype=bool)) was fixed by f44c9579 (NumPy's bool loop, logical or); the gap replay reported its
# case matching. Both rules are dropped.
# SU2 (np.linalg.cross over operands that cannot broadcast) matches NumPy since 2026-10-26: np.linalg.cross is NumPy's
# length check and then np.cross (_core_cross), whose broadcast_shapes refusal is NumPy's text. Its rule is dropped.
# The gap replay of that day found SU3 (complex histogram edges) and SU4 (the estimators over complex data) matching
# NumPy too, fixed by 98ea7bcf (np.histogram's complex data meet NumPy's equal-width statements in complex128); their
# rules are dropped.
# SU35 (the dtype name 'cdouble') matches NumPy since branch strings merged journey4 (f87de210, 2026-10-31): journey4's
# np.dtype reads a name by the whole string, as NumPy's typeDict (0a96ddba), so 'cdouble' is complex128. Its rule is
# dropped: the 'cdouble' cell of finfo.minexp falls to SU12 (complex128's minexp), the other twelve attributes are kept.
# SU36 (include_initial) and SU37 (an N-D input without axis) match NumPy since NumSharp has np.cumulative_sum /
# np.cumulative_prod themselves (API-parity batch 1, 2026-11-11: NumPy's _cumulative_func, no longer the np.cumsum /
# np.cumprod alias). Their rules are dropped; the rows replay the real functions.
# SU11 (finfo's refusal of a dtype that is not inexact), SU12 (minexp one too high), SU14 (float32 tiny /
# smallest_normal not exactly 2**-126) and SU16 (iinfo's float text naming the dtype) match NumPy since API-parity
# batch 7 (2026-11-12: finfo / iinfo raise NumPy's ValueError texts, minexp is NumPy's, float32's smallest normal is
# exact) and the NumPy 2.5.4 bump (finfo's text is NumPy 2.5's "data type dtype('int32') not compatible with
# finfo"). Their rules are dropped.
GAPS = {
    "SU40": "NumPy's matching-dtype ufunc.at fast path can write through a read-only array. NumSharp checks writeability "
            "before writing, even when the indexed kernel would work without buffering.",
    "SU10": "ndarray.setfield with a Python int outside the field dtype's range wraps it (-1 into a uint8 field is "
            "255); NumPy raises OverflowError 'Python integer -1 out of bounds for uint8'",
    "SU13": "np.finfo(float16 / float32).resolution is the decimal 10**-precision as a double; NumPy's is that value "
            "rounded to the dtype (np.float32(1e-06) == 9.99999997e-07)",
    "SU15": "np.iinfo(bool) returns an iinfo; NumPy raises ValueError \"Invalid integer data type 'b'.\"",
    "SU20": "np.broadcast(...).iters are independent iterators that start at element 0; NumPy's share the broadcast's "
            "cursor, so after k steps of the broadcast they yield the remaining size - k elements",
    "SU21": "np.get_printoptions() lacks NumPy's 'formatter' and 'override_repr' keys (both None by default): reading "
            "them throws KeyNotFoundException, and the key list differs",
    "SU22": "np.set_printoptions / np.printoptions refuse precision=-1 at once; NumPy stores it and raises 'precision "
            "must be >= 0' only when it formats a float, so an integer array prints",
    "SU23": "array2string with edgeitems=0 under summarization picks the float format from the last element only; "
            "NumPy's _leading_trailing(a, 0) takes a[-0:] (the whole array), so 1e-9 and 1e5 make it scientific",
    "SU24": "dtype.type of a datetime64 / timedelta64 descriptor is null (no CLR element type before Stage C); NumPy's "
            "is numpy.datetime64 / numpy.timedelta64",
}

def _edge0_model(a, opts):
    """NumSharp's array2string of a 1-D array under threshold / edgeitems=0 summarization, modelled: '[... ' + the
    format of the LAST element alone (NumPy's text for a 2-D array or no summarization is returned as NumSharp's)."""
    if a.ndim != 1 or a.size <= opts.get("threshold", 1000):
        return None
    return "[... " + np.array2string(a[-1:])[1:]


def _gap_of(case):
    """The documented gap a case falls into (a GAPS id), or None when NumSharp is expected to match NumPy.

    Parameters:
        case: the finished case.

    Returns:
        A GAPS id or None.

    Notes:
        Every rule is exact: it names precisely the cases NumSharp gets wrong today (checked by replaying the uncarved
        matrix), so a fix shows up as a gap whose carved cases all match NumPy.
    """
    op, p, err = case["op"], case["params"], case.get("error")
    if case["layout"].startswith("surface:ufunc_indexed:") and ":readonly:" in case["layout"] and not err:
        return "SU40"
    # finfo / iinfo take dtype SPELLINGS ('half', 'f4', 'intp', ...): the rules key on the dtype they name. The
    # scalar-type section's finfo / iinfo cases name a scalar CLASS instead (params sctype / sctype_of) and no rule
    # carves them.
    if op.startswith(("finfo.", "iinfo.")) and "dtype" not in p:
        return None
    dt = np.dtype(p["dtype"]).name if op.startswith(("finfo.", "iinfo.")) else p.get("dtype")
    if op == "ndarray.setfield" and err and err["type"] == "OverflowError":
        return "SU10"
    if op.startswith("finfo."):
        if op == "finfo.resolution" and dt in ("float16", "float32"):
            return "SU13"
    if op.startswith("iinfo.") and err and dt == "bool":
        return "SU15"
    if op == "broadcast.iters" and p.get("steps", 0) > 0:
        return "SU20"
    if op == "get_printoptions" and p["key"] in (None, "formatter", "override_repr"):
        return "SU21"
    if op in ("set_printoptions", "printoptions") and not err:
        opts = p["opts"]
        if opts.get("precision", 0) < 0:
            return "SU22"
        if opts.get("edgeitems") == 0 and p.get("phase") != "after":
            model = _edge0_model(rl.rebuild(case["operands"][0]), opts)
            if model is not None and model != case["expected"]["value"]:
                return "SU23"
    if op == "dtype.type" and p["dtype"][0] in "Mm":
        return "SU24"
    return None


# =============================================================================================================
# S41-S48: the scalar-type hierarchy (np.generic, np.integer, np.floating, ...) and its relatives
# =============================================================================================================
#
# NumPy's abstract scalar classes are the most used NumPy names NumSharp lacked (np.integer alone is in ~200K public
# Python files on GitHub, docs/plans/numpy-missing-api-usage.md). NumSharp models each class as an NDScalarType object:
# the ten abstract classes, the concrete class of every dtype (reached from its descriptor by the implicit
# DType -> NDScalarType conversion, NumPy's dtype.type), the NumPy classes NumSharp has no dtype for (np.complex64,
# np.object_, np.void) and the Python built-in classes the hierarchy derives from (object, int, bool, float, complex,
# str, bytes, memoryview: NDScalarType.PyObject, ...). An argument of these cases names a class or a dtype as a small
# dict both sides decode the same way:
#
#     {"class": "integer"}    np.<name>: an abstract or a dtype-less class     C#: np.integer, np.complex64
#     {"builtin": "float"}    Python's built-in class                          C#: NDScalarType.PyFloat
#     {"dtype": "i4"}         the dtype string (NumPy: the string)             C#: the string (a DType / string overload)
#     None                    Python's None                                    C#: a null DType
#
# A class list (__mro__, __bases__, mro(), __subclasses__()) is the repr of its qualified names: 'numpy.float64' for a
# NumPy class, the bare name for a Python built-in ('float', 'object'), so Python's bool and numpy.bool stay apart.
# Left out, each a documented limit the unit tests pin: __subclasses__ of a class whose NumPy list names a class
# that is a class of its own on one C long model only (signedinteger, unsignedinteger: Windows' intc, Linux's
# longlong), a NumSharp-only class (floating: numsharp.decimal, unsignedinteger: numsharp.char), a class NumSharp does
# not model (void: numpy.record) or a Python class outside NumPy (int: enum.IntEnum, str: enum.StrEnum, object: ~360
# classes); np.dtype of a dtype-less class and of the built-ins whose NumPy dtype is one (object, memoryview), or a
# string dtype (str, bytes: the dtype result is compared by storage code); dtype strings whose class depends on the C
# long model (intc, longlong and the platform C long 'long', 'ulong', 'l', 'L' — the corpus is generated on Windows
# and replayed on Linux too), np.finfo of long double (Linux NumPy's is the 16-byte type) and np.ScalarType's order
# (it lists intc or longlong by model: membership and length are compared instead); and isinstance over a C# value
# (NumSharp's double is both a numpy.float64 and a Python float, NDScalarType.__instancecheck__'s documented rule): the
# isinstance cases test NumPy scalars (0-d arrays) and arrays. The long double pair ('g', 'G', longdouble,
# clongdouble) IS compared: its class relations are the same on every model.

SCT_ABSTRACT = ["generic", "number", "integer", "signedinteger", "unsignedinteger", "inexact", "floating",
                "complexfloating", "flexible", "character"]
# NumPy's concrete classes NumSharp has no dtype for (np.<name> in both libraries).
SCT_DTYPELESS = ["complex64", "object_", "void"]
# Python's built-in classes NumSharp models (NDScalarType.PyObject, PyInt, ...), in the order Python created them.
SCT_BUILTINS = ["object", "int", "bool", "float", "complex", "str", "bytes", "memoryview"]
# The concrete classes NumSharp has, by the name of their (canonical) dtype; each class's name is the dtype's name.
SCT_CONCRETE = ALL13
# The C-type classes whose class relations are the same on every C long model: the long double pair (NumSharp's
# lane-sharing classes of the float64 / complex128 lanes). Compared beside the concrete classes.
SCT_LONG_DOUBLE = ["longdouble", "clongdouble"]
# Dtype strings an issubdtype argument may be: the canonical names, codes, NumPy's Python-type names, the datetimes and
# the long double spellings ('longlong' is left out: its class is int64's on Windows and its own on Linux).
SCT_DTYPE_SPECS = ALL13 + ["M8[s]", "m8[s]", "f8", "i4", "u2", "float", "complex", "int", "bool_", "intp", "uint",
                           "half", "double", "single", "byte", "ubyte"] + SCT_LONG_DOUBLE + ["g", "G"]
# Strings NumPy refuses as a dtype: the family names NumSharp once read as categories, and junk.
SCT_BAD_SPECS = ["integer", "floating", "signed", "number", "generic", "invalid_category"]
SCT_ATTRS = ["__name__", "__qualname__", "__module__", "repr", "__mro__", "__bases__", "__base__", "mro"]
# The abstract classes whose __subclasses__() list NumSharp holds whole (every entry a class NumSharp has, in NumPy's
# order, on every platform; complexfloating's is [complex64, complex128, clongdouble]).
SCT_SUBCLASSES_EXACT = ["generic", "number", "integer", "inexact", "complexfloating", "flexible", "character"]
# The dtype-less classes whose __subclasses__() list NumSharp holds (both empty); void lists numpy.record, the class
# of a structured record, which NumSharp does not model.
SCT_DTYPELESS_SUBCLASSES_EXACT = ["complex64", "object_"]
# The built-in classes whose __subclasses__() list holds NumPy classes only (Python's int, str and object also list
# classes outside NumPy: enum.IntEnum, enum.StrEnum, ...).
SCT_BUILTIN_SUBCLASSES_EXACT = ["bool", "float", "complex", "bytes", "memoryview"]
# The built-ins np.dtype maps onto a dtype NumSharp has and compares by storage code (the dtype-kind result).
SCT_BUILTIN_DTYPES = ["int", "float", "complex", "bool"]
# Dtype strings whose class is a string class: bytes_ ('S'), str_ ('U') and, for a StringDType ('T'), Python's str.
SCT_STRING_SPECS = ["S", "U", "T"]
ISDTYPE_KIND_NAMES = ["bool", "signed integer", "unsigned integer", "integral", "real floating", "complex floating",
                      "numeric"]
# np.sctypeDict keys whose value NumSharp holds as the same dtype NumPy's class converts to (on any 64-bit host),
# compared by storage code: NumPy's keys minus the classes NumSharp lacks (complex64, csingle, void, object_, object),
# minus the string names (compared by repr, SCTYPEDICT_STRING_KEYS), the platform C long (long, ulong) and the datetimes
# (a datetime dtype has no NumSharp storage code to compare by name; the unit tests pin them).
SCTYPEDICT_KEYS = ["bool", "float16", "float32", "float64", "longdouble", "complex128", "clongdouble", "int8", "byte",
                   "uint8", "ubyte", "int16", "short", "uint16", "ushort", "intc", "uintc", "int32", "uint32", "int64",
                   "longlong", "uint64", "ulonglong", "intp", "uintp", "double", "cdouble", "single", "half", "bool_",
                   "int_", "uint", "float", "complex", "int"]
# np.sctypeDict's string names: both string lanes share one storage code, so these compare repr(np.dtype(value)).
SCTYPEDICT_STRING_KEYS = ["bytes_", "str_", "bytes", "a", "str", "unicode"]


def _sct_arg(spec):
    """The object an argument dict names (see the section comment).

    Parameters:
        spec: {"class": name}, {"builtin": name}, {"dtype": string} or None.

    Returns:
        The NumPy class (np.integer, np.complex64), the Python built-in class (float), the dtype string itself (NumPy
        converts it inside the call), or None.
    """
    if spec is None:
        return None
    if "class" in spec:
        return getattr(np, spec["class"])
    if "builtin" in spec:
        return getattr(builtins, spec["builtin"])
    return spec["dtype"]


def _sct_label(spec):
    """A short id fragment for an argument dict.

    Parameters:
        spec: {"class": name}, {"builtin": name}, {"dtype": string} or None.

    Returns:
        "c:<name>", "b:<name>", "d:<string>" or "None".
    """
    if spec is None:
        return "None"
    if "class" in spec:
        return "c:" + spec["class"]
    if "builtin" in spec:
        return "b:" + spec["builtin"]
    return "d:" + spec["dtype"]


def _class_name(cls):
    """A class's qualified name as the C# side renders it.

    Parameters:
        cls: a class (NumPy's, or a Python built-in).

    Returns:
        "numpy.float64" for a NumPy class, the bare name for a Python built-in ("float", "object").
    """
    return cls.__qualname__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"


def _cls_param(cls):
    """The params.cls tag of a class, the value the coverage join resolves a case by.

    Parameters:
        cls: a class (NumPy's, or a Python built-in).

    Returns:
        The NumPy class name ("float64", "integer"), or "py:<name>" for a Python built-in (no NumPy row).
    """
    return "py:" + cls.__qualname__ if cls.__module__ == "builtins" else cls.__name__


def _class_names(classes):
    """The Python repr of a list of qualified class names.

    Parameters:
        classes: an iterable of classes (a __mro__, __bases__, mro() or __subclasses__() result).

    Returns:
        The repr of the names list, e.g. "['numpy.integer', 'numpy.number', 'numpy.generic', 'object']".
    """
    return repr([_class_name(c) for c in classes])


def _sct_attr(cls, attr):
    """One attribute of a scalar class as the C# side renders it: a str raw, a class list as the repr of its names.

    Parameters:
        cls: the class (NumPy's, or a Python built-in).
        attr: "__name__", "__qualname__", "__module__", "repr", "__mro__", "__bases__", "__base__", "mro" or
            "__subclasses__".

    Returns:
        The attribute as text (the class repr, a names-list repr, a base's qualified name or "None", or the string).
    """
    if attr == "repr":
        return repr(cls)
    if attr in ("__mro__", "__bases__"):
        return _class_names(getattr(cls, attr))
    if attr == "mro":
        return _class_names(cls.mro())
    if attr == "__subclasses__":
        return _class_names(cls.__subclasses__())
    if attr == "__base__":
        return "None" if cls.__base__ is None else _class_name(cls.__base__)
    return getattr(cls, attr)


def gen_scalar_types():
    """np.issubdtype / np.isdtype / np.dtype / np.finfo / np.iinfo over the scalar classes, the classes' own attributes
    and isinstance / issubclass checks, and the relatives np.typecodes, np.sctypeDict, np.True_ / np.False_,
    np.longdouble and np.ScalarType."""
    abstract = [{"class": n} for n in SCT_ABSTRACT]
    dtypeless = [{"class": n} for n in SCT_DTYPELESS]
    pyclasses = [{"builtin": n} for n in SCT_BUILTINS]
    dtypes = [{"dtype": s} for s in SCT_DTYPE_SPECS]

    # ---- S41 np.issubdtype over every pair of class / built-in / dtype / None, and the refused strings ---------------
    args = abstract + dtypeless + pyclasses + dtypes + [None]
    for a in args:
        for b in args:
            p = {"arg1": a, "arg2": b}
            emit("sctype", "issubdtype", f"{_sct_label(a)},{_sct_label(b)}", [], p, "scalar",
                 lambda o, a=a, b=b: np.bool_(np.issubdtype(_sct_arg(a), _sct_arg(b))))
    for bad in SCT_BAD_SPECS:
        for other in [{"dtype": "f8"}, {"class": "integer"}]:
            for p in ({"arg1": other, "arg2": {"dtype": bad}}, {"arg1": {"dtype": bad}, "arg2": other}):
                emit("sctype", "issubdtype", f"bad:{_sct_label(p['arg1'])},{_sct_label(p['arg2'])}", [], p, "scalar",
                     lambda o, p=p: np.bool_(np.issubdtype(_sct_arg(p["arg1"]), _sct_arg(p["arg2"]))))

    # ---- S42 np.isdtype with classes: identity, named kinds, mixed tuples, refusals ---------------------------------
    isdtype_args = abstract + dtypeless + [{"dtype": s} for s in SCT_CONCRETE + SCT_LONG_DOUBLE + ["M8[s]", "m8[s]"]]
    kinds = abstract + dtypeless + [{"dtype": s} for s in ["int64", "float32", "bool", "complex128"]] + \
        [{"name": k} for k in ISDTYPE_KIND_NAMES]

    def _kind_obj(k):
        """The NumPy object an isdtype kind dict names.

        Parameters:
            k: {"name": kind name}, {"int": a Python int (an invalid kind)}, {"class": name}, {"builtin": name} or
                {"dtype": string}.

        Returns:
            The kind name, the int, the NumPy class, the Python built-in class, or the descriptor np.dtype(string).
        """
        if "name" in k:
            return k["name"]
        if "int" in k:
            return k["int"]
        if "class" in k:
            return getattr(np, k["class"])
        if "builtin" in k:
            return getattr(builtins, k["builtin"])
        return np.dtype(k["dtype"])

    def _isdtype_arg(a):
        """The NumPy object an isdtype dtype dict names.

        Parameters:
            a: {"class": name}, {"builtin": name} or {"dtype": string}.

        Returns:
            The NumPy class, the Python built-in class (refused), or the descriptor np.dtype(string) (isdtype refuses a
            plain string).
        """
        if "class" in a:
            return getattr(np, a["class"])
        if "builtin" in a:
            return getattr(builtins, a["builtin"])
        return np.dtype(a["dtype"])

    def _kind_label(k):
        """A short id fragment for an isdtype kind dict.

        Parameters:
            k: one kind dict.

        Returns:
            Its single value (a name, a class name, a dtype string or an int) as a string.
        """
        return str(list(k.values())[0])

    tuples = ([{"class": "integer"}, {"name": "integral"}], [{"dtype": "int64"}, {"name": "real floating"}],
              [{"class": "floating"}, {"dtype": "float32"}], [{"class": "number"}, {"class": "generic"}],
              [{"class": "integer"}, {"int": 3}], [{"name": "integral"}, {"name": "bad"}],
              [{"class": "object_"}, {"name": "numeric"}], [{"class": "complex64"}, {"class": "void"}],
              [{"name": "numeric"}, {"builtin": "float"}], [{"builtin": "float"}, {"name": "bad"}],
              [{"name": "bad"}, {"builtin": "float"}])
    for a in isdtype_args:
        for k in kinds:
            p = {"arg": a, "kinds": [k]}
            emit("sctype", "isdtype", f"{_sct_label(a)},{_kind_label(k)}", [], p, "scalar",
                 lambda o, a=a, k=k: np.bool_(np.isdtype(_isdtype_arg(a), _kind_obj(k))))
        for tup in tuples:
            p = {"arg": a, "kinds": tup}
            emit("sctype", "isdtype", f"{_sct_label(a)},tuple:{'|'.join(_kind_label(k) for k in tup)}", [], p,
                 "scalar", lambda o, a=a, tup=tup: np.bool_(np.isdtype(_isdtype_arg(a), tuple(_kind_obj(k) for k in tup))))
        emit("sctype", "isdtype", f"{_sct_label(a)},bad_name", [], {"arg": a, "kinds": [{"name": "bad"}]}, "scalar",
             lambda o, a=a: np.bool_(np.isdtype(_isdtype_arg(a), "bad")))
    # A Python built-in class is no NumPy dtype: refused as the argument, and as a kind, with NumPy's texts.
    for b in pyclasses:
        for k in [{"name": "numeric"}, {"class": "integer"}]:
            emit("sctype", "isdtype", f"{_sct_label(b)},{_kind_label(k)}", [], {"arg": b, "kinds": [k]}, "scalar",
                 lambda o, b=b, k=k: np.bool_(np.isdtype(_isdtype_arg(b), _kind_obj(k))))
        for a in [{"dtype": "float64"}, {"class": "integer"}]:
            emit("sctype", "isdtype", f"{_sct_label(a)},{_sct_label(b)}", [], {"arg": a, "kinds": [b]}, "scalar",
                 lambda o, a=a, b=b: np.bool_(np.isdtype(_isdtype_arg(a), _kind_obj(b))))

    # ---- S43 np.dtype / np.finfo / np.iinfo of a class: the descriptor, or NumPy's refusal ---------------------------
    for n in SCT_ABSTRACT:
        emit("sctype", "dtype", f"c:{n}", [], {"sctype": n}, "dtype", lambda o, n=n: np.dtype(getattr(np, n)))
        emit("sctype", "finfo.dtype", f"c:{n}", [], {"sctype": n}, "dtype", lambda o, n=n: np.finfo(getattr(np, n)).dtype)
        emit("sctype", "iinfo.dtype", f"c:{n}", [], {"sctype": n}, "dtype", lambda o, n=n: np.iinfo(getattr(np, n)).dtype)
    for n in SCT_DTYPELESS:
        emit("sctype", "finfo.dtype", f"c:{n}", [], {"sctype": n}, "dtype", lambda o, n=n: np.finfo(getattr(np, n)).dtype)
        emit("sctype", "iinfo.dtype", f"c:{n}", [], {"sctype": n}, "dtype", lambda o, n=n: np.iinfo(getattr(np, n)).dtype)
    for n in SCT_BUILTINS:
        if n in SCT_BUILTIN_DTYPES:
            emit("sctype", "dtype", f"b:{n}", [], {"sctype_builtin": n}, "dtype",
                 lambda o, n=n: np.dtype(getattr(builtins, n)))
        emit("sctype", "finfo.dtype", f"b:{n}", [], {"sctype_builtin": n}, "dtype",
             lambda o, n=n: np.finfo(getattr(builtins, n)).dtype)
        emit("sctype", "iinfo.dtype", f"b:{n}", [], {"sctype_builtin": n}, "dtype",
             lambda o, n=n: np.iinfo(getattr(builtins, n)).dtype)
    for s in SCT_CONCRETE:
        emit("sctype", "dtype", f"d:{s}", [], {"sctype_of": s}, "dtype", lambda o, s=s: np.dtype(np.dtype(s).type))
    for s in FLOATS + ["complex128"]:
        emit("sctype", "finfo.dtype", f"d:{s}", [], {"sctype_of": s}, "dtype", lambda o, s=s: np.finfo(np.dtype(s).type).dtype)
    for s in INTS:
        emit("sctype", "iinfo.dtype", f"d:{s}", [], {"sctype_of": s}, "dtype", lambda o, s=s: np.iinfo(np.dtype(s).type).dtype)
    for s in ["bool", "M8[s]", "m8[s]"] + SCT_STRING_SPECS:
        emit("sctype", "finfo.dtype", f"d:{s}", [], {"sctype_of": s}, "dtype", lambda o, s=s: np.finfo(np.dtype(s).type).dtype)
        emit("sctype", "iinfo.dtype", f"d:{s}", [], {"sctype_of": s}, "dtype", lambda o, s=s: np.iinfo(np.dtype(s).type).dtype)

    # ---- S44 the classes' own attributes ------------------------------------------------------------------------------
    for n in SCT_ABSTRACT + SCT_DTYPELESS:
        exact = n in SCT_SUBCLASSES_EXACT or n in SCT_DTYPELESS_SUBCLASSES_EXACT
        for attr in SCT_ATTRS + (["__subclasses__"] if exact else []):
            emit("sctype", "sctype", f"{n}:{attr}", [], {"cls": n, "attr": attr}, "text",
                 lambda o, n=n, attr=attr: _sct_attr(getattr(np, n), attr))
    for n in SCT_BUILTINS:
        for attr in SCT_ATTRS + (["__subclasses__"] if n in SCT_BUILTIN_SUBCLASSES_EXACT else []):
            emit("sctype", "sctype", f"b:{n}:{attr}", [], {"builtin": n, "cls": "py:" + n, "attr": attr}, "text",
                 lambda o, n=n, attr=attr: _sct_attr(getattr(builtins, n), attr))
    for s in SCT_CONCRETE + SCT_LONG_DOUBLE + ["M8[ms]", "m8[5s]"] + SCT_STRING_SPECS:
        cls = np.dtype(s).type
        # A StringDType's class is Python's str, whose NumPy-external subclasses (enum.StrEnum) are left out.
        extra = [] if cls.__module__ == "builtins" else ["__subclasses__"]
        for attr in SCT_ATTRS + extra:
            emit("sctype", "sctype", f"{s}:{attr}", [], {"cls": _cls_param(cls), "of": s, "attr": attr}, "text",
                 lambda o, s=s, attr=attr: _sct_attr(np.dtype(s).type, attr))

    # ---- S45 isinstance / issubclass ----------------------------------------------------------------------------------
    # A NumPy scalar of each dtype (NumSharp's 0-d array that stands for one, rebuilt from the descriptor), a 1-D array
    # (never a scalar) and, for issubclass, each dtype's class.
    checked = [("cls", n) for n in SCT_ABSTRACT + SCT_DTYPELESS] + [("builtin", n) for n in SCT_BUILTINS]

    def _checked_class(key, n):
        """The class an isinstance / issubclass case checks against.

        Parameters:
            key: "cls" (a NumPy class) or "builtin" (a Python built-in class).
            n: its name.

        Returns:
            The class object.
        """
        return getattr(np, n) if key == "cls" else getattr(builtins, n)

    def _checked_params(key, n):
        """The params naming the checked class: a NumPy class's name, or a built-in's name with its "py:" cls tag.

        Parameters:
            key: "cls" or "builtin".
            n: the class name.

        Returns:
            {"cls": n}, or {"builtin": n, "cls": "py:" + n} (the coverage join resolves every case by params.cls).
        """
        return {"cls": n} if key == "cls" else {"builtin": n, "cls": "py:" + n}

    for dt in ALL13:
        x = values((3,), dt, 2)
        scalar = operand(np.asarray(x[1]), "c")[1]
        vector = operand(x, "c")[1]
        for key, n in checked:
            label = n if key == "cls" else "b:" + n
            emit("sctype", "sctype", f"{dt}:scalar:isinstance:{label}", [scalar],
                 {**_checked_params(key, n), "check": "instance"},
                 "scalar", lambda o, key=key, n=n: np.bool_(isinstance(o[0][()], _checked_class(key, n))))
            emit("sctype", "sctype", f"{dt}:array:isinstance:{label}", [vector],
                 {**_checked_params(key, n), "check": "instance"},
                 "scalar", lambda o, key=key, n=n: np.bool_(isinstance(o[0], _checked_class(key, n))))
    subs = abstract + dtypeless + pyclasses + [{"dtype": s} for s in SCT_CONCRETE + SCT_LONG_DOUBLE + ["M8[s]", "m8[s]"]
                                               + SCT_STRING_SPECS]
    for key, n in checked:
        label = n if key == "cls" else "b:" + n
        for sub in subs:
            p = {**_checked_params(key, n), "check": "subclass", "sub": sub}
            emit("sctype", "sctype", f"{label}:issubclass:{_sct_label(sub)}", [], p, "scalar",
                 lambda o, key=key, n=n, sub=sub: np.bool_(issubclass(
                     np.dtype(sub["dtype"]).type if "dtype" in sub else _sct_arg(sub), _checked_class(key, n))))

    # ---- S46-S48 np.typecodes, np.sctypeDict, np.True_ / np.False_, np.longdouble -------------------------------------
    for key in np.typecodes:
        emit("sctype", "typecodes", key, [], {"key": key}, "text", lambda o, key=key: np.typecodes[key])
    emit("sctype", "typecodes", "keys", [], {"key": None}, "text", lambda o: repr(list(np.typecodes)))
    for key in SCTYPEDICT_KEYS:
        emit("sctype", "sctypeDict", key, [], {"key": key}, "dtype", lambda o, key=key: np.dtype(np.sctypeDict[key]))
    for key in SCTYPEDICT_STRING_KEYS:
        emit("sctype", "sctypeDict", f"{key}:repr", [], {"key": key, "facet": "repr"}, "text",
             lambda o, key=key: repr(np.dtype(np.sctypeDict[key])))
    # The bool scalars and np.longdouble are single NumPy objects: their cases vary the FACET observed (the param
    # "facet"), each a property a ported program relies on.
    for op, val in (("True_", np.True_), ("False_", np.False_)):
        emit("sctype", op, "value", [], {"facet": "value"}, "scalar", lambda o, val=val: val)
        emit("sctype", op, "invert", [], {"facet": "invert"}, "scalar", lambda o, val=val: ~val)
        emit("sctype", op, "int", [], {"facet": "int"}, "scalar", lambda o, val=val: np.int64(int(val)))
        emit("sctype", op, "asarray", [], {"facet": "asarray"}, "array", lambda o, val=val: np.asarray(val))
    emit("sctype", "longdouble", "dtype", [], {"facet": "dtype"}, "dtype", lambda o: np.dtype(np.longdouble))
    emit("sctype", "longdouble", "itemsize", [], {"facet": "itemsize"}, "scalar",
         lambda o: np.int64(np.dtype(np.longdouble).itemsize))
    emit("sctype", "longdouble", "is_floating", [], {"facet": "is_floating"}, "scalar",
         lambda o: np.bool_(np.issubdtype(np.longdouble, np.floating)))
    emit("sctype", "longdouble", "zeros", [], {"facet": "zeros"}, "array", lambda o: np.zeros(3, np.longdouble))
    emit("sctype", "longdouble", "not_float64", [], {"facet": "not_float64"}, "scalar",
         lambda o: np.bool_(np.issubdtype(np.float64, np.longdouble)))

    # ---- S49 np.ScalarType: its length and which classes it holds ------------------------------------------------------
    # The order lists intc (Windows) or longlong (Linux) by the C long model, so the portable facts are the length and the
    # membership of every class this section names (the abstract classes are not in it, object is not, the rest are).
    emit("sctype", "ScalarType", "len", [], {"facet": "len"}, "scalar", lambda o: np.int64(len(np.ScalarType)))
    members = abstract + dtypeless + pyclasses + [{"dtype": s} for s in SCT_CONCRETE + SCT_LONG_DOUBLE]
    for m in members:
        emit("sctype", "ScalarType", f"contains:{_sct_label(m)}", [], {"facet": "contains", "member": m}, "scalar",
             lambda o, m=m: np.bool_((np.dtype(m["dtype"]).type if "dtype" in m else _sct_arg(m)) in np.ScalarType))


# =============================================================================================================
# Main
# =============================================================================================================

# =============================================================================================================
# S15c: the port of NumPy's dragon4.c behind format_float_positional / format_float_scientific (2026-10-18)
# =============================================================================================================

_D4_POS = {"precision": [None, None, 0, 1, 2, 3, 5, 8, 17, 30], "unique": [True, True, False],
           "fractional": [True, True, False], "trim": ["k", ".", "0", "-"], "sign": [False, True],
           "pad_left": [None, None, 0, 3, 10], "pad_right": [None, None, 0, 4], "min_digits": [None, None, 0, 2, 5, 20]}
_D4_SCI = {"precision": [None, None, 0, 1, 2, 3, 5, 8, 17, 30], "unique": [True, True, False], "trim": ["k", ".", "0", "-"],
           "sign": [False, True], "pad_left": [None, None, 0, 3, 10], "exp_digits": [None, None, 0, 3, 7],
           "min_digits": [None, None, 0, 2, 5, 20]}
# Python ints: exact, past 2**53 (correctly rounded), past uint64, the largest that rounds to the float maximum, and
# past the float range (OverflowError "int too large to convert to float").
_D4_PYINTS = [0, 1, -7, 2 ** 53 + 1, 2 ** 64, -(2 ** 70) - 1, 2 ** 1023, 2 ** 1024 - 2 ** 970 - 1, 2 ** 1024 - 2 ** 970,
              2 ** 1024, -(2 ** 1100)]


def _d4_options(rng, choices):
    """One random option set over ``choices``: each option drawn from its list, NumPy's defaults left out.

    Parameters:
        rng: the generator's random state.
        choices: option name -> candidate values (None = the option absent).

    Returns:
        The keyword arguments (JSON-serializable).
    """
    p = {}
    for name, cands in choices.items():
        c = cands[int(rng.integers(len(cands)))]
        if c is None or (name in ("unique", "fractional") and c is True) or (name == "sign" and c is False) \
                or (name == "trim" and c == "k"):
            continue
        p[name] = c
    return p


def gen_dragon4():
    """format_float_positional / format_float_scientific as NumPy's dragon4.c (Backends/Printing/Dragon4.Port.cs): random
    bit patterns of every width under random option sets — unique and exact digits, both cutoff modes, min_digits, every
    trim mode, padding, exponent digits, and the option errors NumPy raises in its order — x given as the 0-d ARRAY
    itself (params as_array: NumPy's float(a), so every dtype formats as the float64 it converts to, a complex one is a
    TypeError, a 1-D one 'only 0-dimensional arrays ...'), and x given as a Python int (params pyint: correctly rounded,
    OverflowError past the float range). Appended after every other section so the earlier case ids stay as they were."""
    rng = np.random.default_rng(20261018)
    fns = (("format_float_positional", np.format_float_positional, _D4_POS),
           ("format_float_scientific", np.format_float_scientific, _D4_SCI))
    for width, utype, nbits in (("float16", np.uint16, 16), ("float32", np.uint32, 32), ("float64", np.uint64, 64)):
        for _ in range(250):
            bits = int(rng.integers(0, 2 ** nbits, dtype=np.uint64))
            xv = np.array(bits, dtype=utype).view(width)
            for op, fn, choices in fns:
                p = _d4_options(rng, choices)
                emit("dragon4", op, f"{width}:{bits:#x}", [operand(xv, "c")[1]], p, "text",
                     lambda o, p=p, fn=fn: fn(o[0][()], **p))
    for dt in ALL13:
        # A float element that is not exact in float16 / float32 (0.1), so the float64 conversion shows in the digits.
        x0 = np.asarray(0.1, dtype=dt) if np.dtype(dt).kind == "f" else values((), dt, 3)
        for op, fn, _ in fns:
            for p, label in (({}, "default"), ({"precision": 3, "unique": False}, "exact3"), ({"trim": "-"}, "trim-")):
                for kind, d in kinds_of(x0, ["c", "c_offset"]):
                    emit("dragon4", op, f"array:{dt}:{kind}:{label}", [d], {"as_array": True, **p}, "text",
                         lambda o, p=p, fn=fn: fn(o[0], **p))
            emit("dragon4", op, f"array1d:{dt}", [operand(values((1,), dt, 3), "c")[1]], {"as_array": True}, "text",
                 lambda o, fn=fn: fn(o[0]))
    for v in _D4_PYINTS:
        for op, fn, _ in fns:
            for p, label in (({}, "default"), ({"precision": 4, "unique": False, "trim": "-"}, "exact4")):
                emit("dragon4", op, f"pyint:{v}:{label}", [], {"pyint": str(v), **p}, "text",
                     lambda o, v=v, p=p, fn=fn: fn(v, **p))
    _gen_dragon4_exact_ends(fns)
    _gen_dragon4_powers_of_two(fns)


# Values whose exact decimal expansion ENDS inside the precisions below (a power of ten, short binary fractions, an
# integer of 18 digits, each width's own short cases): random bit patterns almost never have one, because a double's
# exact expansion runs to hundreds of digits.
_D4_EXACT_ENDS = [("float64", 1e22), ("float64", 0.5), ("float64", 0.125), ("float64", 1.5), ("float64", 3.0),
                  ("float64", 2.0 ** 60), ("float64", 2.0 ** -10), ("float64", 1e15 + 1),
                  ("float64", 123456789012345678.0), ("float32", 16777216.0), ("float32", 0.75), ("float16", 65504.0),
                  ("float16", 0.25)]
# The precisions: below, at and past the 19 digits the port's chunk step produces at once.
_D4_EXACT_END_PRECISIONS = (5, 18, 19, 20, 30, 40)


def _gen_dragon4_exact_ends(fns):
    """Exact digits (unique=False) of values whose expansion ends before the cutoff, at every trim: NumPy's exact loop
    stops at the digit that leaves a zero remainder, so its digit buffer never ends in a zero, and scientific notation
    with trim '-' keeps the point only when fraction digits were generated ('1e+22', not '1.e+22'). The port's chunk step
    (Dragon4.BigInt.cs ChunkDigits) makes 19 digits per division and must drop the zeros of its last chunk the same way.

    Parameters:
        fns: (op key, NumPy function, option choices) per notation.
    """
    for width, value in _D4_EXACT_ENDS:
        xv = np.array(value, dtype=width)
        bits = int(xv.view({"float16": np.uint16, "float32": np.uint32, "float64": np.uint64}[width]))
        for op, fn, _ in fns:
            for prec in _D4_EXACT_END_PRECISIONS:
                for trim in ("k", ".", "0", "-"):
                    p = {"precision": prec, "unique": False}
                    if trim != "k":
                        p["trim"] = trim
                    emit("dragon4", op, f"exactend:{width}:{bits:#x}:p{prec}:{trim}", [operand(xv, "c")[1]], p, "text",
                         lambda o, p=p, fn=fn: fn(o[0][()], **p))


# dragon4.c's digit exponent estimate multiplies by log10(2) as this C double literal.
_D4_LOG10_2 = 0.30102999566398119521373889472449
# (dtype, mantissa bits, exponent bias, largest exponent field) per width.
_D4_WIDTHS = (("float16", 10, 15, 30), ("float32", 23, 127, 254), ("float64", 52, 1023, 2046))


def _d4_min_digits_state(mantissa, exponent, mantissa_bit, min_digits, fractional):
    """NumPy's Dragon4 unique loop (dragon4.c ``Dragon4``) on exact Python integers for a value with UNEQUAL margins (a
    power of two above the smallest normal: the gap above it is twice the gap below), under ``min_digits`` and no
    precision.

    Parameters:
        mantissa: the integer mantissa (2**mantissa_bit for a power of two).
        exponent: the binary exponent of the mantissa's lowest bit.
        mantissa_bit: the index of the mantissa's highest set bit.
        min_digits: the min_digits request.
        fractional: True for format_float_positional (CutoffMode_FractionLength, min_digits counts fraction digits);
            False for scientific (CutoffMode_TotalLength over min_digits + 1 digits, as FormatScientific asks).

    Returns:
        (forced, low, high, below): whether the loop went on past a digit where low or high held (the request forced
        it on); low and high at the last digit; whether twice the remainder is below the scale there (the rounding a
        loop that forgot the margins would apply).
    """
    value, scale, margin_low = (mantissa << (exponent + 2), 4, 1 << exponent) if exponent > 0 \
        else (mantissa << 2, 1 << (-exponent + 2), 1)
    digit_exponent = math.ceil((mantissa_bit + exponent) * _D4_LOG10_2 - 0.69)
    if digit_exponent > 0:
        scale *= 10 ** digit_exponent
    elif digit_exponent < 0:
        value, margin_low = value * 10 ** -digit_exponent, margin_low * 10 ** -digit_exponent
    if value >= scale:
        digit_exponent += 1
    else:
        value, margin_low = value * 10, margin_low * 10
    cutoff = min_digits if fractional else min_digits + 1
    cutoff_min_exponent = min(digit_exponent, -cutoff if fractional else digit_exponent - cutoff)
    even = (mantissa & 1) == 0
    forced = False
    while True:
        digit_exponent -= 1
        value %= scale
        low = value <= margin_low if even else value < margin_low
        high = value + 2 * margin_low >= scale if even else value + 2 * margin_low > scale
        if (low or high) and digit_exponent <= cutoff_min_exponent:
            return forced, low, high, 2 * value < scale
        forced = forced or low or high
        value, margin_low = value * 10, margin_low * 10


def _gen_dragon4_powers_of_two(fns):
    """Powers of two under min_digits: the only values whose LAST digit can be decided by the high margin alone after
    the request forced the loop past the shortest digits (low false, high true, twice the remainder below the scale, so
    NumPy rounds up where the remainder alone would round down). With equal margins that state cannot occur, so random
    bit patterns (a power of two once in 2**52) never reach it. Found by ``_d4_min_digits_state`` over every power of two
    of the three widths with min_digits 1-25 in both notations (8 cases, all float64 scientific at min_digits 15), each
    emitted with its neighbours (min_digits - 1 and + 1, the other notation); then a sample of all the powers of two at
    the min_digits around each width's shortest digit counts.

    Parameters:
        fns: (op key, NumPy function, option choices) per notation.
    """
    def power(width, mbits, fe):
        """The power of two with exponent field ``fe``, as a 0-d array of ``width``, and its bits."""
        utype = {"float16": np.uint16, "float32": np.uint32, "float64": np.uint64}[width]
        return np.array(fe << mbits, dtype=utype).view(width), fe << mbits

    def emit_power(width, mbits, fe, op, fn, min_digits, tag):
        """One case: the power of two with exponent field ``fe`` under ``min_digits``."""
        xv, bits = power(width, mbits, fe)
        p = {"min_digits": min_digits}
        emit("dragon4", op, f"pow2:{tag}:{width}:{bits:#x}:min{min_digits}", [operand(xv, "c")[1]], p, "text",
             lambda o, p=p, fn=fn: fn(o[0][()], **p))

    decisive = []
    for width, mbits, bias, emax in _D4_WIDTHS:
        for fe in range(2, emax + 1):
            for min_digits in range(1, 26):
                for fractional in (True, False):
                    forced, low, high, below = _d4_min_digits_state(1 << mbits, fe - bias - mbits, mbits, min_digits,
                                                                    fractional)
                    if forced and not low and high and below:
                        decisive.append((width, mbits, fe, fractional, min_digits))
    for width, mbits, fe, fractional, min_digits in decisive:
        for op, fn, _ in fns:
            same = (op == "format_float_positional") == fractional
            for m in ((min_digits - 1, min_digits, min_digits + 1) if same else (min_digits,)):
                emit_power(width, mbits, fe, op, fn, m, "high" if same and m == min_digits else "near")
    for width, mbits, bias, emax, step, requests in (("float16", 10, 15, 30, 1, (1, 3, 6)),
                                                     ("float32", 23, 127, 254, 4, (6, 9)),
                                                     ("float64", 52, 1023, 2046, 16, (15, 17))):
        for fe in range(1, emax + 1, step):
            for op, fn, _ in fns:
                for min_digits in requests:
                    emit_power(width, mbits, fe, op, fn, min_digits, "sample")


# =============================================================================================================
# API-parity batch 7: np.fromiter, np.fromfunction, np.lib.stride_tricks.sliding_window_view
# =============================================================================================================

# fromiter's item menu: each entry is a JSON list the C# side decodes with the same rules (OpRegistry.Surface.FromIterItem):
# an integral number is a Python int (C# long), any other number a float (double), a string a str, null None, a bool a
# bool, a list a Python list (C# object[]), and the objects {"tuple": [...]} (a 2-tuple), {"float": "nan" / "inf" /
# "-inf"}, {"complex": [re, im]} and {"array": value, "dtype": name} (an ndarray item, 0-d for a scalar value).
FROMITER_ITEMS = {
    "ints5": [0, 1, 2, 3, 4],
    "floats": [1.7, -2.7, 2.2],
    "strs_num": ["1.5", "2"],
    "strs_text": ["ab", "cdef"],
    "none": [None],
    "big": [300],
    "bools": [True, False],
    "complex": [{"complex": [1, 2]}],
    "nan": [{"float": "nan"}],
    "list_item": [[1, 2]],
    "empty_list_item": [[]],
    "tuple_item": [{"tuple": [1, 2]}],
    "arr0d": [{"array": 5, "dtype": "int64"}],
    "arr1": [{"array": [5], "dtype": "int64"}],
    "arr2": [{"array": [5, 6], "dtype": "int64"}],
    "bad_then_seq": [300, [2]],
    "seq_then_bad": [1, [2], 300],
    "empty": [],
}
FROMITER_DTYPES = ["float64", "float32", "float16", "int8", "uint8", "int64", "uint64", "bool", "complex128", "U3", "S2"]


def _fromiter_item(spec):
    """The Python value a fromiter item spec names (the twin of the C# decoder)."""
    if isinstance(spec, list):
        return [_fromiter_item(x) for x in spec]
    if isinstance(spec, dict):
        if "tuple" in spec:
            return tuple(_fromiter_item(x) for x in spec["tuple"])
        if "float" in spec:
            return float(spec["float"])
        if "complex" in spec:
            return complex(spec["complex"][0], spec["complex"][1])
        if "array" in spec:
            return np.array(spec["array"], dtype=spec["dtype"])
        raise ValueError(spec)
    return spec


def _fromiter_kind(dt):
    """The expected kind of a fromiter case: "text" for a U / S dtype (the result's repr, values and dtype in one string:
    the array record and its comparer read numeric dtypes only), "array" otherwise (None is float64)."""
    return "text" if dt is not None and np.dtype(dt).kind in "SU" else "array"


def _fromiter_result(r, kind):
    """NumPy's fromiter result as its case records it: the repr for the text kind, the array itself otherwise."""
    return repr(r) if kind == "text" else r


# fromfunction's menu: name -> (the rank it takes, None for any; NumPy's callable). The names and computations of
# gen_ma_surface_oracle.FROMFUNCTION_FUNCS, so both replays share one C# twin (OpRegistry.MaSurface's FromFunctionFunc,
# ix[0] + ix[1] for lambda i, j: i + j). No int literals: a C# literal and a Python literal promote differently against
# a narrow grid, which would gate the operators, not fromfunction.
FROMFUNCTION_FUNCS = {
    "first": (None, lambda i, *rest: i),
    "add2": (2, lambda i, j: i + j),
    "mul2": (2, lambda i, j: i * j),
    "sub2": (2, lambda i, j: i - j),
    "gt2": (2, lambda i, j: i > j),
    "sq2": (2, lambda i, j: i * i + j),
    "add3": (3, lambda i, j, k: i + j + k),
}
FROMFUNCTION_SHAPES = [[2, 3], [3], [0, 3], [2, 2, 2], [1, 1], [3, 1]]
FROMFUNCTION_DTYPES = [None, "int64", "int32", "float32", "bool", "uint8", "float16", "complex128"]


def gen_batch7():
    """np.fromiter over the item menu x dtypes (each item converted by NumPy's setitem, every sequence item answered by
    its dtype), its counts and refusals; np.fromfunction over its function menu x shapes x dtypes; and
    np.lib.stride_tricks.sliding_window_view over every operand kind, its axes and its refusals."""
    from numpy.lib.stride_tricks import sliding_window_view

    # ---- np.fromiter --------------------------------------------------------------------------------------------
    # A text dtype's result is recorded as its repr (_fromiter_kind); every other result as an array.
    for name, spec in FROMITER_ITEMS.items():
        for dt in FROMITER_DTYPES:
            kind = _fromiter_kind(dt)
            emit("batch7", "fromiter", f"{dt}:{name}", [], {"items": spec, "dtype": dt, "count": -1}, kind,
                 lambda o, spec=spec, dt=dt, kind=kind: _fromiter_result(np.fromiter(_fromiter_item(spec), dt), kind))
    for count in [3, 5, 7, 0, -2]:
        for dt in ["float64", "int32"]:
            emit("batch7", "fromiter", f"{dt}:count{count}", [], {"items": FROMITER_ITEMS["ints5"], "dtype": dt,
                                                                   "count": count}, "array",
                 lambda o, dt=dt, count=count: np.fromiter(_fromiter_item(FROMITER_ITEMS["ints5"]), dt, count=count))
    # dtype=None is float64 (never inferred); an unsized text dtype refuses; a Python str iterates its characters.
    emit("batch7", "fromiter", "none_dtype", [], {"items": [1, 2], "dtype": None, "count": -1}, "array",
         lambda o: np.fromiter([1, 2], None))
    emit("batch7", "fromiter", "unsized_U", [], {"items": ["ab"], "dtype": "U", "count": -1}, "text",
         lambda o: repr(np.fromiter(["ab"], "U")))
    for dt in ["int32", "float64", "U1"]:
        for text in ["12", "ab"]:
            kind = _fromiter_kind(dt)
            emit("batch7", "fromiter", f"{dt}:str_{text}", [], {"text": text, "dtype": dt, "count": -1}, kind,
                 lambda o, dt=dt, text=text, kind=kind: _fromiter_result(np.fromiter(text, dt), kind))

    # ---- np.fromfunction ----------------------------------------------------------------------------------------
    for fname, (rank, f) in FROMFUNCTION_FUNCS.items():
        for shape in FROMFUNCTION_SHAPES:
            if rank is not None and len(shape) != rank:
                continue
            for dt in FROMFUNCTION_DTYPES:
                # bool - bool is the subtract ufunc's own TypeError (a gate of the operator, not of fromfunction).
                if fname == "sub2" and dt == "bool":
                    continue
                label = "x".join(map(str, shape))
                p = {"func": fname, "shape": shape, "dtype": dt}
                emit("batch7", "fromfunction", f"{dt}:{fname}:{label}", [], p, "array",
                     lambda o, f=f, shape=shape, dt=dt: np.fromfunction(f, tuple(shape),
                                                                        dtype=float if dt is None else dt))
    emit("batch7", "fromfunction", "negative", [], {"func": "first", "shape": [-1], "dtype": None}, "array",
         lambda o: np.fromfunction(lambda *ix: ix[0], (-1,)))

    # ---- np.lib.stride_tricks.sliding_window_view ---------------------------------------------------------------
    for dt in ["int64", "float64", "float32", "bool", "uint8", "complex128", "float16"]:
        x1 = values((6,), dt, 1)
        x2 = values((3, 4), dt, 2)
        for kind, d in kinds_of(x1, ["c", "c_offset", "reversed", "strided", "strided_neg", "readonly",
                                     "scalar_bcast", "empty"]):
            for w in [3, 1, 6, 0, 7]:
                emit("batch7", "sliding_window_view", f"{dt}:1d:{kind}:w{w}", [d], {"window": [w], "axis": None},
                     "array", lambda o, w=w: sliding_window_view(o[0], w))
        for kind, d in kinds_of(x2, ["c", "f", "reversed", "strided", "bcast", "permuted"]):
            for window, axis in [([2, 2], None), ([2], 0), ([2], -1), ([2, 3], [0, 1]), ([2, 2], [1, 1]),
                                 ([2], None), ([2, 2], 0), ([2], 2), ([-1, 2], None)]:
                emit("batch7", "sliding_window_view", f"{dt}:2d:{kind}:{window}@{axis}", [d],
                     {"window": window, "axis": axis}, "array",
                     lambda o, window=window, axis=axis: sliding_window_view(o[0], tuple(window), axis=axis))


def gen_scalar_numeric():
    def emit_member(name, dtype, input_value, member, owner, sample):
        _, desc = operand(input_value, "own")
        def call(operands):
            scalar = dtype(operands[0][()])
            result = getattr(scalar, member)
            return str(result() if callable(result) else result)
        emit("scalar_numeric", f"ndarray.{member}", f"{name}:{sample}", [desc],
             {"dtype": name, "member": f"{owner}.{member}"}, "text", call)

    for name in ("byte", "short", "intc", "long", "longlong", "ubyte", "ushort", "uintc", "ulong", "ulonglong"):
        dtype = getattr(np, name)
        info = np.iinfo(dtype)
        samples = {"min": info.min, "max": info.max, "zero": 0, "mixed_bits": -93 if info.min < 0 else 93}
        for sample, value in samples.items():
            for member in ("bit_count", "numerator", "denominator", "is_integer"):
                owner = name if member == "bit_count" else "integer"
                emit_member(name, dtype, dtype(value), member, owner, sample)

    for name in ("half", "single", "double", "longdouble"):
        dtype = getattr(np, name)
        # The project's longdouble lane is binary64 on all hosts. Test values exactly representable in it.
        storage = np.float64 if name == "longdouble" else dtype
        info = np.finfo(storage)
        samples = {"negative_zero": -0.0, "integral": -12.0, "fraction": -1.25, "decimal": 0.1,
                   "subnormal": info.smallest_subnormal, "max": info.max, "inf": np.inf,
                   "negative_inf": -np.inf, "nan": np.nan}
        for sample, value in samples.items():
            for member in ("is_integer", "as_integer_ratio"):
                emit_member(name, dtype, storage(value), member, name, sample)
def gen_dlpack():
    class CapsuleProducer:
        def __init__(self, array):
            self.array = array

        def __dlpack__(self, **kwargs):
            return self.array.__dlpack__()

    for dt in ALL13:
        data = values((3, 4), dt, seed=2)
        for layout, desc in kinds_of(data, ["c", "f", "reversed", "strided_neg", "bcast_offset", "readonly"]):
            for copy in (None, False, True):
                emit("dlpack", "from_dlpack", f"{dt}:{layout}:{copy}", [desc], {"copy": copy}, "array",
                     lambda ops: np.from_dlpack(ops[0], copy=copy))
            emit("dlpack", "ndarray.__dlpack__", f"{dt}:{layout}", [desc], {}, "array",
                 lambda ops: np.from_dlpack(CapsuleProducer(ops[0])))
    _, desc = operand(np.array(1, dtype=np.int64), "c")
    emit("dlpack", "ndarray.__dlpack_device__", "cpu", [desc], {}, "text",
         lambda ops: repr(ops[0].__dlpack_device__()))

    for dtype, layout in (("float32", "f"), ("bool", "reversed"), ("uint16", "empty"), ("complex128", "c")):
        data = np.arange(6).reshape(2, 3).astype(dtype)
        _, desc = operand(data, layout)
        emit("dlpack", "ndarray.__dlpack_device__", f"{dtype}:{layout}", [desc], {}, "text",
             lambda ops: repr(ops[0].__dlpack_device__()))
def gen_floating_point_errors():
    def call(ufunc, arrays, label, over=None, where=False):
        def apply(ops):
            with np.errstate(all="raise", over=over):
                if where:
                    return ufunc(ops[0], ops[1], where=ops[2], out=ops[3])
                return ufunc(*ops)

        params = {"ufunc": ufunc.__name__, "all": "raise"}
        if over is not None:
            params["over"] = over
        if where:
            params["where"] = True
        emit("fpstate", "errstate", label, [operand(x, "c")[1] for x in arrays], params, "array", apply)

    for dtype_name in FLOATS:
        dtype = np.dtype(dtype_name).type
        info = np.finfo(dtype)
        numerator = np.array([1, 0], dtype=dtype)
        call(np.divide, [numerator, dtype(0)], f"{dtype_name}:zero-and-invalid")
        call(np.divide, [dtype(info.smallest_subnormal), dtype(2)], f"{dtype_name}:divide-under")
        call(np.divide, [dtype(info.tiny), dtype(2)], f"{dtype_name}:exact-subnormal")
        call(np.divide, [dtype(info.max), dtype(0.5)], f"{dtype_name}:divide-over")
        call(np.add, [dtype(info.max), dtype(info.max)], f"{dtype_name}:add-over")
        call(np.subtract, [dtype(np.inf), dtype(np.inf)], f"{dtype_name}:subtract-invalid")
        call(np.multiply, [dtype(info.smallest_subnormal), dtype(0.5)], f"{dtype_name}:multiply-under")
        call(np.multiply, [np.array([info.tiny], dtype=dtype), np.nextafter(dtype(1), dtype(0))],
             f"{dtype_name}:multiply-rounds-inexact-to-smallest-normal")
        call(np.multiply, [np.array([np.nextafter(dtype(info.tiny), dtype(0))]), np.nextafter(dtype(1), dtype(2))],
             f"{dtype_name}:multiply-almost-exact-smallest-normal")
        call(np.sqrt, [np.array([-2, 9], dtype=dtype)], f"{dtype_name}:sqrt-invalid")
        call(np.exp, [np.array([1000, -1000], dtype=dtype)], f"{dtype_name}:exp-over")
        call(np.exp, [np.array([1000, -1000], dtype=dtype)], f"{dtype_name}:exp-under", over="ignore")
        call(np.exp, [np.array([-np.inf, 0], dtype=dtype)], f"{dtype_name}:exp-no-flags")
        call(np.divide, [numerator, np.array([2, 0], dtype=dtype), np.array([True, False]), np.zeros(2, dtype=dtype)],
             f"{dtype_name}:where-skips-invalid", where=True)

    for uint_dtype, float_dtype, bits in ((np.uint16, np.float16, 0x7C01),
                                         (np.uint32, np.float32, 0x7F800001),
                                         (np.uint64, np.float64, 0x7FF0000000000001)):
        sample = np.array([bits], dtype=uint_dtype).view(float_dtype)
        call(np.exp, [sample], f"{sample.dtype.name}:exp-signaling-nan")

    def get_modes(_):
        with np.errstate(all="warn", under="ignore"):
            return ",".join(np.geterr().values())

    def set_modes(_, all_mode, divide_mode):
        with np.errstate(all="ignore"):
            previous = np.seterr(all=all_mode, divide=divide_mode)
            return ",".join(previous.values()) + "/" + ",".join(np.geterr().values())

    def get_handler(_):
        with np.errstate(call=None):
            return repr(np.geterrcall())

    def set_handler(ops):
        with np.errstate(call=None, all="call"):
            events = []
            previous = np.seterrcall(lambda kind, flags: events.append(f"{kind}:{flags}"))
            np.divide(*ops)
            return repr(previous) + "/" + ",".join(events)

    emit("fpstate", "geterr", "modes", [], {}, "text", get_modes)
    for all_mode, divide_mode in [("raise", "ignore"), ("warn", "call"), (None, "log"), (None, "invalid-mode")]:
        emit("fpstate", "seterr", f"{all_mode}:{divide_mode}", [], {"all": all_mode, "divide": divide_mode}, "text",
             lambda ops: set_modes(ops, all_mode, divide_mode))
    emit("fpstate", "geterrcall", "none", [], {}, "text", get_handler)
    emit("fpstate", "seterrcall", "combined-status", [operand(np.array([1.0, 0.0]), "c")[1], operand(np.array(0.0), "c")[1]],
         {}, "text", set_handler)


def gen_floating_point_domains():
    def call(operation, name, values, dtype, masked=False):
        operands = [operand(np.asarray(values, dtype=dtype), "c")[1]]
        params = {"ufunc": operation.__name__, "all": "raise"}
        if masked:
            operands.extend([operand(np.array([False, True]), "c")[1],
                             operand(np.array([-23, -23], dtype=dtype), "c")[1]])
            params["where"] = True

        def run(ops):
            with np.errstate(all="raise"):
                return operation(ops[0], where=ops[1], out=ops[2]) if masked else operation(ops[0])

        emit("fpstate", "errstate", f"{np.dtype(dtype).name}:{operation.__name__}:{name}", operands, params, "array", run)

    for dtype in (np.float16, np.float32, np.float64):
        limits = np.finfo(dtype)
        for operation in (np.log, np.log2, np.log10):
            call(operation, "pole", [-1, -0.0, 1], dtype)
            call(operation, "domain", [-np.inf, np.inf], dtype)
            call(operation, "masked-domain", [-1, 1], dtype, masked=True)
        call(np.log1p, "pole", [-2, -1], dtype)
        call(np.log1p, "domain", [-2, np.inf], dtype)
        call(np.log1p, "masked-domain", [-2, 0], dtype, masked=True)
        for operation, values in ((np.arcsin, [1, 2]), (np.arccos, [-np.inf, -1]),
                                  (np.arccosh, [0, 1]), (np.arctanh, [0, 2])):
            call(operation, "domain", values, dtype)
        call(np.arctanh, "pole", [-1, 1, 2], dtype)
        call(np.reciprocal, "zero", [0, 1], dtype)
        call(np.reciprocal, "overflow", [limits.smallest_subnormal], dtype)
        call(np.reciprocal, "underflow", [limits.max], dtype)
        call(np.square, "overflow", [limits.max], dtype)
        call(np.square, "underflow", [limits.smallest_subnormal], dtype)
        call(np.square, "masked-overflow", [limits.max, 2], dtype, masked=True)
    call(np.log1p, "positive-normal-rounding", [np.finfo(np.float16).tiny], np.float16)
    call(np.log1p, "exact-min-subnormal", [np.finfo(np.float16).smallest_subnormal], np.float16)


def gen_floating_point_config():
    def modes(params):
        with np.errstate(under="ignore", **params):
            return ",".join(np.geterr().values())

    for params in ({"all": "ignore", "divide": "raise"}, {"all": "raise", "invalid": "ignore"},
                   {"all": "warn", "over": "call"}):
        emit("fpstate", "geterr", repr(params), [], params, "text", lambda _, p=params: modes(p))

    def verify_callback(kind):
        handler = io.StringIO() if kind == "writer" else lambda *_: None
        with np.errstate(call=handler):
            if kind == "nested":
                with np.errstate(call=None):
                    disabled = np.geterrcall() is None
                return repr(disabled) + "/" + repr(np.geterrcall() is handler)
            return repr(np.geterrcall() is handler)

    for kind in ("callback", "writer", "nested"):
        emit("fpstate", "geterrcall", kind, [], {"handler": kind}, "text", lambda _, k=kind: verify_callback(k))

    def install_callback(ops):
        with np.errstate(call=None, all="call"):
            events = []
            previous = np.seterrcall(lambda kind, flags: events.append(f"{kind}:{flags}"))
            np.divide(*ops)
            return repr(previous) + "/" + ",".join(events)

    for name, dtype, numerator, denominator in (("divide", "float16", [1], [0]),
                                                 ("invalid", "float32", [0], [0]),
                                                 ("integer-promotion", "int32", [1, 0], [0, 0])):
        args = [operand(np.asarray(value, dtype=dtype), "c")[1] for value in (numerator, denominator)]
        emit("fpstate", "seterrcall", name, args, {}, "text", install_callback)
def gen_ufunc_extrema_accumulate():
    def call(operands, fn, axis, dtype):
        return fn(operands[0], axis=axis, dtype=dtype, out=operands[1] if len(operands) > 1 else None)

    for ufunc in (np.maximum, np.minimum):
        fn = ufunc.accumulate
        op = f"ufunc.{ufunc.__name__}.accumulate"

        def scan(layout, descs, axis, dtype=None):
            params = {"axis": axis}
            if dtype is not None:
                params["dtype"] = dtype
            emit("ufunc_accumulate", op, layout, descs, params, "array",
                 lambda ops: call(ops, fn, axis, dtype))

        for dt in ALL13:
            data = values((2, 3, 4), dt, seed=1)
            if dt == "bool":
                data = np.arange(24).reshape(2, 3, 4) % 3 != 0
            for layout, desc in kinds_of(data, ["c", "f", "permuted", "strided_neg", "bcast_offset", "readonly"]):
                for ax in (0, -1, (1,)):
                    scan(f"{dt}:{layout}:{ax}", [desc], ax)

            _, line = operand(data.ravel(), "c")
            scan(f"{dt}:none", [line], None)
            scan(f"{dt}:empty", [operand(np.empty((3, 0), dtype=dt), "c")[1]], 1)
            if dt in FLOATS:
                samples = np.array([0.0, -0.0, np.inf, np.nan, -np.inf, np.nan], dtype=dt)
                scan(f"{dt}:special", [operand(samples, "c")[1]], 0)

        _, source = operand(np.array([2.25, 0, -0.0, 4.0], dtype=np.float64), "c")
        for dt in ("int16", "float16", "float32", "complex128", "bool"):
            _, output = operand(np.zeros(4, dtype=dt), "c")
            scan(f"dtype:{dt}", [source], 0, dt)
            scan(f"out:{dt}", [source, output], 0)
        _, wrong_out = operand(np.zeros(5, dtype=np.float64), "c")
        scan("wrong_out", [source, wrong_out], 0)
        _, readonly_out = operand(np.zeros(4, dtype=np.float64), "readonly")
        scan("readonly_out", [source, readonly_out], 3)
        _, matrix = operand(np.zeros((2, 3), dtype=np.int64), "c")
        for ax in (None, (), (0, 0), (0, 2), 2):
            scan(f"matrix_axis:{ax}", [matrix], ax)
        _, scalar = operand(np.array(1, dtype=np.int64), "c")
        for ax in (0, -1, 1, None, (), (0,)):
            scan(f"scalar_axis:{ax}", [scalar], ax)


def gen_ufunc_add_reduceat():
    def scan(layout, descs, indices, axis, dtype=None):
        params = {"indices": indices, "axis": axis}
        if dtype is not None:
            params["dtype"] = dtype
        emit("ufunc_reduceat", "ufunc.add.reduceat", layout, descs, params, "array",
             lambda ops: np.add.reduceat(ops[0], indices, axis=axis, dtype=dtype,
                                         out=ops[1] if len(ops) > 1 else None))

    for dt in ALL13:
        data = values((4, 4, 4), dt, seed=1)
        if dt == "bool":
            data = np.arange(64).reshape((4, 4, 4)) % 3 != 0
        for layout, desc in kinds_of(data, ["c", "f", "permuted", "strided_neg", "bcast_offset", "readonly"]):
            for ax in (0, -1, (1,)):
                scan(f"{dt}:{layout}:{ax}", [desc], [0, 2, 2, 1], ax)
        _, line = operand(data.ravel(), "c")
        scan(f"{dt}:none", [line], [0, 3], None)
        scan(f"{dt}:empty_indices", [line], [], 0)

    _, source = operand(np.array([2.25, 0.0, -0.0, 4.0], dtype=np.float64), "c")
    for dt in ("int16", "float16", "float32", "complex128", "bool"):
        _, output = operand(np.zeros(3, dtype=dt), "c")
        scan(f"dtype:{dt}", [source], [0, 1, 2], 0, dt)
        scan(f"out:{dt}", [source, output], [0, 1, 2], 0)
    for outshape in ((), (1,), (2, 2), (4,)):
        _, output = operand(np.zeros(outshape, dtype=np.float64), "c")
        scan(f"out_shape:{outshape}", [source, output], [0, 2], 0)
    for ax in ((), (0, 0), (0, 2), 2):
        scan(f"axis:{ax}", [source], [0], ax)
    for starts in ([-1], [4], [1, 4]):
        scan(f"bounds:{starts}", [source], starts, 0)
    _, scalar = operand(np.array(1, dtype=np.int64), "c")
    scan("scalar", [scalar], [0], 0)


def gen_ufunc_at():
    def index(spec, ops):
        if isinstance(spec, dict):
            if "op" in spec:
                return ops[spec["op"]]
            return tuple(index(item, ops) for item in spec["tuple"])
        if isinstance(spec, str):
            if spec == "...":
                return Ellipsis
            return slice(*(int(part) if part else None for part in spec.split(":")))
        return spec

    def update(label, a, b, selection, index_args=()):
        for ufunc in (np.add, np.maximum):
            def apply(ops, f=ufunc):
                f.at(ops[0], index(selection, ops), ops[1])
                return ops[0]

            emit("ufunc_at", f"ufunc.{ufunc.__name__}.at", label, [a, b, *index_args],
                 {"indices": selection}, "array", apply)

    for dt in ALL13:
        data = values((4, 4, 4), dt, seed=1)
        for layout, desc in kinds_of(data, ["c", "f", "permuted", "reversed", "strided_neg", "readonly", "bcast_offset"]):
            right = operand(values((4, 3, 1), dt, seed=2), "c")[1]
            update(f"{dt}:{layout}:consecutive", desc, right, {"tuple": [":", [3, -4, 3], "::-1"]})
            right = operand(values((3, 1), dt, seed=3), "c")[1]
            update(f"{dt}:{layout}:separated", desc, right, {"tuple": [[0, 0, 2], ":", [1, 2, 1]]})
        line = operand(values((4,), dt, seed=7), "strided_neg")[1]
        for value in (np.array(300, dtype="int64"), np.array(2.5), np.array([4, 3, 2], dtype="uint8")):
            update(f"{dt}:{value.dtype}:{value.shape}", line, operand(value, "c")[1], [0, 0, -1])

    line = operand(np.arange(4, dtype="int64"), "c")[1]
    rhs = operand(np.array(9, dtype="int64"), "c")[1]
    mask = operand(np.array([True, False, False, True]), "c")[1]
    index_array = operand(np.array([[0, 0], [-1, 1]], dtype="int32"), "f")[1]
    for selection in (":", "::-1", "...", None, False, -1, [], [2, 5], {"tuple": []}):
        update(f"simple:{selection}", line, rhs, selection)
    for idx in (mask, index_array):
        update(f"index-array:{idx['dtype']}:{idx['shape']}", line, rhs, {"op": 2}, [idx])
    bad_fortran = operand(np.array([[0, 8], [9, 1]], dtype="int64"), "f")[1]
    update("bounds-fortran-order", line, rhs, {"op": 2}, [bad_fortran])
    update("bad-broadcast", line, operand(np.array([[1, 2]], dtype="int64"), "c")[1], [0, 1])
    scalar = operand(np.array(3, dtype="int64"), "c")[1]
    for selection in ({"tuple": []}, True, False, "...", [0]):
        update(f"scalar:{selection}", scalar, rhs, selection)
def gen_complex64_storage():
    z = (np.arange(12, dtype=np.float32).reshape(3, 4) / 3).astype(np.complex64)
    z.imag = np.array([0., -0., -3.5, np.inf], dtype=np.float32)
    for layout, desc in kinds_of(z, ["c", "f", "c_offset", "permuted", "strided", "strided_neg", "readonly", "bcast", "empty_view"]):
        for api, fn in [("real", np.real), ("imag", np.imag)]:
            emit("complex64_storage", api, layout, [desc], {}, "array", lambda ops, fn=fn: fn(ops[0]))
        cast_targets = ("complex128", "float32", "bool")
        for dtype in cast_targets:
            emit("complex64_storage", "astype", f"{layout}:to:{dtype}", [desc], {"dtype": dtype}, "array",
                 lambda ops, dtype=dtype: ops[0].astype(dtype))
    for dtype in ["float16", "float32", "float64", "int32", "complex128"]:
        source = z.astype(dtype)
        for layout, desc in kinds_of(source, ["c", "f", "strided_neg", "bcast"]):
            emit("complex64_storage", "astype", f"{layout}:from:{dtype}", [desc], {"dtype": "complex64"}, "array",
                 lambda ops: ops[0].astype("complex64"))


def gen_complex64_arithmetic():
    rng = np.random.default_rng(715)
    z = np.array(rng.uniform(-1, 1, (2, 3, 5)) + 1j * rng.uniform(-1, 1, (2, 3, 5)), dtype="c8")
    layouts = ["c", "f", "c_offset", "permuted", "strided", "strided_neg", "bcast", "empty_view"]
    for layout, lhs in kinds_of(z, layouts):
        for right in (z * np.complex64(.3-.2j), z.real, z.real.astype("f8"), np.array(2-1j, dtype="c8")):
            rhs = operand(right, "c")[1]
            for op in ("add", "subtract", "multiply", "divide"):
                fn = getattr(np, op)
                emit("complex64_arithmetic", op, f"{layout}:rhs:{right.dtype}:{right.ndim}", [lhs, rhs], {},
                     "array", lambda ops, fn=fn: fn(*ops))
    z = np.array([complex(.1, .2), complex(-.5, .8660253882408142), complex(-0., -0.), complex(np.inf, np.nan)],
                 dtype="c8")
    for layout, lhs in kinds_of(z, ["c", "strided", "strided_neg", "reversed"]):
        emit("complex64_arithmetic", "abs", layout, [lhs], {}, "array", lambda ops: np.abs(ops[0]))
def gen_temporal_ufuncs():
    ticks = np.array([0, -(1 << 63), -17, 29, 60001, -86399999], dtype="int64").reshape(2, 3)
    for layout, data in kinds_of(ticks, ["c", "f", "reversed", "strided", "strided_neg", "bcast", "empty"]):
        for dtype in ("M8[2Y]", "M8[D]", "M8[ms]", "M8[as]", "m8[5s]"):
            emit("temporal", "isnat", f"{layout}:{dtype}", [data], {"dtype": dtype}, "array",
                 lambda ops, d=dtype: np.isnat(ops[0].view(d)))
            if dtype[0] == "m":
                continue
            for unit, tz in ((None, "naive"), ("auto", "UTC"), ("s", "UTC"), ("D", "naive")):
                def format_dates(ops, d=dtype, u=unit, z=tz):
                    result = np.datetime_as_string(ops[0].view(d), unit=u, timezone=z)
                    return result.dtype.str + ":" + "|".join(result.ravel(order="C").tolist())

                emit("temporal", "datetime_as_string", f"{layout}:{dtype}:{unit}:{tz}", [data],
                     {"dtype": dtype, "unit": unit, "tz": tz}, "text", format_dates)


def gen_business_days():
    dates = np.array([-1202, -31, 0, 31, 60, 19782, 19812, 19814, 20064, 20119, 23943, 65530],
                     dtype="int64").reshape(3, 4)
    ends = np.array([[-18461, 19620, 19813, 31]], dtype="int64")
    offsets = np.array([-100000, -27, 0, 5, 72, 547, -2, 100000, 1, -7, 6, 8], dtype="int32").reshape(3, 4)
    holidays = np.array([-(1 << 63), -12, 10, 31, 19788, 19812, 19813, 19815, 19813, 30001], dtype="int64")
    boundaries = operand(ends, "c")[1]
    offsets = operand(offsets, "strided_neg")[1]
    for mask in ("1111100", "Sun Mon Tue Thu Sat", "0000010", "1111111", "0000000"):
        for holiday_values in (holidays, np.empty(0, dtype="int64")):
            hols = operand(holiday_values, "c")[1]
            params = {"weekmask": mask}

            def calendar(ops, week=mask):
                cal = np.busdaycalendar(week, ops[0].view("M8[D]"))
                return repr(cal.weekmask.tolist()) + "/" + repr(cal.holidays.view("i8").tolist())

            emit("business_days", "busdaycalendar", f"{mask}:holidays={holiday_values.size}", [hols], params, "text", calendar)
            if mask == "0000000":
                continue
            for layout, data in kinds_of(dates, ["c", "f", "reversed", "strided_neg", "bcast"]):
                key = f"{layout}:{mask}:holidays={holiday_values.size}"
                emit("business_days", "busday_count", key, [data, boundaries, hols], params, "array",
                     lambda ops, week=mask: np.busday_count(ops[0].view("M8[D]"), ops[1].view("M8[D]"),
                                                          weekmask=week, holidays=ops[2].view("M8[D]")))
                for roll in ("following", "preceding", "modifiedfollowing", "modifiedpreceding", "nat", "raise"):
                    emit("business_days", "busday_offset", f"{key}:{roll}", [data, offsets, hols],
                         dict(params, roll=roll), "array",
                         lambda ops, week=mask, roll=roll: np.busday_offset(ops[0].view("M8[D]"), ops[1], roll=roll,
                                                                          weekmask=week, holidays=ops[2].view("M8[D]")).view("i8"))
def gen_genfromtxt():
    def call(name, lines, converter_cols=(), **kwargs):
        def read(_):
            options = dict(kwargs)
            if isinstance(options.get("missing_values"), dict):
                options["missing_values"] = {int(k): v for k, v in options["missing_values"].items()}
            if isinstance(options.get("filling_values"), dict):
                options["filling_values"] = {int(k): v for k, v in options["filling_values"].items()}
            if converter_cols:
                options["converters"] = {i: lambda s: float(s.removesuffix("%")) / 100 for i in converter_cols}
            result = np.genfromtxt(lines, **options)
            return (result.data, result.mask) if options.get("usemask") else result

        params = dict(kwargs, lines=lines, converter_cols=converter_cols)
        emit("genfromtxt", "genfromtxt", name, [], params, "tuple" if kwargs.get("usemask") else "array", read)

    floats = ["# header", "1.5,,-0.0", "inf,NA,-inf", "0x20,1_000,2.5", "١.٥, 7,8"]
    for dtype in ["float16", "float32", "float64"]:
        for mask in (False, True):
            for minrank in (0, 1, 2):
                call(f"{dtype}:mask={mask}:ndmin={minrank}", floats, delimiter=",", dtype=dtype, ndmin=minrank,
                     usemask=mask, missing_values="NA,1.5")
                call(f"{dtype}:fill:mask={mask}:ndmin={minrank}", floats, delimiter=",", dtype=dtype, ndmin=minrank,
                     usemask=mask, missing_values={"1": ["NA", "7"]}, filling_values={"0": -3, "1": 12})
    for dtype in ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]:
        call(dtype, ["12.7,,3", "4,?,9_0", "7,2,3"], delimiter=",", dtype=dtype, filling_values=0, usemask=True)
        call(f"{dtype}:strict", ["1.7,,3"], delimiter=",", dtype=dtype, loose=False, filling_values=0)
    call("boolean", ["True,false,", "fAlSe, true,1"], delimiter=",", dtype="bool", usemask=True)
    call("boolean:strict", ["True,false,", "fAlSe, true,1"], delimiter=",", dtype="bool", loose=False)
    call("boolean:strip", ["True,false,", "fAlSe, true,True"], delimiter=",", dtype="bool", autostrip=True, usemask=True)
    call("complex", ["(1+2j),-j", "1E-3+3J,?", "inf,1_1j"], delimiter=",", dtype="complex128", usemask=True, missing_values="?")
    for name, lines in [("bool", ["true,","false,"]), ("int", [",1",",2"]),
                        ("floating", ["1.2,","2.4,"]), ("float-promotion", ["1,-1","2.5,3.4"]),
                        ("complex", ["1j,2j","3j,4j"])]:
        call(f"infer:{name}", lines, dtype=None, delimiter=",", usemask=True)
    for lines in ([], ["1"], ["1,2"], ["1", "2"]):
        for minrank in (0, 1, 2):
            for unpack in (False, True):
                call(f"shape:{len(lines)}:{max(map(len, lines), default=0)}:{minrank}:{unpack}",
                     lines, delimiter=",", ndmin=minrank, usemask=True, unpack=unpack)
    call("select", ["1,2,3", "4,5,6", "7,8,9"], delimiter=",", usecols=[-1, 0, 0], usemask=True, unpack=True)
    call("select:int", ["1,2,3", "4,5,6", "7,8,9"], delimiter=",", usecols=-2)
    call("select:error", ["1,2,3", "4", "7,8,9"], delimiter=",", usecols=[1])
    call("select:skip", ["1,2,3", "4", "7,8,9"], delimiter=",", usecols=[1], invalid_raise=False)
    call("fixed", ["001002003", "010020030"], delimiter=3)
    call("variable", ["123456", "987654", "133"], delimiter=[1, 2, 3], usemask=True)
    call("tokens", [" # ignored", "1::2::3 %% comment", "4::  ::6"], delimiter="::", comments="%%",
         usemask=True, skip_header=1)
    call("whitespace", ["\t1\u001c2 3\n", "4 \t5 6"], usemask=True)
    call("footer", ["ignore", "1,2", "# line", "3,4", "5"], delimiter=",", skip_header=1, skip_footer=1)
    call("header", ["ignore", "ignore", "# line", "1,2", "3", "4,5"], delimiter=",", skip_header=2)
    call("limits", ["1,2", "# line", "3,4", "5"], delimiter=",", max_rows=2)
    call("limits:conflict", ["1,2"], delimiter=",", max_rows=2, skip_footer=1)
    call("limits:zero", ["1,2"], delimiter=",", max_rows=0)
    call("strict-order", ["1,unknown", "unknown,2"], delimiter=",", loose=False)
    call("shape-before-strict", ["1,?", "2,3,4"], delimiter=",", loose=False)
    call("converted", ["25%,1,75%", "50%,2,--"], converter_cols=(2, 0), delimiter=",",
         filling_values={2: 0.25}, missing_values="--", usemask=True)
    call("converted:footer", ["25%,1,75%", "50%,2,--", "200%,3,--"], converter_cols=(2, 0),
         delimiter=",", missing_values="--", usemask=True, skip_footer=1)


def gen_record_io():
    from numpy.lib.format import dtype_to_descr

    def record_text(result):
        return repr(dtype_to_descr(result.dtype)) + ":" + repr(list(result.shape)) + ":" + result.tobytes().hex()

    integers = np.array([[1, -5, 3], [9, -2, 0]], dtype="int16")
    decimals = np.array([[1.25, -3.5, 0], [-0., 1.5, np.inf]], dtype="float64")
    for layout, left in kinds_of(integers, ["c", "f", "reversed", "strided_neg", "bcast", "empty"]):
        right = operand(decimals, layout)[1]
        for formats in (None, "i4,f4", "i2,>f8", "f8,f8"):
            emit("records", "rec.fromarrays", f"{layout}:{formats}", [left, right],
                 {"formats": formats, "names": "quantity, rate"}, "text",
                 lambda ops, f=formats: record_text(np.rec.fromarrays(ops, formats=f, names="quantity, rate")))

    for left_type, right_type in (("int32", "float32"), ("bool", "float16"), ("uint8", "complex128")):
        left = operand(integers.astype(left_type), "c")[1]
        right = operand(decimals.astype(right_type), "reversed")[1]
        emit("records", "rec.fromarrays", f"{left_type}:{right_type}", [left, right],
             {"formats": None, "names": "quantity, rate"}, "text",
             lambda ops: record_text(np.rec.fromarrays(ops, names="quantity, rate")))

    for name, text, regexp, dtype, binary in (
        ("mixed", "bad\n10 2.25\n-5 -1.5\n", r"(-?\d+)\s+(-?\d+\.\d+)", "i4,>f8", False),
        ("one capture", "abc 18def 42", r"(\d+)", ">i4,", False),
        ("whole match", "abc -8def 42", r"-?\d+", "i4,", False),
        ("regroup bytes", "a b c d", r"(\w)", "S1,S1", False),
        ("binary", "9 é", r"(\d+) (.)", "i2,S1", True),
        ("empty", "not a row", r"(\d+) (\d+)", "i4,", False),
        ("field mismatch", "1 2", r"(\d+) (\d+)", "i4,", False),
        ("scalar dtype", "1 2", r"(\d+) (\d+)", "i4", False),
    ):
        def fromregex(_, text=text, regexp=regexp, dtype=dtype, binary=binary):
            file = io.BytesIO(text.encode("latin-1")) if binary else io.StringIO(text)
            return record_text(np.fromregex(file, regexp, dtype))

        emit("records", "fromregex", name, [], {"text": text, "regexp": regexp, "dtype": dtype, "binary": binary}, "text", fromregex)


def gen_genfromtxt_records():
    from numpy.lib.format import dtype_to_descr
    from numpy.ma import MaskedArray

    def describe(result):
        if isinstance(result, list):
            return ";".join(describe(column) for column in result)
        if isinstance(result, MaskedArray):
            return describe(result.data) + "/" + describe(result.mask)
        return repr(dtype_to_descr(result.dtype)) + ":" + repr(list(result.shape)) + ":" + result.tobytes().hex()

    def call(name, lines, **kwargs):
        params = dict(kwargs, lines=lines, converter_cols=(), delimiter=",")
        emit("records", "genfromtxt.records", name, [], params, "text",
             lambda _: describe(np.genfromtxt(lines, delimiter=",", **kwargs)))

    lines = ["# A Name,Values,flag", "12,1.5,True", "9,,False"]
    for ndmin in (0, 1, 2):
        for usemask in (False, True):
            call(f"header:{ndmin}:mask={usemask}", lines, dtype=None, names=True, ndmin=ndmin, usemask=usemask)
            call(f"packed:{ndmin}:mask={usemask}", ["1,2.5", "3,4.0"], dtype="i1,>f8", ndmin=ndmin, usemask=usemask)
            call(f"unpack:{ndmin}:mask={usemask}", lines, dtype=None, names=True, ndmin=ndmin, usemask=usemask, unpack=True)
            call(f"single:{ndmin}:mask={usemask}", ["value", "12"], dtype=None, names=True, ndmin=ndmin, usemask=usemask, unpack=True)

    call("fill:selected", ["id,cost,name", "12,1.5,abc", "9,,aa"], dtype=None, names=True,
         usecols=["name", "cost"], usemask=True, filling_values={"cost": -1})
    call("names:cleanup", ["1,2.5,9,abc", "2,3.5,8,de"], dtype=None, names=["i d", "co!st", "file", "FiLe"],
         case_sensitive="lower", excludelist=["cost"], replace_space="_")
    call("inferred", ["3,4.3,a", "-2,-0.2,abc"], dtype=None)
    call("header-only", ["id,score"], dtype=None, names=True, usemask=True)
    call("no-header", [], dtype=None, names=True)
    call("short-names", ["1,2", "3,4"], dtype=None, names=["one"])
    call("partial-dtype-names", ["1,x", "2,y"], dtype="i4,f8", names=["one"])
    call("keep-descriptor-order", ["1,2", "3,4"], dtype="i4,f8", names=["a", "b"], usecols=["b", "a"])
    call("legacy-bytes", ["1,é,a", "2,a,b"], dtype=None, encoding="bytes")
    call("legacy-unicode", ["1,é,μ", "2,a,b"], dtype=None, encoding="bytes")
    call("empty-typed", [], dtype="f8", names=["a", "b"], usemask=True)
    call("reserved-name", ["1,2,3"], dtype=None, names=["", "f0", "c"])
    call("duplicate-name", ["1,2,3"], dtype=None, names=["x", "x", "x_1"])
    call("typed-duplicate-name", ["1,2,3"], dtype="f8", names=["x", "x", "x_1"])
    call("opaque-field", ["abc,1", "é,2"], dtype="V4,i1")
    call("header-multiple-comments", ["prefix # heading,value # tail,end", "1,2,3"], dtype=None, names=True)
    call("default-format-existing", ["1,2"], dtype="i4,f8", defaultfmt="col_%02d")
    call("default-format-explicit", ["1,abc"], dtype=None, names=["", "word"], defaultfmt="col_%02d")
    call("typed-short-names", ["1,2,3"], dtype="f8", names=["a", "b"])
    call("typed-long-names", ["1,2,3"], dtype="f8", names=["a", "b", "c", "d"])


def gen_ufunc_reduction_methods():
    def check(ufunc, method, layout, descs, **params):
        def call(ops):
            kw = dict(params)
            indices = kw.pop("indices", None)
            if kw.pop("out", False):
                kw["out"] = ops[1]
            if kw.pop("mask", False):
                kw["where"] = ops[-1]
            args = (ops[0], indices) if method == "reduceat" else (ops[0],)
            return getattr(ufunc, method)(*args, **kw)

        emit("ufunc_reductions", f"ufunc.{ufunc.__name__}.{method}", layout, descs, params, "array", call)

    for dtype in ALL13:
        data = values((3, 4, 5), dtype, seed=1) if dtype != "bool" else np.arange(60).reshape(3, 4, 5) % 3 != 0
        for layout, desc in kinds_of(data, ["c", "f", "permuted", "strided_neg", "bcast_offset"]):
            label = f"{dtype}:{layout}"
            for ufunc in (np.add, np.multiply, np.maximum, np.minimum):
                check(ufunc, "reduce", label, [desc], axis=(0, -1), keepdims=True)
            for ufunc in (np.add, np.multiply):
                check(ufunc, "accumulate", label, [desc], axis=-2)
            for ufunc in (np.multiply, np.maximum, np.minimum):
                check(ufunc, "reduceat", label, [desc], axis=(1,), indices=[0, 2, 2, 1])

    source = operand(np.array([[130, 127, 128], [0, -2, 1]], dtype="int64"), "c")[1]
    mask = operand(np.array([True, False, True]), "c")[1]
    output = operand(np.zeros(2, dtype="float64"), "c")[1]
    empty = operand(np.zeros((2, 0), dtype="int8"), "c")[1]
    scalar = operand(np.array(4, dtype="float32"), "c")[1]
    for ufunc in (np.add, np.multiply, np.maximum, np.minimum):
        check(ufunc, "reduce", "default_axis", [source])
        check(ufunc, "reduce", "all_axes", [source], axis=None)
        check(ufunc, "reduce", "no_axes", [source], axis=())
        check(ufunc, "reduce", "scalar", [scalar], axis=-1)
        check(ufunc, "reduce", "empty", [empty], axis=-1)
        check(ufunc, "reduce", "empty_without_initial", [empty], axis=-1, initial=None)
        check(ufunc, "reduce", "mask_without_initial", [source, mask], axis=-1, initial=None, mask=True)
        for initial in (None, 3):
            check(ufunc, "reduce", f"cast_out:{initial}", [source, output], axis=-1,
                  dtype="int8", initial=initial, out=True)
        check(ufunc, "reduce", "seed_mask_dtype_out", [source, output, mask], axis=-1,
              dtype="int8", initial=3, out=True, mask=True)
    for ufunc in (np.add, np.multiply):
        check(ufunc, "accumulate", "scalar_error", [scalar])
        check(ufunc, "accumulate", "multiple_axes", [source], axis=None)
        check(ufunc, "accumulate", "empty", [empty], axis=-1)
        check(ufunc, "accumulate", "cast_out", [source, operand(np.zeros((2, 3), dtype="float32"), "c")[1]],
              axis=-1, dtype="int16", out=True)
    for ufunc in (np.multiply, np.maximum, np.minimum):
        check(ufunc, "reduceat", "empty_indices", [source], axis=-1, indices=[])
        check(ufunc, "reduceat", "cast_out", [source, operand(np.zeros((2, 2), dtype="float32"), "c")[1]],
              axis=-1, dtype="int8", indices=[0, 2], out=True)
        check(ufunc, "reduceat", "out_of_bounds", [source], axis=-1, indices=[3])
        special = operand(np.array([0, -0.0, np.nan, 1, -np.inf, np.nan], dtype="float64"), "c")[1]
        check(ufunc, "reduceat", "nan_zero", [special], indices=[0, 2, 4])

DISCRETE_OUTER_UFUNCS = ("bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift", "gcd", "lcm")
UFUNC_OUTER_LAYOUTS = (("c", "c"), ("f", "f"), ("strided_neg", "c_offset"), ("bcast_offset", "reversed"))


def gen_ufunc_outer_methods():
    names = (
        "add", "subtract", "multiply", "true_divide", "floor_divide", "power", "float_power", "remainder", "fmod",
        "maximum", "minimum", "fmax", "fmin", "equal", "not_equal", "less", "less_equal", "greater", "greater_equal",
        "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift", "gcd", "lcm",
        "hypot", "arctan2", "logaddexp", "logaddexp2", "nextafter", "copysign", "heaviside", "divmod",
    )
    complex_ok = {"add", "subtract", "multiply", "true_divide", "power", "float_power", "maximum", "minimum",
                  "fmax", "fmin", "equal", "not_equal", "logical_and", "logical_or", "logical_xor"}

    def check(name, layout, descriptors, **params):
        def call(ops):
            kw = {}
            if "dtype" in params:
                kw["dtype"] = params["dtype"]
            if params.get("out"):
                kw["out"] = (ops[2], ops[3]) if name == "divmod" else ops[2]
            if params.get("mask"):
                kw["where"] = ops[-1]
            return getattr(np, name).outer(ops[0], ops[1], **kw)

        emit("ufunc_outer", f"ufunc.{name}.outer", layout, descriptors, params,
             "tuple" if name == "divmod" else "array", call)

    for name in names:
        dtypes = ["int16", "uint64"] if name in DISCRETE_OUTER_UFUNCS else ["int16", "float32", "float64"]
        if name in complex_ok:
            dtypes += ["complex128"]
        for dtype in dtypes:
            left = values((2, 3), dtype, seed=1, lo=1, hi=4)
            right = values((3, 2), dtype, seed=2, lo=1, hi=3)
            # Integral exponents use the bit-exact complex power loop shared with the elementwise ufunc.
            # The fractional/complex exponent branch's libm difference is already tracked as F5.
            if dtype == "complex128" and name in ("power", "float_power"):
                right = values((3, 2), "int16", seed=2, lo=1, hi=3).astype(dtype)
            for lhs, rhs in UFUNC_OUTER_LAYOUTS:
                pair = [operand(left, lhs)[1], operand(right, rhs)[1]]
                check(name, f"{dtype}:{lhs}:{rhs}", pair)
        left = operand(np.array([2, 3], dtype="int16"), "c")[1]
        right = operand(np.array(2, dtype="int16"), "c")[1]
        check(name, "scalar_rhs", [left, right])
        empty = operand(np.zeros((0, 2), dtype="int16"), "c")[1]
        check(name, "empty", [empty, left])
        mask = operand(np.array([True, False], dtype="bool"), "c")[1]
        expected = getattr(np, name).outer(np.array([2, 3], dtype="int16"), np.int16(2))
        outputs = [operand(np.full_like(slot, 7), "strided_neg")[1]
                   for slot in (expected if name == "divmod" else (expected,))]
        check(name, "masked_out", [left, right, *outputs, mask], out=True, mask=True)


def gen_ufunc_outer_int32():
    """Widen the discrete outer matrix at the end so the established cases keep their IDs."""
    left = values((2, 3), "int32", seed=1, lo=1, hi=4)
    right = values((3, 2), "int32", seed=2, lo=1, hi=3)
    for name in DISCRETE_OUTER_UFUNCS:
        outer = getattr(np, name).outer
        for lhs, rhs in UFUNC_OUTER_LAYOUTS:
            pair = [operand(left, lhs)[1], operand(right, rhs)[1]]
            emit("ufunc_outer", f"ufunc.{name}.outer", f"int32:{lhs}:{rhs}", pair, {}, "array",
                 lambda operands: outer(*operands))


def gen_ufunc_nan_extrema_methods():
    def check(ufunc, method, label, descs, **params):
        def call(ops):
            kw = {key: value for key, value in params.items() if key not in ("indices", "mask")}
            if params.get("mask"):
                kw["where"] = ops[1]
            args = (ops[0], params["indices"]) if method == "reduceat" else (ops[0],)
            return getattr(ufunc, method)(*args, **kw)

        emit("ufunc_nan_extrema", f"ufunc.{ufunc.__name__}.{method}", label, descs, params, "array", call)

    for ufunc in (np.fmax, np.fmin):
        for dtype in ("bool", "int8", "uint64", "float16", "float32", "float64", "complex128"):
            if dtype in ("float16", "float32", "float64", "complex128"):
                data = np.array([[np.nan, 2, np.nan, -1], [np.nan, np.nan, 4, 0],
                                 [np.nan, np.nan, np.nan, np.nan]], dtype=dtype)
            else:
                data = values((3, 4), dtype, seed=1)
            for layout, desc in kinds_of(data, ["c", "f", "strided_neg", "bcast_offset"]):
                tag = f"{dtype}:{layout}"
                check(ufunc, "reduce", tag, [desc], axis=1)
                check(ufunc, "accumulate", tag, [desc], axis=-1)
                check(ufunc, "reduceat", tag, [desc], axis=(1,), indices=[0, 2, 2, 1])
        mask = operand(np.array([True, False, True, False]), "c")[1]
        check(ufunc, "reduce", "seeded_mask", [desc, mask], axis=1, dtype="float32", initial=3, mask=True)
        check(ufunc, "reduce", "unseeded_mask", [desc, mask], axis=1, mask=True)
        empty = operand(np.empty((0, 4), dtype="float32"), "c")[1]
        check(ufunc, "reduce", "empty", [empty], axis=0)
        check(ufunc, "accumulate", "empty", [empty], axis=0)
        check(ufunc, "reduceat", "empty", [empty], axis=0, indices=[])

def gen_ufunc_bit_reduction_methods():
    def check(ufunc, method, label, descs, **params):
        def call(ops):
            kw = {key: value for key, value in params.items() if key not in ("indices", "mask", "out")}
            if params.get("out"):
                kw["out"] = ops[1]
            if params.get("mask"):
                kw["where"] = ops[-1]
            args = (ops[0], params["indices"]) if method == "reduceat" else (ops[0],)
            return getattr(ufunc, method)(*args, **kw)

        emit("ufunc_bit_reductions", f"ufunc.{ufunc.__name__}.{method}", label, descs, params, "array", call)

    for ufunc in (np.logical_and, np.logical_or, np.logical_xor, np.bitwise_and, np.bitwise_or, np.bitwise_xor):
        logical = ufunc.__name__.startswith("logical_")
        dtypes = ["bool", *INTS, "float32", "complex128"] if logical else ["bool", *INTS]
        for dtype in dtypes:
            data = values((3, 4), dtype, seed=1)
            data[:, 1] = 0
            for layout, desc in kinds_of(data, ["c", "f", "strided_neg", "bcast_offset"]):
                tag = f"{dtype}:{layout}"
                check(ufunc, "reduce", tag, [desc], axis=(0, 1))
                check(ufunc, "accumulate", tag, [desc], axis=-1)
                check(ufunc, "reduceat", tag, [desc], axis=(1,), indices=[0, 2, 2, 1])
        empty = operand(np.empty((2, 0), dtype="uint64"), "c")[1]
        source = operand(np.array([[2, 3, 4, 5], [1, 0, 9, 6]], dtype="uint8"), "c")[1]
        mask = operand(np.array([True, False, True, False]), "c")[1]
        output = operand(np.zeros(2, dtype="int16"), "c")[1]
        scan_out = operand(np.zeros((2, 4), dtype="int16"), "reversed")[1]
        indexed_out = operand(np.zeros((2, 2), dtype="float32" if logical else "int16"), "f")[1]
        check(ufunc, "reduce", "empty", [empty], axis=-1)
        check(ufunc, "reduce", "empty_none", [empty], axis=-1, initial=None)
        check(ufunc, "reduce", "masked_out", [source, output, mask], axis=-1, initial=3, out=True, mask=True)
        check(ufunc, "reduce", "mask_without_seed", [source, mask], axis=-1, mask=True)
        check(ufunc, "reduce", "mask_no_identity", [source, mask], axis=-1, initial=None, mask=True)
        check(ufunc, "accumulate", "out", [source, scan_out], axis=-1, out=True)
        check(ufunc, "reduceat", "out", [source, indexed_out], axis=-1, indices=[0, 2], out=True)
        bad_dtype = "int32" if logical else "float32"
        check(ufunc, "reduce", "invalid_dtype", [source], dtype=bad_dtype)


def gen_ufunc_indexed_methods():
    operators = (np.subtract, np.multiply, np.true_divide, np.remainder, np.minimum, np.fmax, np.fmin,
                 np.logical_and, np.logical_or, np.logical_xor, np.bitwise_and, np.bitwise_or, np.bitwise_xor,
                 np.negative, np.absolute, np.square)

    def update(fn, label, a, selection, b=None):
        def apply(ops):
            indices = selection
            if isinstance(selection, dict):
                indices = tuple(slice(None) if item == ":" else item for item in selection["tuple"])
            fn.at(ops[0], indices, *ops[1:])
            return ops[0]

        operands = [a] if b is None else [a, b]
        name = "true_divide" if fn is np.true_divide else fn.__name__
        emit("ufunc_indexed", f"ufunc.{name}.at", label, operands, {"indices": selection}, "array", apply)

    for fn in operators:
        for dtype in (*ALL13, "complex64"):
            line = np.array([2, 3, 4, 1], dtype=dtype)
            for layout, a in kinds_of(line, ["c", "strided_neg", "readonly"]):
                b = operand(np.array([2, 3, 2], dtype=dtype), "c")[1] if fn.nin == 2 else None
                update(fn, f"{dtype}:{layout}:repeat", a, [0, 0, -1], b)

        data = np.arange(1, 13, dtype="int16").reshape(3, 4)
        for layout, a in kinds_of(data, ["c", "f", "permuted", "strided_neg", "bcast_offset"]):
            b = operand(np.array([2, 3, 2], dtype="int64"), "c")[1] if fn.nin == 2 else None
            update(fn, f"{layout}:broadcast", a, {"tuple": [":", [0, 0, -1]]}, b)

        a = operand(np.array([1, 3, 2], dtype="int16"), "c")[1]
        b = operand(np.array(2.5, dtype="float32"), "c")[1] if fn.nin == 2 else None
        for indices in ([0, 0, -1], [], True, False, [0, 5]):
            update(fn, f"cast:{indices}", a, indices, b)

    for fn in (np.minimum, np.fmax, np.fmin, np.absolute, np.negative):
        for dtype in ("float16", "float32", "float64", "complex64", "complex128"):
            a = operand(np.array([np.nan, 0., -0., 4.], dtype=dtype), "c")[1]
            b = operand(np.array([1., -0., 0., np.nan], dtype=dtype), "c")[1] if fn.nin == 2 else None
            update(fn, f"{dtype}:nan-zero", a, [0, 1, 2, 3], b)



def gen_ufunc_dtype_resolution():
    operators = (
        "add", "subtract", "multiply", "true_divide", "floor_divide", "power", "float_power", "remainder",
        "fmod", "maximum", "minimum", "fmax", "fmin", "equal", "not_equal", "less", "less_equal",
        "greater", "greater_equal", "logical_and", "logical_or", "logical_xor", "bitwise_and", "bitwise_or",
        "bitwise_xor", "left_shift", "right_shift", "gcd", "lcm", "hypot", "arctan2", "logaddexp",
        "logaddexp2", "nextafter", "copysign", "heaviside", "divmod",
    )
    numeric = ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16")
    weak = {"#int": int, "#float": float, "#complex": complex}

    def case(name, left, right, *, outputs=None, signature=None, casting="same_kind", reduction=False):
        operator = getattr(np, name)
        dtypes = (left, right, *((None,) * operator.nout if outputs is None else outputs))
        args = {"dtypes": dtypes, "signature": signature, "casting": casting, "reduction": reduction}
        descs = tuple(None if item is None else weak[item] if item in weak else np.dtype(item) for item in dtypes)
        sig = tuple(None if item is None else type(np.dtype(item)) for item in signature) if isinstance(signature, tuple) else signature
        options = {"casting": casting, "reduction": reduction}
        if sig is not None:
            options["signature"] = sig
        label = f"{left}:{right}:{casting}{':reduce' if reduction else ''}"
        emit("ufunc_dtype_resolution", f"ufunc.{name}.resolve_dtypes", label, [], args, "text",
             lambda _: "\n".join(repr(item) for item in operator.resolve_dtypes(descs, **options)))

    for name in operators:
        for dtype in numeric:
            case(name, dtype, dtype)
        for left, right in (("i2", "u2"), ("i1", "u8"), ("u8", "i2"), ("f2", "i4"), ("f4", "f8"),
                            ("c8", "i4"), ("#int", "f4"), ("#float", "i2"), ("#complex", "f4")):
            case(name, left, right)
        case(name, "i2", "i2", casting="no")
        case(name, "i2", "f8", casting="safe")
        case(name, "i2", "f8", signature="ff->f" if name != "divmod" else "ff->ff")
        case(name, "i2", "i2", signature="f")
        case(name, None, "i2", reduction=True)
        case(name, "i2", "i2", reduction=True)
        case(name, None, "?", reduction=True)
        if name != "divmod":
            case(name, "f4", "f4", outputs=("i2",), casting="same_kind")
            case(name, "i2", "i2", reduction=True, signature=("f4", None, None))

    for name in ("add", "subtract", "multiply", "true_divide", "floor_divide", "remainder", "maximum",
                 "minimum", "fmax", "fmin", "equal", "divmod"):
        case(name, "m8[D]", "m8[h]")
        case(name, "M8[D]", "m8[h]")
    for name in ("add", "multiply", "maximum", "minimum", "equal", "logical_and", "fmax"):
        case(name, "U2", "U3")
        case(name, "T", "T")
    case("multiply", "U2", "i2")
    case("multiply", "U2", "i2", outputs=("U6",))
    case("multiply", "T", "u8")
    case("add", "U2", "U3", outputs=("U2",))
    case("add", "T", "U2")
    case("add", None, "U2", reduction=True)
    case("add", None, "T", reduction=True)
    case("divmod", "f4", "f4", outputs=(None, "i2"))
    case("divmod", "u1", "i1", signature=(None, None, "i2", None))
    case("equal", "i2", "i2", reduction=True, signature=("?", None, None))
    case("equal", "m8[D]", "i2", signature=(None, None, "?"), casting="unsafe")
    case("logical_and", "i2", "f8", signature=(None, "f4", None))
    case("logical_and", "T", "U2", signature=(None, "f4", None))
    case("add", "T", "U2", signature=(None, None, "i2"))
    case("add", "m8[D]", "i2", signature=("i2", None, None), casting="unsafe")
    case("add", "#int", "i2", signature=(None, None, "?"))
    case("multiply", "f4", "m8[D]", reduction=True, signature=("f4", None, None))



SECTIONS = [gen_linalg, gen_histogram, gen_equiv_memory_shapes, gen_apply_bmat, gen_text, gen_ndarray,
            gen_attributes, gen_objects, gen_aliases, gen_scalar_types, gen_dragon4, gen_cumulative_initial, gen_ndim,
            gen_batch7, gen_scalar_numeric, gen_dlpack, gen_floating_point_errors, gen_floating_point_domains,
            gen_floating_point_config, gen_ufunc_extrema_accumulate, gen_ufunc_add_reduceat, gen_ufunc_at,
            gen_complex64_storage, gen_complex64_arithmetic, gen_temporal_ufuncs, gen_business_days,
            gen_genfromtxt, gen_record_io, gen_genfromtxt_records, gen_ufunc_reduction_methods, gen_ufunc_outer_methods, gen_ufunc_nan_extrema_methods, gen_ufunc_bit_reduction_methods,
            gen_ufunc_indexed_methods, gen_ufunc_dtype_resolution, gen_ufunc_outer_int32]


def write_jsonl(path, cases):
    """Write cases as JSONL (LF line ends, compact separators) and report the count."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        for c in cases:
            # allow_nan=False: the C# reader is strict JSON, so a NaN / inf that slipped into a param must fail here.
            f.write(json.dumps(c, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {len(cases)} cases -> {path}")


def main():
    """Generate the surface tier (see the module docstring for the flags)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--uncarved", metavar="DIR", help="write the whole matrix (no carve) into DIR instead")
    args = ap.parse_args()
    for section in SECTIONS:
        section()
    counts = collections.Counter(c["op"] for c in CASES)
    print(f"{len(CASES)} cases over {len(counts)} op keys")
    if args.uncarved:
        write_jsonl(os.path.join(args.uncarved, "surface.jsonl"), CASES)
        return
    kept, carved = [], []
    for c in CASES:
        gap = _gap_of(c)
        if gap:
            c["gap"] = gap
            carved.append(c)
        else:
            kept.append(c)
    write_jsonl(os.path.join(CORPUS, "surface.jsonl"), kept)
    write_jsonl(os.path.join(GAP_DIR, "surface_gaps.jsonl"), carved)


if __name__ == "__main__":
    main()
