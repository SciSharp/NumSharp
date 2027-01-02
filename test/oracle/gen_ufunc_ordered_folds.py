#!/usr/bin/env python3
"""Record arithmetic, integer and real ufunc folds from the pinned NumPy."""

import os
from itertools import product

import numpy as np

import gen_surface_oracle as surface


ARITHMETIC = ("subtract", "true_divide", "floor_divide", "power", "float_power", "remainder", "fmod")
INTEGER = ("left_shift", "right_shift", "gcd", "lcm")
REAL = ("hypot", "arctan2", "logaddexp", "logaddexp2", "nextafter", "copysign", "heaviside")
METHODS = ("reduce", "accumulate", "reduceat")


def record(name, method, label, operands, **params):
    def run(arrays):
        kw = {k: v for k, v in params.items() if k not in ("indices", "out", "mask", "err")}
        if params.get("out"):
            kw["out"] = arrays[1]
        if params.get("mask"):
            kw["where"] = arrays[-1]
        args = (arrays[0], params["indices"]) if method == "reduceat" else (arrays[0],)
        with np.errstate(all=params.get("err", "ignore")):
            return getattr(getattr(np, name), method)(*args, **kw)

    surface.emit("ufunc_ordered_folds", f"ufunc.{name}.{method}", label, operands, params, "array", run)


def descriptor(values, dtype, layout="c"):
    return surface.operand(np.array(values, dtype=dtype), layout)[1]


def matrix():
    dtypes = ["bool", *surface.INTS, "float16", "float32", "float64", "complex64", "complex128"]
    for name in (*ARITHMETIC, *INTEGER, *REAL):
        for dtype in dtypes:
            values = np.array([[2, 1, 0, 2], [3, 0, 1, 2], [1, 2, 2, 0]], dtype=dtype)
            for layout, a in surface.kinds_of(values, ["c", "f", "strided_neg", "bcast_offset"]):
                label = f"{dtype}:{layout}"
                record(name, "reduce", label, [a], axis=-1, keepdims=True)
                record(name, "accumulate", label, [a], axis=(1,))
                record(name, "reduceat", label, [a], axis=-1, indices=[0, 3, 3, 1])

        source = descriptor([[3, 2, 3, 4], [8, 1, 0, 2]], "int16")
        mask = descriptor([True, False, True, False], "bool")
        out = descriptor([0, 0], "int8", "reversed")
        scan_out = descriptor(np.zeros((2, 4)), "int8", "f")
        indexed_out = descriptor(np.zeros((2, 2)), "int8", "reversed")
        for axis in (None, (), (0, 1), 2):
            record(name, "reduce", f"axis:{axis}", [source], axis=axis)
        record(name, "reduce", "mask", [source, mask], axis=-1, mask=True)
        record(name, "reduce", "initial_none_mask", [source, mask], axis=-1, initial=None, mask=True)
        record(name, "reduce", "cast_mask_and_initial", [source, out, mask], axis=-1, initial=2, out=True, mask=True)
        record(name, "reduce", "explicit_dtype", [source, out], axis=-1, dtype="float32", out=True)
        record(name, "accumulate", "cast_output", [source, scan_out], axis=-1, out=True)
        record(name, "reduceat", "cast_output", [source, indexed_out], axis=-1, indices=[1, 0], out=True)
        record(name, "reduceat", "out_of_bounds", [source], indices=[1, -1])
        empty = descriptor(np.empty((2, 0)), "int16")
        record(name, "reduce", "empty", [empty], axis=1)
        record(name, "reduce", "explicit_initial_empty", [empty], axis=1, initial=2)
        record(name, "accumulate", "empty", [empty], axis=1)
        record(name, "reduceat", "empty", [empty], axis=1, indices=[])
        scalar = descriptor(2, "int16")
        for method in METHODS:
            params = {"indices": [0]} if method == "reduceat" else {}
            record(name, method, "scalar", [scalar], **params)

    for name, dtype in product(ARITHMETIC, ("m8[D]", "M8[D]")):
        a = descriptor([4, 2, "NaT", 1], dtype)
        for method in METHODS:
            params = {"indices": [0, 2]} if method == "reduceat" else {}
            record(name, method, "temporal", [a], **params)

    for method in METHODS:
        params = {"indices": [0, 2]} if method == "reduceat" else {}
        record("power", method, "negative_integer_exponent", [descriptor([2, -1, 3], "int16")], **params)

    status_cases = (
        ("subtract", [np.inf, np.inf], "float32"),
        ("subtract", [np.finfo("float32").max, -np.finfo("float32").max], "float32"),
        ("true_divide", [1, 0], "float32"),
        ("true_divide", [1 + 2j, 0j], "complex64"),
        ("floor_divide", [-128, -1], "int8"),
        ("floor_divide", [1, 0], "float64"),
        ("floor_divide", [1, np.finfo("float32").max], "float32"),
        ("remainder", [1, 0], "uint64"),
        ("remainder", [1, np.finfo("float32").max], "float32"),
        ("remainder", [1, 0], "m8[D]"),
        ("fmod", [1, 0], "float32"),
        ("power", [0, -3], "float32"),
        ("power", [-1, .5], "float32"),
        ("power", [1e-30, 2], "float32"),
        ("nextafter", [0, 2], "float32"),
        ("nextafter", [0, 2], "float16"),
        ("hypot", [np.finfo("float32").max, np.finfo("float32").max], "float32"),
        ("logaddexp", [1, -2000], "float32"),
        ("logaddexp", [1, np.nan], "float64"),
        ("logaddexp2", [-np.finfo("float32").max, np.finfo("float32").max], "float32"),
        ("arctan2", [1e-38, 1e30], "float32"),
        ("arctan2", [1, np.inf], "float64"),
        ("arctan2", [-1, np.inf], "float64"),
    )
    for name, values, dtype in status_cases:
        for method in METHODS:
            params = {"indices": [0]} if method == "reduceat" else {}
            record(name, method, f"raise:{dtype}:{values}", [descriptor(values, dtype)], err="raise", **params)

    for method in METHODS:
        params = {"indices": [0]} if method == "reduceat" else {}
        ticks = np.array([np.iinfo("int64").min + 2, 3], dtype="int64").view("m8[D]")
        record("subtract", method, "temporal_overflow", [surface.operand(ticks, "c")[1]], **params)


if __name__ == "__main__":
    matrix()
    surface.write_jsonl(os.path.join(surface.CORPUS, "ufunc_ordered_folds.jsonl"), surface.CASES)
