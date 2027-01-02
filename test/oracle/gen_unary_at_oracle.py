#!/usr/bin/env python3
"""Regenerate NumPy 2.5.4's indexed unary ufunc cases."""

import os

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, kinds_of, operand, write_jsonl


OPS = """
positive sign reciprocal invert logical_not sqrt cbrt exp exp2 expm1 log log2 log10 log1p
sin cos tan arcsin arccos arctan isfinite isinf isnan signbit floor ceil trunc rint
arccosh arcsinh arctanh bitwise_count conjugate cosh deg2rad degrees fabs isnat rad2deg radians sinh spacing tanh
""".split()
DTYPES = ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "F", "D"]


def run(operation, source, label, spec, selection, index_operands=(), errstate="ignore"):
    params = {"indices": spec}
    if errstate != "ignore":
        params["errstate"] = errstate

    def update(rebuilt):
        with np.errstate(all=errstate):
            operation.at(rebuilt[0], selection(rebuilt))
        return rebuilt[0]

    emit("unary_at", f"ufunc.{operation.__name__}.at", label, [source, *index_operands], params, "array", update)


def samples(dtype):
    kind = np.dtype(dtype).kind
    if kind == "b":
        return np.array([True, False, True, False, False, True], dtype)
    if kind == "u":
        return np.array([1, 0, 2, 11, 9, 7], dtype)
    if kind == "i":
        return np.array([1, 0, -1, 11, -9, 2], dtype)
    if kind == "f":
        return np.array([1, -0.0, -0.5, 0.75, -1.5, 2.5], dtype)
    return np.array([0, 1j, 1, -1 + 1j, 0.5 - 0.75j, 3 + 4j], dtype)


def generate():
    repeated = [0, 3, 3, -1]
    for name in OPS:
        operation = getattr(np, name)
        for dtype in DTYPES:
            column = samples(dtype)
            run(operation, operand(column, "c")[1], f"{dtype}:repeat", repeated, lambda _: repeated)
            for layout, view in kinds_of(column.reshape(2, 3), ["f", "reversed", "strided_neg"]):
                run(operation, view, f"{dtype}:{layout}", {"tuple": [[1, 1, 0], "::-1"]},
                    lambda _: ([1, 1, 0], slice(None, None, -1)))

        column = samples("f8")
        # NumPy 2.5.4's fast iterators bypass the writeable flag on some .at calls.
        # The port's refusal (including for mapped read-only storage) is tested in UnaryAtTests.
        for layout, view in kinds_of(column, ["strided_offset", "bcast"]):
            run(operation, view, f"f8:{layout}", [3, 0], lambda _: [3, 0])
        line = operand(column, "c")[1]
        for label, key in [("empty", []), ("bounds", [0, 10]), ("negative-bounds", [-7]), ("scalar-index", 1)]:
            run(operation, line, label, key, lambda _, key=key: key)
        mask = operand(np.array([False, True, False, True, True, False]), "c")[1]
        run(operation, line, "mask", {"op": 1}, lambda ops: ops[1], [mask])
        run(operation, operand(np.array(0.5), "c")[1], "zero-dimensional", "...", lambda _: Ellipsis)

    probes = [
        ("sqrt", "f8", [-1.0, 4.0]), ("log", "i1", [0, -1]), ("log", "f8", [0, -1]),
        ("log2", "f8", [0, -1]), ("log10", "f8", [0, -1]), ("log1p", "f8", [-1, -2]),
        ("reciprocal", "i4", [0, 3]), ("reciprocal", "f4", [0, 3]),
        ("reciprocal", "F", [0, 0.5j]), ("arcsin", "f8", [2, 0.5]), ("arccos", "f8", [2, 0.5]),
        ("sin", "f8", [np.inf, 0]), ("cos", "f8", [np.inf, 0]), ("tan", "f8", [np.inf, 0]),
        ("exp", "f8", [1000, 1]), ("exp2", "f2", [-23.5, 1]), ("expm1", "f8", [1000, 1]),
    ]
    for name, dtype, values in probes:
        run(getattr(np, name), operand(np.array(values, dtype), "c")[1],
            f"{dtype}:status", [0, 1], lambda _: [0, 1], errstate="raise")

    complex_status = [
        ("arctan", 1j), ("sin", complex(np.inf, 1)), ("cos", complex(np.inf, 0)),
        ("reciprocal", complex(np.inf, np.nan)), ("sign", complex(np.nan, np.inf)),
        ("sqrt", complex(np.inf, np.nan)), ("log2", complex(np.nan, np.inf)),
        ("exp", complex(-1, np.inf)), ("expm1", complex(np.inf, 0)),
        ("cosh", complex(0, np.inf)), ("sinh", complex(0, np.inf)), ("arctanh", complex(1, 0)),
    ]
    for dtype in ("F", "D"):
        for name, value in complex_status:
            run(getattr(np, name), operand(np.array([value], dtype), "c")[1],
                f"{dtype}:complex-status", [0], lambda _: [0], errstate="raise")

    run(np.cos, operand(np.array([3 + 4j], "F"), "c")[1], "F:cosine-single-visit", [0], lambda _: [0])
    for dtype in ("M8[ms]", "m8[2D]"):
        temporal = np.array([np.iinfo(np.int64).min, -2, 0, 1], dtype="i8").view(dtype)
        for layout, view in kinds_of(temporal, ["c", "reversed", "strided_offset"]):
            run(np.isnat, view, f"{dtype}:{layout}", [0, 0, -1], lambda _: [0, 0, -1])

    exceptional = [
        ("sinh", "f8", [1000, 1], "overflow"), ("cosh", "f4", [100, 0], "overflow"),
        ("arcsinh", "f8", [1e-310, 1], "underflow"), ("arccosh", "f8", [0, 1], "invalid"),
        ("arctanh", "f8", [1, 0.5], "divide"), ("arctanh", "f8", [-2, 0.5], "invalid"),
        ("degrees", "f8", [np.finfo(np.float64).max, 0], "overflow"),
        ("radians", "f2", [np.finfo(np.float16).tiny, 1], "underflow"),
        ("spacing", "f8", [-0.0, 1], "underflow"), ("spacing", "f4", [np.finfo(np.float32).max, 1], "overflow"),
        ("spacing", "f2", [np.inf, 1], "invalid"),
    ]
    for name, dtype, values, status in exceptional:
        run(getattr(np, name), operand(np.array(values, dtype), "c")[1],
            f"{dtype}:{status}", [0, 1], lambda _: [0, 1], errstate="raise")


if __name__ == "__main__":
    generate()
    write_jsonl(os.path.join(CORPUS, "unary_at.jsonl"), CASES)
