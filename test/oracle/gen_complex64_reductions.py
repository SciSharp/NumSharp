#!/usr/bin/env python3
"""Generate the NumPy 2.5.4 complex64 reduction, scan and reduceat oracle."""

import os

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, kinds_of, operand, values, write_jsonl


UFUNCS = (np.add, np.multiply, np.maximum, np.minimum, np.fmax, np.fmin)


def check(ufunc, method, label, descriptors, **params):
    def call(ops):
        keywords = dict(params)
        indices = keywords.pop("indices", None)
        if keywords.pop("out", False):
            keywords["out"] = ops[1]
        if keywords.pop("mask", False):
            keywords["where"] = ops[-1]
        args = (ops[0], indices) if method == "reduceat" else (ops[0],)
        return getattr(ufunc, method)(*args, **keywords)

    emit("complex64", f"ufunc.{ufunc.__name__}.{method}", label,
         descriptors, params, "array", call)


def main():
    shaped = values((2, 3, 4), "complex64", seed=3, lo=-3, hi=3)
    nonfinite = np.array([3 + 2j, complex(1, np.nan), complex(np.nan, 5), -1 + 2j,
                          complex(np.nan, np.nan), complex(-0., -0.)], dtype="complex64")
    empty = operand(np.empty((2, 0), "complex64"), "c")[1]
    scalar = operand(np.complex64(1 + 3j), "c")[1]
    for ufunc in UFUNCS:
        for label, source in kinds_of(shaped, ["c", "f", "permuted", "strided_neg",
                                                     "bcast_offset", "scalar_bcast", "readonly"]):
            check(ufunc, "reduce", label, [source], axis=(0, -1), keepdims=True)
            check(ufunc, "reduce", label + ":flat", [source], axis=None)
            check(ufunc, "reduce", label + ":axis", [source], axis=1)
            check(ufunc, "accumulate", label, [source], axis=-2)
            check(ufunc, "reduceat", label, [source], axis=(1,), indices=[0, 2, 2, 1])

        for label, source in kinds_of(nonfinite, ["c", "reversed", "strided_offset"]):
            check(ufunc, "reduce", label + ":nan", [source], axis=-1)
            check(ufunc, "accumulate", label + ":nan", [source], axis=-1)
            check(ufunc, "reduceat", label + ":nan", [source], axis=-1, indices=[0, 0, 4])

        check(ufunc, "reduce", "empty", [empty], axis=-1)
        check(ufunc, "reduce", "empty:initialized", [empty], axis=-1, initial=3)
        check(ufunc, "accumulate", "empty", [empty], axis=-1)
        check(ufunc, "reduceat", "empty", [empty], axis=-1, indices=[])
        check(ufunc, "reduce", "scalar", [scalar], axis=-1)
        check(ufunc, "accumulate", "scalar", [scalar])
        check(ufunc, "reduceat", "scalar", [scalar], indices=[0])

        source = operand(shaped[0], "strided_neg")[1]
        mask = operand(np.array([True, False, True, True]), "c")[1]
        check(ufunc, "reduce", "where", [source, mask], axis=-1, initial=2, mask=True)
        check(ufunc, "reduce", "out_complex128",
              [source, operand(np.zeros(3, "complex128"), "reversed")[1]], axis=-1, out=True)
        check(ufunc, "reduce", "dtype_and_out",
              [source, operand(np.zeros(3, "complex128"), "reversed")[1]],
              axis=-1, dtype="complex64", initial=2, out=True)
        check(ufunc, "accumulate", "out_float32",
              [source, operand(np.zeros((3, 4), "float32"), "strided_neg")[1]],
              axis=-1, dtype="complex64", out=True)
        check(ufunc, "reduceat", "out_float32",
              [source, operand(np.zeros((3, 2), "float32"), "f")[1]],
              axis=-1, dtype="complex64", indices=[0, 2], out=True)

    # Distinguish single-precision pairwise summation from either double or a sequential scan.
    pattern = [1e8 + 1e8j, 1 + 1j, -1e8 - 1e8j, 1 + 1j]
    for length in (3, 4, 5, 63, 64, 65, 129):
        data = np.resize(np.array(pattern, dtype="complex64"), length)
        for label, source in kinds_of(data, ["c", "reversed", "strided_neg"]):
            check(np.add, "reduce", f"{label}:{length}:rounding", [source], axis=-1)
            check(np.add, "accumulate", f"{label}:{length}:rounding", [source], axis=-1)
            check(np.add, "reduceat", f"{label}:{length}:rounding", [source], axis=-1, indices=[0, 0])

    for func in (np.sum, np.prod, np.max, np.min, np.cumsum, np.cumprod):
        for label, source in kinds_of(shaped, ["f", "strided_neg", "c_offset", "bcast_offset"]):
            for axis in (None, -1):
                emit("complex64", func.__name__, f"{label}:{axis}", [source], {"axis": axis}, "array",
                     lambda ops: func(ops[0], axis=axis))

    write_jsonl(os.path.join(CORPUS, "complex64_reductions.jsonl"), CASES)


if __name__ == "__main__":
    main()
