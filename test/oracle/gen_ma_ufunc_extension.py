#!/usr/bin/env python3
"""Record the additional masked numeric and comparison method contracts from pinned NumPy."""

import os
from itertools import product

import numpy as np

import gen_ma_surface_oracle as surface


BITWISE = ("bitwise_and", "bitwise_or", "bitwise_xor")
NUMERIC = (*BITWISE, "subtract", "hypot", "arctan2")
COMPARISON = ("equal", "not_equal", "less", "less_equal", "greater", "greater_equal")
DTYPES = ("bool", "int8", "int16", "uint16", "int64", "uint64", "float16", "float32", "float64", "complex128")
MASKS = ("none", "false", "some", "all")


def emit(name, method, label, operands, params):
    function = getattr(getattr(np.ma, name), method)
    surface.emit("ufunc-extension", f"{name}.{method}", label, operands, params, "masked",
                 lambda arrays: function(*arrays, **params), raw=True)


def reductions_and_scans():
    for name in (*NUMERIC, *COMPARISON):
        for method in ("reduce", "accumulate") if name in NUMERIC else ("accumulate",):
            for dtype in DTYPES:
                data = surface.sf.values((2, 3), dtype, seed=0)
                for label, operand in surface.mkinds(data, ["c", "f", "reversed"], MASKS):
                    emit(name, method, label, [operand], {})
                if method == "reduce":
                    for label, operand in surface.mkinds(data, ["c"], ["none", "false"]):
                        emit(name, method, f"{label}.dtype", [operand], {"axis": -1, "dtype": "float32"})
            # Bool gets through the comparison scan's uniform loop; signed ints are rejected there.
            for dtype, shape in product(("bool", "int16"), ((3, 4), (0, 2), (2, 0), (), (4,))):
                data = surface.sf.values(shape, dtype, seed=1)
                layouts = ["c", "strided_neg", "bcast_offset"] if shape == (3, 4) else ["c"]
                for label, operand in surface.mkinds(data, layouts, ["first", "all"]):
                    for axis in (None, -1, (), (0,), (0, 1), 5):
                        emit(name, method, f"{label}.{shape}.{axis}", [operand], {"axis": axis})


def outer_products():
    for name in (*NUMERIC, *COMPARISON):
        for dtype in DTYPES:
            left = surface.sf.values((2, 3), dtype, seed=2)
            right = surface.sf.values((2, 3), dtype, seed=3)
            for label, a in surface.mkinds(left, ["c", "reversed"], ["none", "false", "some"]):
                for rhs, b in surface.mkinds(right, ["f"], ["none", "all"]):
                    emit(name, "outer", f"{label}.{rhs}", [a, b], {})
        for left_shape, right_shape in (((), ()), ((), (2,)), ((2,), ()), ((2,), (3,)), ((0, 2), (2,)), ((2,), (0,))):
            for dtype in ("bool", "int16"):
                for left_mask, right_mask in (("none", "none"), ("all", "none"), ("none", "all"), ("false", "some")):
                    a = surface.with_mask(surface.plain(np.ones(left_shape, dtype)), left_mask)
                    b = surface.with_mask(surface.plain(np.ones(right_shape, dtype)), right_mask)
                    emit(name, "outer", f"{dtype}.{left_shape}.{right_shape}.{left_mask}.{right_mask}", [a, b], {})


if __name__ == "__main__":
    reductions_and_scans()
    outer_products()
    surface.write_jsonl(os.path.join(surface.CORPUS, "ma_ufunc_extension.jsonl"), surface.CASES)
