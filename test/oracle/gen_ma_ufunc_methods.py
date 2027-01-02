#!/usr/bin/env python3
"""Record masked ufunc method values, raw data, masks and errors from pinned NumPy."""

import os
from itertools import product

import numpy as np

import gen_ma_surface_oracle as surface


LOGICAL = ("logical_and", "logical_or", "logical_xor")
EXTREMA = ("maximum", "minimum")
REDUCE = ("multiply",) + LOGICAL + EXTREMA
ACCUMULATE = ("add",) + LOGICAL
OUTER = ("add", "multiply") + LOGICAL + EXTREMA
DTYPES = ("bool", "int8", "uint16", "int64", "float16", "float32", "float64", "complex128")
MASKS = ("none", "false", "some", "all")


def emit(name, method, label, operands, params):
    function = getattr(getattr(np.ma, name), method)
    surface.emit("ufunc-method", f"{name}.{method}", label, operands, params, "masked",
                 lambda arrays: function(*arrays, **params), raw=True)


def reductions_and_scans():
    for name, method in [(n, "reduce") for n in REDUCE] + [(n, "accumulate") for n in ACCUMULATE]:
        for dtype in DTYPES:
            data = surface.sf.values((2, 3), dtype, seed=1)
            for label, masked in surface.mkinds(data, ["c"], MASKS):
                emit(name, method, label, [masked], {})
            if name in ("multiply", *LOGICAL) and method == "reduce":
                for label, masked in surface.mkinds(data, ["c"], ["none", "false"]):
                    requested = "float32" if name == "multiply" else "int16"
                    emit(name, method, f"{label}.dtype", [masked], {"axis": -1, "dtype": requested})
        for dtype, shape in product(("float32", "int8"), ((3, 4), (0, 2), (2, 0), (), (4,))):
            data = surface.sf.values(shape, dtype, seed=2)
            kinds = ["c", "f", "reversed", "c_offset", "bcast"] if shape == (3, 4) else ["c"]
            for label, masked in surface.mkinds(data, kinds, ["first", "all"]):
                for index, axis in enumerate((None, -1, (), (0,), (0, 1), 5)):
                    emit(name, method, f"{label}.{shape}.{index}", [masked], {"axis": axis})


def outer_products():
    for name in OUTER:
        for dtype in DTYPES + ("complex64",):
            left_dtype = "bool" if name in LOGICAL else dtype
            left = surface.sf.values((2, 3), left_dtype, seed=3)
            right = surface.sf.values((3,), dtype, seed=4)
            for label, a in surface.mkinds(left, ["c", "reversed"], ["none", "some"]):
                for other, b in surface.mkinds(right, ["c"], ["none", "all"]):
                    emit(name, "outer", f"{label}.{other}", [a, b], {})
        for ashape, bshape in (((), ()), ((), (2,)), ((2,), ()), ((2,), (3,)), ((0, 2), (2,)), ((2,), (0,))):
            for left_mask, right_mask in (("none", "none"), ("all", "none"), ("none", "all"), ("false", "some")):
                a = surface.with_mask(surface.plain(np.ones(ashape, "int16")), left_mask)
                b = surface.with_mask(surface.plain(np.ones(bshape, "int16")), right_mask)
                emit(name, "outer", f"{ashape}.{bshape}.{left_mask}.{right_mask}", [a, b], {})


if __name__ == "__main__":
    reductions_and_scans()
    outer_products()
    surface.write_jsonl(os.path.join(surface.CORPUS, "ma_ufunc_methods.jsonl"), surface.CASES)
