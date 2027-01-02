#!/usr/bin/env python3
"""Generate the ordered binary ufunc.at contracts with pinned NumPy."""

import os

import numpy as np

from gen_surface_oracle import ALL13, CASES, CORPUS, emit, kinds_of, operand, write_jsonl


OPERATORS = (
    np.floor_divide, np.power, np.float_power, np.fmod, np.equal, np.not_equal, np.less, np.less_equal, np.greater,
    np.greater_equal, np.left_shift, np.right_shift, np.gcd, np.lcm, np.hypot, np.arctan2, np.logaddexp, np.logaddexp2,
    np.nextafter, np.copysign, np.heaviside,
)
COMPARISONS = (np.equal, np.not_equal, np.less, np.less_equal, np.greater, np.greater_equal)


def describe(a):
    return operand(a, "c")[1]


def update(ufunc, label, target, indices, value, *, overlap=False, raise_errors=False):
    params = {"indices": indices}
    if overlap:
        params["overlap"] = True
    if raise_errors:
        params["raise"] = True

    def run(operands):
        selection = tuple(slice(None) if item == ":" else item for item in indices["tuple"]) if isinstance(indices, dict) else indices
        with np.errstate(all="raise" if raise_errors else "ignore"):
            ufunc.at(operands[0], selection, operands[0] if overlap else operands[1])
        return operands[0]

    emit("binary_at", f"ufunc.{ufunc.__name__}.at", label, [target] if overlap else [target, value], params, "array", run)


def generate():
    for ufunc in OPERATORS:
        for dtype in (*ALL13, "complex64"):
            data = np.array([2, 3, 4, 1], dtype=dtype)
            rhs = describe(np.array([2, 3, 2], dtype=dtype))
            for layout, target in kinds_of(data, ["c", "strided_neg", "c_offset"]):
                update(ufunc, f"{dtype}:{layout}:repeat", target, [0, 0, -1], rhs)
            update(ufunc, f"{dtype}:empty", describe(data), [], describe(np.asarray(2, dtype=dtype)))

        data = np.arange(1, 13, dtype="int16").reshape(3, 4)
        rhs = describe(np.array([2, 3, 2], dtype="int32"))
        for layout, target in kinds_of(data, ["c", "f", "permuted", "strided_neg"]):
            update(ufunc, f"{layout}:broadcast", target, {"tuple": [":", [0, 0, -1]]}, rhs)

        vec = describe(np.array([2, 3, 4, 1], dtype="int64"))
        update(ufunc, "overlap", vec, [1, 0, 0, -1], None, overlap=True)
        for indices in ([0, 0, -1], [0, 5], True, False):
            update(ufunc, f"cast:{indices}", vec, indices, describe(np.array(2.5, dtype="float32")))
        update(ufunc, "mixed-sign", describe(np.array([2, -3, 4, 1], dtype="int64")), [0, 0, 1],
               describe(np.array([3, 2, 3], dtype="uint64")))
        update(ufunc, "scalar-negative", vec, [0, 1], describe(np.array(-2, dtype="int64")))

    for ufunc in COMPARISONS:
        update(ufunc, "mixed-wide", describe(np.array([2**63 - 1, -1], dtype="int64")), [0, 1],
               describe(np.array([2**63, 2**64 - 1], dtype="uint64")))
        update(ufunc, "reverse-mixed-wide", describe(np.array([2**63, 2**64 - 1], dtype="uint64")), [0, 1],
               describe(np.array([2**63 - 1, -1], dtype="int64")))

    for ufunc in (np.power, np.float_power):
        for dtype in ("complex64", "complex128"):
            target = describe(np.array([2 + 3j, -4 + 0j, -4 - 0j, 1.5 + 2j], dtype=dtype))
            for rhs in ([0, 1, 2, 3], [-1, -2, -3, -4]):
                update(ufunc, f"{dtype}:complex-power:{rhs}", target, [0, 1, 2, 3], describe(np.array(rhs, dtype=dtype)))
    update(np.power, "uint64:negative-exponent", describe(np.array([13], dtype="uint64")), [0, 0],
           describe(np.array(-2, dtype="int64")))

    for ufunc in (np.floor_divide, np.fmod, np.left_shift, np.right_shift, np.gcd, np.lcm):
        for dtype in ("int8", "int16", "int32", "int64"):
            bounds = np.iinfo(dtype)
            target = np.array([bounds.min, bounds.max, -1, 0], dtype=dtype)
            rhs = np.array([-1, 2, bounds.bits, -2], dtype=dtype)
            update(ufunc, f"{dtype}:integer-bounds", describe(target), [0, 0, 1, 2], describe(rhs))

    for ufunc in (*COMPARISONS, np.floor_divide):
        for lhs, rhs in (("m8[D]", "m8[h]"), ("m8[D]", "i4"), ("m8[D]", "f4"), ("M8[D]", "M8[h]"), ("M8[D]", "m8[h]")):
            source = np.array([-2, 3, -(1 << 63)], dtype="int64").view(lhs)
            update(ufunc, f"{lhs}:{rhs}:mixed-units", describe(source), [0, 0, 2],
                   describe(np.array([2, 12, -1], dtype=rhs)))

    effects = (
        (np.floor_divide, "int64", [2, -(1 << 63)], [0, -1]),
        (np.floor_divide, "float64", [2., 0.], [0., 0.]),
        (np.floor_divide, "m8[D]", [-3, 2], [2, 0]),
        (np.fmod, "int64", [2, -3], [0, 0]),
        (np.fmod, "float32", [2., -3.], [0., 0.]),
        (np.power, "float64", [0., -2.], [-2., .5]),
        (np.float_power, "float64", [1e30, -2.], [40., .5]),
        (np.hypot, "float64", [1.7e308, 3.], [1.7e308, 4.]),
        (np.logaddexp, "float64", [1000., 3.], [-1000., 4.]),
        (np.logaddexp2, "float64", [1.7e308, 3.], [-1.7e308, 4.]),
        (np.nextafter, "float64", [0., np.finfo("float64").max], [1., np.inf]),
    )
    for ufunc, dtype, lhs, rhs in effects:
        for raise_errors in (False, True):
            update(ufunc, f"{dtype}:status:{raise_errors}", describe(np.array(lhs, dtype=dtype)), [0, 1],
                   describe(np.array(rhs, dtype=dtype)), raise_errors=raise_errors)


if __name__ == "__main__":
    generate()
    write_jsonl(os.path.join(CORPUS, "ufunc_binary_at.jsonl"), CASES)
