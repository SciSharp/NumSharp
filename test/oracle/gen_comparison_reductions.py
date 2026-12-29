#!/usr/bin/env python3
"""Generate the pinned NumPy comparison reduce, accumulate, and reduceat matrix."""

from pathlib import Path

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, kinds_of, operand, write_jsonl


COMPARISONS = (np.equal, np.not_equal, np.less, np.less_equal, np.greater, np.greater_equal)
METHODS = ("reduce", "accumulate", "reduceat")
LAYOUTS = ("c", "f", "permuted", "c_offset", "strided_neg", "bcast_offset", "scalar_bcast", "readonly")


def array(value, kind="c"):
    return operand(value, kind)[1]


def check(ufunc, method, label, descriptors, **params):
    def run(arrays):
        kwargs = dict(params)
        indices = kwargs.pop("indices", None)
        in_descr = kwargs.pop("in_descr", None)
        out_descr = kwargs.pop("out_descr", None)
        source = arrays[0].view(in_descr) if in_descr else arrays[0]
        if kwargs.pop("out", False):
            kwargs["out"] = arrays[1].view(out_descr) if out_descr else arrays[1]
        if kwargs.pop("mask", False):
            kwargs["where"] = arrays[-1]
        args = (source, indices) if method == "reduceat" else (source,)
        result = getattr(ufunc, method)(*args, **kwargs)
        return result.view(arrays[1].dtype) if out_descr else result

    emit("comparison_reductions", f"ufunc.{ufunc.__name__}.{method}", label, descriptors, params, "array", run)


def main():
    matrix = np.array([[[0, 1, 1, 0], [1, 1, 0, 1], [0, 0, 1, 1]],
                       [[1, 1, 0, 1], [0, 1, 0, 0], [1, 0, 1, 0]]], dtype="bool")
    empty = array(np.empty((2, 0), dtype="bool"))
    scalar = array(np.array(True))
    plain = array(matrix[0])
    mask = array(np.array([True, False, True, True]))
    scalar_mask = array(np.array(True))
    zero = array(np.empty((0, 4), dtype="bool"))
    numeric = array(np.array([[0, -2, 6, 2], [1, 0, -5, 0]], dtype="i2"))
    for ufunc in COMPARISONS:
        # Resolve bare dtypes before exercising explicit output dtypes. NumPy caches
        # legacy promotions when checking whether a selected loop can be reduced.
        for method in METHODS:
            extra = {"indices": [0, 2]} if method == "reduceat" else {}
            check(ufunc, method, "numeric:no_loop", [numeric], axis=-1, **extra)
        for label, source in kinds_of(matrix, LAYOUTS):
            check(ufunc, "reduce", label, [source], axis=-1, keepdims=True)
            check(ufunc, "reduce", label + ":axis", [source], axis=(0,))
            check(ufunc, "accumulate", label, [source], axis=(-2,))
            check(ufunc, "accumulate", label + ":axis", [source], axis=0)
            check(ufunc, "reduceat", label, [source], axis=-1, indices=[0, 2, 2, 1])
            check(ufunc, "reduceat", label + ":axis", [source], axis=(0,), indices=[1, 0])
        check(ufunc, "reduce", "scalar", [scalar], axis=-1)
        check(ufunc, "reduce", "scalar:none", [scalar], axis=None, initial=1)
        check(ufunc, "reduce", "axis:none", [plain], axis=None)
        check(ufunc, "reduce", "axis:multiple", [plain], axis=(0, 1))
        check(ufunc, "reduce", "axis:empty", [plain], axis=())
        check(ufunc, "reduce", "axis:invalid", [plain], axis=-3)
        check(ufunc, "reduce", "empty:no_identity", [empty], axis=-1)
        check(ufunc, "reduce", "empty:seed", [empty], axis=-1, initial=1)
        check(ufunc, "reduce", "empty:results", [zero], axis=-1)
        check(ufunc, "reduce", "broadcast_mask", [plain, mask], axis=-1, initial=1, mask=True)
        check(ufunc, "reduce", "mask_without_initial", [plain, mask], axis=-1, mask=True)
        check(ufunc, "reduce", "mask_explicit_none", [plain, mask], axis=-1, initial=None, mask=True)
        check(ufunc, "reduce", "mask_scalar_array", [plain, scalar_mask], axis=-1, mask=True)
        check(ufunc, "accumulate", "axis:none", [plain], axis=None)
        check(ufunc, "accumulate", "axis:empty", [plain], axis=())
        check(ufunc, "accumulate", "scalar", [scalar], axis=0)
        check(ufunc, "accumulate", "empty", [empty], axis=-1)
        check(ufunc, "reduceat", "scalar", [scalar], indices=[0])
        check(ufunc, "reduceat", "empty", [empty], axis=-1, indices=[])
        check(ufunc, "reduceat", "invalid_start", [plain], axis=-1, indices=[-1])
        check(ufunc, "reduceat", "invalid_axis_tuple", [plain], axis=(0, 1), indices=[0])

        out16 = array(np.zeros(3, "i2"), "reversed")
        out32 = array(np.zeros((3, 4), "f4"), "f")
        out64 = array(np.zeros((3, 2), "i8"), "strided_neg")
        check(ufunc, "reduce", "out:i16", [plain, out16], axis=-1, out=True)
        check(ufunc, "accumulate", "out:f32", [plain, out32], axis=-1, out=True)
        check(ufunc, "reduceat", "out:i64", [plain, out64], axis=-1, indices=[1, 3], out=True)
        wrong = array(np.zeros(2, "i2"))
        check(ufunc, "reduce", "out:shape", [plain, wrong], axis=-1, out=True)
        check(ufunc, "accumulate", "out:shape", [plain, wrong], axis=-1, out=True)

        for label, value in (
                ("scalar_truth", np.array([0., -0., -1e-300, np.nan, -np.inf, 3.], dtype="f8")),
                ("complex_truth", np.array([0j, 2j, -1+0j, complex(0., np.nan)], dtype="c8")),
                ("dates_truth", np.array(["NaT", "1970-01-01", "1970-01-03", "1970-01-02"], dtype="M8[D]")),
                ("timedelta_truth", np.array(["NaT", 0, 1, -1], dtype="m8[ms]"))):
            source = array(value, "reversed")
            check(ufunc, "reduce", label, [source], dtype="bool")
            check(ufunc, "accumulate", label, [source], dtype="bool")
            check(ufunc, "reduceat", label, [source], dtype="bool", indices=[0, 2, 2])

        # Preserve descriptor bytes through the oracle's one-lane operand format.
        for label, value, layout in (
                ("fixed_bytes", np.array([b"", b" ", b"\0x", b"0", b"Tr"], dtype="S4"), "reversed"),
                ("fixed_unicode", np.array(["", " ", "\0x", "0", "Tr"], dtype="U2"), "strided"),
                ("opaque", np.array([b"\0\1", b"", b"x\0", b"z!"], dtype="V2"), "c")):
            source = array(value.view("u" + str(value.itemsize)), layout)
            for method in METHODS:
                extra = {"indices": [0, 2, 2]} if method == "reduceat" else {}
                check(ufunc, method, label, [source], dtype="bool", in_descr=value.dtype.str, **extra)

        vector = array(np.array([True, False, True]))
        for spec, size in (("S4", 4), ("U2", 8), ("V2", 2)):
            for method, count in (("reduce", None), ("accumulate", 3), ("reduceat", 2)):
                extra = {"indices": [0, 2]} if method == "reduceat" else {}
                output = array(np.zeros(() if count is None else (count,), "u" + str(size)))
                check(ufunc, method, spec + ":out", [vector, output], dtype="bool", out=True, out_descr=spec, **extra)

        for method in METHODS:
            extra = {"indices": [0, 2]} if method == "reduceat" else {}
            check(ufunc, method, "invalid_loop", [plain], dtype="int16", **extra)
            check(ufunc, method, "numeric:forced_bool", [numeric], axis=-1, dtype="bool", **extra)
    write_jsonl(str(Path(CORPUS) / "comparison_reductions.jsonl"), CASES)


if __name__ == "__main__":
    main()
