"""Record direct array operator slots, including output identity and writes to the input."""

import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface


IN_PLACE = ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow",
            "and", "or", "xor", "lshift", "rshift")
PRODUCTS = ("__matmul__", "__rmatmul__", "__imatmul__")
MASKED_ORDINARY = ("__abs__", "__pos__", "__floordiv__", "__rfloordiv__", "__divmod__", "__rdivmod__",
                   "__eq__", "__ne__", "__pow__", "__rpow__", "__lshift__", "__rlshift__", "__rshift__", "__rrshift__")
MASKED_EXISTING = tuple(f"__{name}__" for name in (
    "add and ge gt invert le lt mod mul neg or radd rand rmod rmul ror rsub rtruediv rxor sub truediv xor".split()
))


def encode(value, *, ignore_nan_sign=False):
    array = np.asarray(value)
    shape = ",".join(map(str, array.shape))
    if ignore_nan_sign:
        array = np.copysign(array, np.where(np.isnan(array), 1.0, array))
    return f"{type(value).__name__}:{array.dtype.name}:{shape}:{array.tobytes().hex()}"


def record(owner, method, label, first, other=None, *, literal=None, layout="c",
           readonly=False, overlap=False, modulo=None, errors="ignore", observe_failure=False, dtype=None):
    params = {"member": f"{owner}.{method}", "owner": owner, "slot": method}
    if other is None:
        if isinstance(literal, complex):
            params["literal"] = [literal.real, literal.imag]
        else:
            params["literal"] = str(literal) if isinstance(literal, int) and abs(literal) >= 2**53 else literal
    if readonly:
        params["readonly"] = True
    if overlap:
        params["overlap"] = True
    if modulo is not None:
        params["modulo"] = modulo
    if errors != "ignore":
        params["err"] = errors
    if observe_failure:
        params["observe_failure"] = True
    if dtype is not None:
        params["dtype"] = dtype

    def run(arrays):
        source = arrays[0]
        a = np.asmatrix(source) if owner == "matrix" else source
        if dtype is not None:
            a = a.astype(dtype)
        b = arrays[1] if other is not None else literal
        if overlap:
            a, b = a[1:], a[:-1]
        if readonly:
            a.setflags(write=False)
        try:
            with np.errstate(all=errors):
                result = getattr(a, method)(b) if modulo is None else getattr(a, method)(b, modulo)
        except (ValueError, FloatingPointError) as error:
            if not observe_failure:
                raise
            return f"{type(error).__name__}:{error}\n{encode(a)}\n{encode(source)}"
        relation = "self" if a is result else "view" if np.shares_memory(a, result) else "new"
        return f"{relation}\n{encode(result)}\n{encode(a)}\n{encode(source)}"

    descs = [surface.operand(first, layout)[1]]
    if other is not None:
        descs.append(surface.operand(other, "c")[1])
    surface.emit("array_operators", "array_operator", label, descs, params, "text", run)


def masked_result(value, *, ignore_nan_sign=False):
    if isinstance(value, tuple):
        return "\n".join(masked_result(item, ignore_nan_sign=ignore_nan_sign) for item in value)
    if value is NotImplemented:
        return "NotImplemented"
    if not isinstance(value, np.ma.MaskedArray):
        return encode(value, ignore_nan_sign=ignore_nan_sign)
    mask = value._mask
    encoded_mask = "nomask" if mask is np.ma.nomask else encode(mask)
    data = encode(value._data, ignore_nan_sign=ignore_nan_sign)
    return f"{type(value).__name__}:{int(value._sharedmask)}:{int(value.hardmask)}:{data}:{encoded_mask}"


def record_masked(method, label, first, second=None, *, left_mask=None, right_mask=None,
                  literal=None, hard=False, readonly=False, observe_failure=False, dtype=None, same=False,
                  ignore_nan_sign=False):
    params = {"member": f"ma.MaskedArray.{method}", "owner": "ma.MaskedArray", "slot": method}
    if left_mask is not None:
        params["left_mask"] = left_mask
    if right_mask is not None:
        params["right_mask"] = right_mask
    if second is None:
        params["literal"] = literal
    if hard:
        params["hard"] = True
    if readonly:
        params["readonly"] = True
    if observe_failure:
        params["observe_failure"] = True
    if dtype is not None:
        params["masked_dtype"] = dtype
    if same:
        params["same"] = True
    if ignore_nan_sign:
        params["ignore_nan_sign"] = True

    def run(arrays):
        def mask(values, arr):
            return np.ma.nomask if values is None else np.array(values, dtype=bool).reshape(arr.shape)
        if dtype == "strict:T":
            dtype_arg = np.dtypes.StringDType(coerce=False)
            data = arrays[0].astype("U").astype(dtype_arg)
        else:
            dtype_arg = dtype
            data = arrays[0] if dtype is None else arrays[0].astype(dtype_arg)
        left = np.ma.array(data, mask=mask(left_mask, data), hard_mask=hard, copy=False)
        right = arrays[1] if second is not None else literal
        if dtype is not None and second is not None:
            right = right.astype("U").astype(dtype_arg) if dtype == "strict:T" else right.astype(dtype_arg)
        if right_mask is not None:
            right = np.ma.array(right, mask=mask(right_mask, right), copy=False)
        if same:
            right = left
        if readonly:
            left.setflags(write=False)
        try:
            args = () if method in ("__abs__", "__pos__", "__invert__", "__neg__") else (right,)
            result = getattr(left, method)(*args)
        except (ValueError, TypeError) as error:
            if not observe_failure:
                raise
            return f"{type(error).__name__}:{error}\n{masked_result(left, ignore_nan_sign=ignore_nan_sign)}"
        output = masked_result(result, ignore_nan_sign=ignore_nan_sign)
        receiver = masked_result(left, ignore_nan_sign=ignore_nan_sign)
        value = f"{'self' if result is left else 'new'}\n{output}\n{receiver}"
        if same:
            outputs = result if isinstance(result, tuple) else (result,)
            sharing = [str(int(np.shares_memory(output._mask, left._mask))) for output in outputs]
            value += "\n" + ",".join(sharing)
        return value

    descs = [surface.operand(arr, "c")[1] for arr in (first, second) if arr is not None]
    surface.emit("array_operators", "array_operator", label, descs, params, "text", run)


def generate():
    for owner in ("ndarray", "matrix"):
        for slot in IN_PLACE:
            method = f"__i{slot}__"
            for dtype in ("i1", "u2", "i4", "u8", "f4", "f8", "?"):
                data = np.array([[1, 3], [4, 2]], dtype=dtype)
                other = np.array([[2, 1], [1, 3]], dtype=dtype)
                record(owner, method, f"{dtype}:arrays", data, other)
                if slot != "pow" or owner != "matrix":
                    record(owner, method, f"{dtype}:weak", data, literal=2)
            for layout in ("f", "strided_neg", "c_offset"):
                data = np.array([[1, 3], [4, 2]], dtype="i4")
                record(owner, method, layout, data, literal=2, layout=layout)

        lhs = np.array([[1, 2], [3, 4]], dtype="i4")
        rhs = np.array([[2, 1], [4, 3]], dtype="i4")
        for method in PRODUCTS:
            record(owner, method, "matrix", lhs, rhs)
            record(owner, method, "transposed", lhs, rhs, layout="f")
            record(owner, method, "vector", lhs, rhs[0])
            record(owner, method, "shape-change", lhs, np.ones((2, 3), dtype="i4"))
            record(owner, method, "output-cast", lhs, rhs.astype("f8"))
        record(owner, "__imatmul__", "readonly", lhs, rhs, readonly=True)

    for method in ("__iadd__", "__isub__", "__imul__", "__ifloordiv__", "__imod__", "__ipow__", "__ixor__"):
        record("ndarray", method, "overlap", np.array([1, 2, 3, 2, 1], dtype="i4"), overlap=True)
    for method in ("__iadd__", "__iand__", "__ilshift__", "__itruediv__", "__ipow__"):
        record("ndarray", method, "uint64-literal", np.array([1], dtype="u8"), literal=2**64 - 1)
        record("ndarray", method, "int8-overflow", np.array([1], dtype="i1"), literal=256)
    record("ndarray", "__ipow__", "modulo-ignored", np.array([2, 3], dtype="i4"), literal=2, modulo=7)
    record("ndarray", "__ipow__", "reciprocal", np.array([2., 4.], dtype="f4"), literal=-1)
    record("ndarray", "__ipow__", "sqrt", np.array([4., 16.], dtype="f4"), literal=0.5)
    record("ndarray", "__ipow__", "divide-by-zero", np.array([0.], dtype="f4"), literal=-1, errors="raise")
    record("ndarray", "__itruediv__", "divide-by-zero", np.array([1.], dtype="f4"), literal=0, errors="raise")
    record("ndarray", "__iadd__", "explicit-0d", np.array(1, dtype="i4"), literal=2)
    record("ndarray", "__iadd__", "output-broadcast", np.array([1], dtype="i4"), np.ones(3, dtype="i4"))
    record("ndarray", "__iadd__", "readonly-before-overflow", np.array([1], dtype="i1"), literal=256, readonly=True)
    record("ndarray", "__iadd__", "object-dtype-cast", np.array([1], dtype="i1"), literal=None)
    record("ndarray", "__imatmul__", "vector-rank", np.arange(3, dtype="i4"), np.arange(3, dtype="i4"))
    record("ndarray", "__imatmul__", "vector-left", np.arange(3, dtype="i4"), np.eye(3, dtype="i4"))
    record("ndarray", "__imatmul__", "scalar-right", np.arange(3, dtype="i4"), literal=2)
    record("ndarray", "__imatmul__", "expanding-batch", np.ones((1, 2, 2), dtype="i4"), np.ones((2, 2, 2), dtype="i4"))
    record("ndarray", "__matmul__", "dot", np.arange(3, dtype="i4"), np.arange(3, dtype="i4"))
    for method in PRODUCTS:
        record("ndarray", method, "none", np.array([[1]], dtype="i4"), literal=None)
        record("ndarray", method, "rank-after-scalar-packing", np.array([1], dtype="i1"), literal=256)
        record("ndarray", method, "too-wide-integer", np.array([1], dtype="i1"), literal=2**2000)
        record("ndarray", method, "too-wide-for-float", np.array([1], dtype="f4"), literal=2**2000)
        for dtype in ("m8[D]", "M8[D]", "V4", "U3", "T"):
            left = np.zeros((2, 2), dtype="i4")
            record("ndarray", method, f"{dtype}:unsupported-array", left, left.astype("i2"), dtype=dtype)
            record("ndarray", method, f"{dtype}:unsupported-scalar", left, literal=3, dtype=dtype)
            record("ndarray", method, f"{dtype}:unsupported-huge", left, literal=2**2000, dtype=dtype)
    for dtype in ("m8[D]", "M8[D]", "V4", "U3", "T"):
        record("ndarray", "__iadd__", f"{dtype}:object-dtype", np.array([1], dtype="i4"), literal=None, dtype=dtype)
    for dtype in ("f2", "f4", "c8"):
        for method in ("__iadd__", "__imul__", "__ipow__"):
            record("ndarray", method, f"{dtype}:complex-cast", np.array([2], dtype=dtype),
                   literal=complex(1e300, 0), errors="raise", observe_failure=True)
    record("ndarray", "__iand__", "loop-before-cast", np.array([1], dtype="f4"), literal=1e300, errors="raise")
    record("ndarray", "__ipow__", "complex-to-half-output", np.array([1], dtype="f2"), literal=complex(1e5, 0))
    record("ndarray", "__ipow__", "write-before-negative", np.array([2, 3, 4, 5], dtype="i4"),
           np.array([3, -1, 2, -2], dtype="i4"), observe_failure=True)
    record("ndarray", "__ipow__", "strided-write-before-negative", np.array([2, 3, 4, 5], dtype="i4"),
           np.array([3, -1, 2, -2], dtype="i4"), layout="strided_neg", observe_failure=True)
    record("ndarray", "__ipow__", "discard-overlap-on-negative", np.array([3, -1, 2, 3, 4], dtype="i4"),
           overlap=True, observe_failure=True)
    record("ndarray", "__itruediv__", "discard-overlap-on-divide", np.array([0, 1, 2, 3, 4, 1], dtype="f4"),
           overlap=True, errors="raise", observe_failure=True)
    record("ndarray", "__itruediv__", "keep-direct-writes-on-divide", np.array([1, 2, 3, 4, 1], dtype="f4"),
           np.array([0, 1, 2, 3, 4], dtype="f4"), errors="raise", observe_failure=True)
    record("ndarray", "__ipow__", "later-runs-still-write", np.array([[2, 3], [4, 5]], dtype="i4"),
           np.array([[3, -1], [2, 3]], dtype="i4"), layout="f", observe_failure=True)
    record("ndarray", "__ipow__", "strong-zero-exponent-stride-reciprocal", np.array([0, 2], dtype="f4"),
           np.array(-1, dtype="f4"), errors="raise", observe_failure=True)
    record("ndarray", "__ipow__", "strong-zero-exponent-stride-sqrt", np.array([-1, 2], dtype="f4"),
           np.array(0.5, dtype="f4"), errors="raise", observe_failure=True)
    for dtype in ("i4", "f4"):
        record("ndarray", "__imod__", f"{dtype}:discard-overlap", np.array([0, 2, 3, 4], dtype=dtype),
               overlap=True, errors="raise", observe_failure=True)
        record("ndarray", "__imod__", f"{dtype}:keep-direct-writes", np.array([2, 3, 4], dtype=dtype),
               np.array([0, 2, 3], dtype=dtype), errors="raise", observe_failure=True)
    record("matrix", "__ipow__", "identity-readonly", np.array([[2]], dtype="i4"), literal=1, readonly=True)
    record("matrix", "__ipow__", "reject-modulus", np.array([[2]], dtype="i4"), literal=2, modulo=7)
    generate_masked()


def generate_masked():
    lm, rm = [True, False, False, False], [False, True, False, False]
    for method in (*[f"__i{slot}__" for slot in IN_PLACE], *PRODUCTS, *MASKED_ORDINARY):
        integral = np.array([[2, 3], [4, 6]], dtype="i4")
        other = np.array([[1, 2], [3, 1]], dtype="i4")
        for dtype in ("i4", "f8"):
            a, b = integral.astype(dtype), other.astype(dtype)
            record_masked(method, f"masked:{dtype}:nomask", a, b)
            record_masked(method, f"masked:{dtype}:two-masks", a, b, left_mask=lm, right_mask=rm)
            record_masked(method, f"masked:{dtype}:hard", a, b, left_mask=lm, right_mask=rm, hard=True)
            record_masked(method, f"masked:{dtype}:weak", a, literal=1, left_mask=lm)
    a = np.array([5, 4, 3, 2], dtype="f8")
    b = np.array([2, 0, 0, 2], dtype="f8")
    for method in ("__ifloordiv__", "__itruediv__", "__imod__"):
        # NumPy's platform fmod generates opposite quiet-NaN signs on Windows and Linux.
        record_masked(method, "masked:zero-domain", a, b, left_mask=lm, right_mask=rm,
                      ignore_nan_sign=method == "__imod__")
    record_masked("__itruediv__", "masked:integer-cast-updates-mask", a.astype("i4"), b.astype("i4"),
                  left_mask=lm, right_mask=rm, observe_failure=True)
    record_masked("__iadd__", "masked:readonly-updates-mask", a, b,
                  left_mask=lm, right_mask=rm, readonly=True, observe_failure=True)
    record_masked("__ipow__", "masked:nonfinite-power", np.array([-1., 0., 4., 16.]),
                  np.array([0.5, -1., 0.5, 0.5]), right_mask=rm)
    record_masked("__matmul__", "masked:vector-product-keeps-mask-shape", np.eye(2, dtype="i4"),
                  np.ones(2, dtype="i4"), left_mask=lm)
    for method in ("__matmul__", "__rmatmul__"):
        vector = np.array([1, 1], dtype="i4")
        record_masked(method, "masked:scalar-product-vector-mask", vector, vector, left_mask=[True, True])
        record_masked(method, "masked:scalar-product-nomask", vector, vector)
    for method in ("__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__",
                   "__ipow__", "__divmod__", "__rdivmod__"):
        record_masked(method, "masked:object-operand", np.array([2, 3], dtype="i4"),
                      literal=None, left_mask=[True, False])
    for method in ("__iadd__", "__isub__"):
        for dtype in ("S4", "m8[D]", "M8[D]"):
            record_masked(method, f"masked:{dtype}:fill", np.array([1, 2], dtype="i4"),
                          np.array([3, 4], dtype="i4"), left_mask=[True, False], dtype=dtype)
    for method in ("__divmod__", "__eq__", "__ne__"):
        record_masked(method, "masked:same-mask-alias", np.array([1, 2], dtype="i4"), left_mask=[True, False], same=True)
    record_masked("__iadd__", "masked:strict-string-fill", np.array([1, 2], dtype="i4"),
                  np.array([3, 4], dtype="i4"), left_mask=[True, False], dtype="strict:T")
    record_masked("__ipow__", "masked:complex64-nonfinite", np.array([0j, 2+0j], dtype="c8"),
                  np.array([-1+0j, -1+0j], dtype="c8"))
    for method in MASKED_EXISTING:
        a = np.array([2, 3, 4, 6], dtype="i4")
        b = np.array([1, 2, 3, 1], dtype="i4")
        record_masked(method, "masked:existing-nomask", a, b)
        record_masked(method, "masked:existing-two-masks", a, b, left_mask=lm, right_mask=rm)
        record_masked(method, "masked:existing-hard", a, b, left_mask=lm, hard=True)
    for method in ("__abs__", "__pos__", "__eq__", "__ne__"):
        scalar = np.array(3, dtype="i4")
        record_masked(method, "masked:unmasked-0d", scalar, literal=3)
        record_masked(method, "masked:masked-0d", scalar, literal=3, left_mask=[True])


if __name__ == "__main__":
    generate()
    path = Path(surface.CORPUS) / "array_operators.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(",", ":")) + "\n")
    print(f"{len(surface.CASES)} cases written to {path}")
