"""Record direct array operator slots, including output identity and writes to the input."""

import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface


IN_PLACE = ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow",
            "and", "or", "xor", "lshift", "rshift")
PRODUCTS = ("__matmul__", "__rmatmul__", "__imatmul__")


def encode(value):
    array = np.asarray(value)
    shape = ",".join(map(str, array.shape))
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


if __name__ == "__main__":
    generate()
    path = Path(surface.CORPUS) / "array_operators.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(",", ":")) + "\n")
    print(f"{len(surface.CASES)} cases written to {path}")
