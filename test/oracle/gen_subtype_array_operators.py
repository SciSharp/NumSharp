"""Record ordinary array operators and subclass-specific writeback."""

import json
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface
from gen_array_operators import IN_PLACE, PRODUCTS, encode
from gen_mapped_array_operators import ORDINARY, result_value

NDARRAY = "invert lshift mod neg pos radd rand rlshift rmod rmul ror rrshift rshift rsub rtruediv rxor".split()
MATRIX = "abs divmod floordiv rdivmod rfloordiv rlshift rrshift".split()
CHARARRAY = (
    "and invert lshift neg or pos rand rlshift ror rrshift rshift rsub rtruediv rxor sub truediv xor "
    "abs divmod floordiv pow rdivmod rfloordiv rpow"
).split()
UNARY = ("__abs__", "__invert__", "__neg__", "__pos__")
RECORD_FIELDS = {
    "V2": "V2", "fieldless": [], "subarray": [("tag", "i1"), ("a", ">i4", (2,))],
    "temporal": [("a", "M8[D]")], "hours": [("a", "M8[h]")], "duration": [("a", "m8[D]")],
    "integer": [("a", "i4")], "opaque-field": [("a", "V2")], "opaque-subarray": [("a", "V2", (2,))],
    "bytes": [("a", "S2")], "unicode": [("a", "U2")],
}


def record(owner, method, label, first, second=None, *, literal=None,
           dtype=None, numeric_view=False, rhs_owner=None, readonly=False, rhs_dtype=None, rhs_record_dtype=None,
           layout="c", flags=False):
    params = {"member": f"{owner}.{method}", "owner": owner, "slot": method, "ordinary": True}
    if second is None:
        params["literal"] = literal
    if dtype:
        params["text_dtype"] = dtype
    if rhs_owner:
        params["rhs_owner"] = rhs_owner
    if rhs_dtype:
        params["rhs_dtype"] = rhs_dtype
    if rhs_record_dtype:
        params["rhs_record_dtype"] = rhs_record_dtype
    if numeric_view:
        params["numeric_view"] = True
    if readonly:
        params["readonly"] = True
    if flags:
        params["result_flags"] = True

    def array_class(kind, data, dtype):
        if kind == "matrix":
            return np.asmatrix(data)
        if kind == "char.chararray":
            result = data.astype(dtype).view(np.char.chararray)
            return result.view("u4") if numeric_view else result
        if kind == "recarray":
            if dtype == "numeric":
                return data.view(np.recarray)
            order = "F" if layout == "f" else "C"
            if dtype in RECORD_FIELDS:
                descr = RECORD_FIELDS[dtype]
                result = np.zeros(data.shape, descr, order=order).view(np.recarray)
                if dtype in ("V2", "opaque-field"):
                    field = result if dtype == "V2" else result["a"]
                    field.view("u2")[...] = data
                if dtype == "subarray":
                    result["a"][..., 0] = data
                    result["a"][..., 1] = 9
                if dtype in ("temporal", "hours", "duration"):
                    result["a"] = (data * (24 if dtype == "hours" else 1)).astype(descr[0][1])
                    result["a"][data == 1] = "NaT"
                if dtype == "integer":
                    result["a"] = data
                return result
            result = np.rec.fromarrays([data, data + 1], names="a,b")
            return result.copy(order="F") if layout == "f" else result
        return data

    def run(arrays):
        a = array_class(owner, arrays[0], dtype)
        b = literal
        if second is not None:
            right = arrays[1].astype(rhs_dtype) if rhs_dtype else arrays[1]
            b = array_class(rhs_owner, right, rhs_record_dtype or dtype)
        if readonly:
            a.setflags(write=False)
        args = () if method in UNARY else (b,)
        result = getattr(a, method)(*args)
        if isinstance(result, np.ndarray):
            relation = "self" if a is result else "view" if np.shares_memory(a, result) else "new"
        else:
            relation = "new"
        output = f"{relation}\n{result_value(result)}\n{encode(a)}"
        if flags:
            output += f"\n{int(result.flags.f_contiguous)}:{int(result.flags.c_contiguous)}:{int(result.flags.writeable)}"
        return output

    descs = [surface.operand(array, layout)[1] for array in (first, second) if array is not None]
    surface.emit("array_operators", "array_operator", label, descs, params, "text", run)


def generate():
    a = np.array([[1, 2], [3, 4]], dtype="i4")
    b = np.array([[4, 3], [2, 1]], dtype="i4")
    for owner, operations in (("ndarray", NDARRAY), ("matrix", MATRIX), ("recarray", ORDINARY)):
        for name in operations:
            method = f"__{name}__"
            record(owner, method, "ordinary:array", a, b, rhs_owner=owner)
            record(owner, method, "ordinary:weak", a, literal=2)
            if owner == "recarray":
                record(owner, method, "record:numeric", a, b, rhs_owner=owner, dtype="numeric")
    for name in CHARARRAY:
        method = f"__{name}__"
        for dtype in ("U4", "S4"):
            record("char.chararray", method, f"{dtype}:chararray", a, b, dtype=dtype, rhs_owner="char.chararray")
            record("char.chararray", method, f"{dtype}:weak", a, literal=2, dtype=dtype)
        record("char.chararray", method, "U4:numeric-view", a, literal=2, dtype="U4", numeric_view=True)
    for method in (*[f"__i{slot}__" for slot in IN_PLACE], *PRODUCTS):
        record("recarray", method, "record:array", a, b, rhs_owner="recarray")
        record("recarray", method, "record:weak", a, literal=2)
        record("recarray", method, "record:numeric", a, b, rhs_owner="recarray", dtype="numeric")
        for dtype in ("U4", "S4"):
            record("char.chararray", method, f"{dtype}:chararray", a, b, dtype=dtype, rhs_owner="char.chararray")
            record("char.chararray", method, f"{dtype}:weak", a, literal=2, dtype=dtype)
    record("char.chararray", "__iadd__", "U2:truncate", np.array([12, 34], dtype="i4"),
           np.array([56, 78], dtype="i4"), dtype="U2", rhs_owner="char.chararray")
    record("char.chararray", "__iadd__", "U2:readonly", a, b, dtype="U2", rhs_owner="char.chararray", readonly=True)
    record("char.chararray", "__isub__", "U4:numeric-view", a, literal=1, dtype="U4", numeric_view=True)
    for method in ("__eq__", "__ne__"):
        record("recarray", method, "record:promoted-fields", a, a, rhs_owner="recarray", rhs_dtype="i8")
        record("recarray", method, "record:broadcast", a, b[0], rhs_owner="recarray")
        record("recarray", method, "record:refuse-broadcast", a, np.arange(3, dtype="i4"), rhs_owner="recarray")
        record("recarray", method, "record:fortran", a, b, rhs_owner="recarray", layout="f", flags=True)
        record("recarray", method, "record:0d", a[0, 0], b[0, 0], rhs_owner="recarray", flags=True)
        for dtype in ("V2", "fieldless", "subarray", "temporal", "opaque-field"):
            record("recarray", method, f"record:{dtype}", a, a if dtype == "temporal" else b,
                   rhs_owner="recarray", dtype=dtype, layout="f", flags=True)
        record("recarray", method, "record:opaque-subarray-0d", a[0, 0], b[0, 0],
               rhs_owner="recarray", dtype="opaque-subarray", flags=True)
        for lhs, rhs in (("temporal", "hours"), ("temporal", "duration"), ("duration", "integer"),
                         ("integer", "duration"), ("bytes", "unicode"), ("integer", "bytes")):
            record("recarray", method, f"record:{lhs}-{rhs}", a, a,
                   rhs_owner="recarray", dtype=lhs, rhs_record_dtype=rhs, layout="f", flags=True)
    for method in ("__add__", "__radd__", "__mul__", "__floordiv__", "__divmod__", "__pow__"):
        for dtype in ("numeric", None):
            record("recarray", method, "record:None:" + (dtype or "structured"), a, dtype=dtype)
    record("recarray", "__add__", "record:numeric-0d", a[0, 0], b[0, 0], rhs_owner="recarray", dtype="numeric", flags=True)


if __name__ == "__main__":
    generate()
    path = Path(surface.CORPUS) / "subtype_array_operators.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(",", ":")) + "\n")
    print(f"{len(surface.CASES)} cases written to {path}")
