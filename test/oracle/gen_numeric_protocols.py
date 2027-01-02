"""Record direct numeric slots, including NumPy scalar and zero-dimensional array distinctions."""

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np

import gen_surface_oracle as surface


NUMERIC = {
    "byte": "b", "short": "h", "intc": "i", "long": "l", "longlong": "q",
    "ubyte": "B", "ushort": "H", "uintc": "I", "ulong": "L", "ulonglong": "Q",
    "half": "e", "single": "f", "double": "d", "longdouble": "g",
    "csingle": "F", "cdouble": "D", "clongdouble": "G",
}
BINARY = ("__floordiv__", "__rfloordiv__", "__divmod__", "__rdivmod__", "__pow__", "__rpow__")
PORTABLE = {"l": "i8", "L": "u8", "g": "f8", "G": "c16"}


def encode(value, original, portable):
    if value is NotImplemented:
        return "NotImplemented"
    if isinstance(value, tuple):
        return "\n".join(encode(item, original, portable) for item in value)
    if type(value) is int:
        return "int:" + str(value)
    array = np.asarray(value)
    if portable is not None and array.dtype == original:
        array = array.astype(portable)
    elif portable == "c16" and array.dtype.num == np.dtype("g").num:
        array = array.astype("f8")
    category = "scalar" if isinstance(value, np.generic) else "array"
    shape = ",".join(map(str, array.shape))
    return f"{category}:{array.dtype.name}:{shape}:{array.tobytes().hex()}"


def record(owner, method, label, source, *, scalar=False, dtype=None, literal=None, has_literal=False,
           operand=None, scalar_operand=False, modulus=None, errors=None, complex_libm=False):
    params = {"member": f"{owner}.{method}", "scalar": scalar}
    if dtype is not None:
        params["dtype"] = dtype
    if has_literal:
        if isinstance(literal, complex):
            params["value"] = [literal.real, literal.imag]
        else:
            params["value"] = literal if not isinstance(literal, int) or abs(literal) < 2**53 else str(literal)
    if operand is not None:
        params["operand"] = True
    if scalar_operand:
        params["scalar_operand"] = True
    if complex_libm:
        params["complex_libm"] = True
    if modulus is not None:
        params["modulo"] = modulus
    if errors is not None:
        params["err"] = errors

    def run(arrays):
        # NumSharp stores longdouble and clongdouble in double-precision lanes, even when the
        # host NumPy exposes an extended-precision C type.
        working_dtype = PORTABLE.get(dtype) if dtype in ("g", "G") and sys.platform == "linux" else dtype
        receiver = arrays[0]
        if working_dtype is not None:
            target = np.dtype(working_dtype)
            # astype(copy=False) can keep an equivalent C integer dtype, e.g. C long
            # when C long long was requested. The scalar slot belongs to the exact class.
            receiver = receiver.astype(target, copy=receiver.dtype.num != target.num)
        if scalar:
            receiver = receiver[()]
        args = (arrays[1][()] if scalar_operand else arrays[1],) if operand is not None else (literal,) if has_literal else ()
        if modulus is not None:
            args = (*args, modulus)
        with np.errstate(all=errors or "ignore"):
            result = getattr(receiver, method)(*args)
        return encode(result, receiver.dtype, PORTABLE.get(dtype))

    surface.emit("numeric_protocol", f"ndarray.{method}", label, [source] if operand is None else [source, operand],
                 params, "text", run)


def array(value, dtype):
    return surface.operand(np.array(value, dtype=dtype), "c")[1]


def generate():
    for owner, dtype in {"generic": "?", **NUMERIC}.items():
        dt = np.dtype(dtype)
        value = 3 if dt.kind != "c" else 2+2j
        if dt.kind in "if":
            value = -3
        source = array(value, PORTABLE.get(dtype, dtype))
        params = {"scalar": True, "dtype": dtype}
        record(owner, "__abs__", dtype, source, **params)
        for method in BINARY:
            for literal in (2, -1, 0.5):
                record(owner, method, f"{dtype}:{literal}", source, literal=literal, has_literal=True,
                       complex_libm=dtype in ("D", "G") and (method, literal) in (("__pow__", 0.5), ("__rpow__", -1)),
                       **params)
            operand_dtype = "u2" if dtype == "L" else "i2"
            record(owner, method, f"{dtype}:array", source, operand=array([1, 2], operand_dtype), **params)
            if method in ("__pow__", "__rpow__"):
                record(owner, method, f"{dtype}:modular", source, literal=2, has_literal=True, modulus=3, **params)
        if dt.kind in "iu":
            record(owner, "__index__", dtype, source, **params)
            for digits in (None, 0, 3, -1, True, 1.5):
                record("integer", "__round__", f"{dtype}:{digits}", source, literal=digits, has_literal=True, **params)
        if dt.kind == "f":
            for digits in (None, 0, 3, -1, True, 1.5):
                record("floating", "__round__", f"{dtype}:{digits}", array(-2.5, PORTABLE.get(dtype, dtype)),
                       literal=digits, has_literal=True, **params)

    for dtype in ("?", "i1", "u1", "i4", "i8", "u8", "f2", "f4", "f8", "c8", "c16"):
        data = np.array([[0, 1, 2], [3, 4, 1]], dtype=dtype)
        for layout, source in surface.kinds_of(data, ["c", "f", "strided_neg", "bcast_offset"]):
            record("ndarray", "__abs__", f"{dtype}:{layout}", source)
            for method in BINARY:
                for literal in (2, -1, 0.5):
                    record("ndarray", method, f"{dtype}:{layout}:{literal}", source, literal=literal, has_literal=True)
        scalar_array = array(2, dtype)
        record("ndarray", "__index__", f"{dtype}:zero-d", scalar_array)
        record("ndarray", "__index__", f"{dtype}:rank-one", array([2], dtype))
        for method in ("__pow__", "__rpow__"):
            record("ndarray", method, f"{dtype}:zero-d", scalar_array, literal=2, has_literal=True)
            record("ndarray", method, f"{dtype}:modular", scalar_array, literal=2, has_literal=True, modulus=3)

    for dtype, owner in (("f2", "half"), ("f4", "single"), ("f8", "double")):
        for method in ("__floordiv__", "__divmod__", "__pow__"):
            record(owner, method, f"{dtype}:zero-divisor", array(0, dtype), literal=0 if method != "__pow__" else -1,
                   errors="raise", scalar=True, has_literal=True)
            record(owner, method, f"{dtype}:zero-array-divisor", array(0, dtype), operand=array([0, 0], dtype),
                   errors="raise", scalar=True)
        for value in (float("nan"), float("inf"), float("-inf"), -0.0):
            record("floating", "__round__", f"{dtype}:{value}", array(value, dtype), scalar=True)

    limit = array(2**64 - 1, "Q")
    record("ulonglong", "__index__", "full-uint64", limit, scalar=True, dtype="Q")
    record("ndarray", "__index__", "full-uint64-0d", limit)
    record("integer", "__round__", "full-uint64-none", limit, scalar=True, dtype="Q")
    record("integer", "__round__", "full-uint64-negative-digits", limit, scalar=True, dtype="Q", literal=-1,
           has_literal=True, errors="raise")
    for value, dtype, owner in ((2.9465066e-23, "f4", "single"), (2.3315311434106746e132, "f8", "double")):
        record(owner, "__pow__", "scalar-pow-rounding", array(value, dtype), scalar=True, literal=2, has_literal=True)
        record("ndarray", "__pow__", "array-square-rounding", array(value, dtype), literal=2, has_literal=True)

    for method in BINARY:
        for owner, dtype, other in (("byte", "i1", "i2"), ("byte", "i1", "u1"), ("single", "f4", "i2"),
                                    ("single", "f4", "c16"), ("csingle", "c8", "c16")):
            record(owner, method, f"{dtype}:{other}:scalar", array(2, dtype), scalar=True,
                   operand=array(2, other), scalar_operand=True)
        for owner, scalar in (("byte", True), ("ndarray", False)):
            record(owner, method, "none-operand", array(2, "i1") if scalar else array([2], "i1"),
                   scalar=scalar, literal=None, has_literal=True)

    for dtype, owner in (("i1", "byte"), ("i2", "short"), ("i4", "intc"), ("i8", "longlong")):
        minimum = np.iinfo(dtype).min
        for scalar in (True, False):
            source = array(minimum if scalar else [minimum], dtype)
            record(owner if scalar else "ndarray", "__abs__", f"{dtype}:minimum", source, scalar=scalar, errors="raise")
            for method in ("__floordiv__", "__divmod__"):
                for literal in (0, -1):
                    record(owner if scalar else "ndarray", method, f"{dtype}:minimum:{literal}", source,
                           scalar=scalar, literal=literal, has_literal=True, errors="raise")

    for dtype, owner in (("c8", "csingle"), ("c16", "cdouble")):
        record(owner, "__pow__", f"{dtype}:negative-zero-base-scalar", array(0j, dtype), scalar=True,
               literal=-1, has_literal=True, errors="raise")
        record("ndarray", "__pow__", f"{dtype}:negative-zero-base", array([0j], dtype),
               literal=-1, has_literal=True, errors="raise")
        maximum = np.finfo(dtype).max
        record(owner, "__pow__", f"{dtype}:reciprocal-overflow", array(complex(maximum, maximum), dtype), scalar=True,
               literal=-1, has_literal=True, errors="raise")
        record("ndarray", "__pow__", f"{dtype}:square-fused", array([complex(maximum, maximum)], dtype),
               literal=2, has_literal=True)

    for dtype, owner in (("f2", "half"), ("f4", "single"), ("i4", "intc"), ("Q", "ulonglong")):
        source = array(0, dtype)
        for method in BINARY:
            for literal in (2**63, 2**64, -(2**65)):
                record(owner, method, f"{dtype}:wide-int:{literal}", source, scalar=True, literal=literal, has_literal=True)
        if dtype in ("f2", "f4"):
            record(owner, "__rpow__", f"{dtype}:python-complex", source, scalar=True, literal=1j, has_literal=True)
            record("floating", "__round__", f"{dtype}:np-float-digits", source, scalar=True,
                   operand=array(2, "f2"), scalar_operand=True)
            record("floating", "__round__", f"{dtype}:np-bool-digits", source, scalar=True,
                   operand=array(True, "?"), scalar_operand=True)
            for digits in (100, 100_000, -100_000):
                record("floating", "__round__", f"{dtype}:large-digits:{digits}", source, scalar=True, literal=digits,
                       has_literal=True, errors="raise")

    for owner, dtype in (("long", "l"), ("longlong", "q")):
        for method in BINARY:
            for literal in (2**63, -(2**65)):
                record(owner, method, f"{dtype}:C-signed-width:{literal}", array(0, "i8"), dtype=dtype,
                       scalar=True, literal=literal, has_literal=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux-expected", action="store_true", help="Write the differing Linux x64 reference outcomes.")
    args = parser.parse_args()
    generate()
    path = Path(surface.CORPUS) / "numeric_protocols.jsonl"
    if args.linux_expected:
        if sys.platform != "linux" or platform.machine() != "x86_64":
            parser.error("--linux-expected requires the pinned Linux x64 NumPy")
        windows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        overrides = {}
        for ref, linux in zip(windows, surface.CASES, strict=True):
            if ref["id"] != linux["id"] or ref["params"] != linux["params"]:
                raise ValueError(f"Numeric protocol case differs from the Windows corpus: {linux['id']}")
            expected = linux.get("error") or linux["expected"]["value"]
            if expected != (ref.get("error") or ref["expected"]["value"]):
                overrides[linux["id"]] = ({"Error": {"Type": expected["type"], "Text": expected["text"]}}
                                          if "error" in linux else {"Value": expected})
        path = path.parent.parent / "numeric_protocols.linux-x64.json"
        path.write_text(json.dumps(overrides, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        if sys.platform != "win32":
            parser.error("Generate the primary corpus on Windows or select --linux-expected")
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for case in surface.CASES:
                stream.write(json.dumps(case, separators=(",", ":")) + "\n")
