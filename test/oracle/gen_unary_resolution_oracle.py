"""Descriptor-only verification of the unary NumPy ufunc loops."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from numpy_pin import require


OPERATORS = (
    "positive", "sign", "reciprocal", "invert", "logical_not", "sqrt", "cbrt", "exp",
    "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "arcsin",
    "arccos", "arctan", "isfinite", "isinf", "isnan", "signbit", "floor", "ceil",
    "trunc", "rint", "negative", "absolute", "square", "modf", "frexp",
    "arccosh", "arcsinh", "arctanh", "bitwise_count", "conjugate", "cosh", "deg2rad", "degrees",
    "fabs", "isnat", "rad2deg", "radians", "sinh", "spacing", "tanh",
)
PREDICATES = ("logical_not", "isfinite", "isinf", "isnan", "signbit", "isnat")
WEAK = {"#int": int, "#float": float, "#complex": complex}
NATIVE = ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "g", "c8", "c16", "G")


def resolve(operator, dtypes, signature, casting, reduction):
    descriptors = tuple(None if item is None else WEAK[item] if item in WEAK else np.dtype(item) for item in dtypes)
    if isinstance(signature, tuple):
        signature = tuple(None if item is None else type(np.dtype(item)) for item in signature)
    options = {"casting": casting, "reduction": reduction}
    if signature is not None:
        options["signature"] = signature
    return "\n".join(repr(dt) for dt in operator.resolve_dtypes(descriptors, **options))


def generate():
    for name in OPERATORS:
        operator = getattr(np, name)

        def case(label, dtype, *, out=None, signature=None, casting="same_kind", reduction=False):
            operands = (dtype, *((None,) * operator.nout if out is None else out))
            if isinstance(signature, tuple):
                assert len(signature) in (1, 1 + operator.nout)
            params = {"unary": True, "dtypes": operands, "signature": signature, "casting": casting, "reduction": reduction}
            if dtype in NATIVE:
                params["dtype"] = np.dtype(dtype).name
            key = f"ufunc.{name}.resolve_dtypes"
            row = {"id": f"unary_dtype_resolution/{name}/{label}", "op": key, "layout": label,
                   "valueclass": "surface", "operands": [], "params": params}
            try:
                row["expected"] = {"kind": "text", "value": resolve(operator, operands, signature, casting, reduction)}
            except (ValueError, TypeError) as error:
                row["expected"] = {"kind": "text"}
                row["expects_throw"] = True
                row["error"] = {"type": type(error).__name__, "text": str(error)}
            return row

        for dtype in (*NATIVE, "m8[2D]", "M8[ms]", ">f4", ">m8[2D]", "S4", "U4", "T", "V4", *WEAK):
            yield case(dtype, dtype)
        yield case("invalid-signature-length", "i2", signature="f->")
        yield case("invalid-single-type", "i2", signature="f")
        yield case("invalid-single-none", "i2", signature=(None,))
        yield case("missing-input", None)
        yield case("reduction", None, reduction=True)
        yield case("no-casting", "i1", casting="no")
        yield case("weak-int-no-casting", "#int", casting="no")
        yield case("output-casting", "f4", out=("i2",) + (None,) * (operator.nout - 1))

        explicit = "f->fi" if name == "frexp" else "f->ff" if name == "modf" else "f->?" if name in PREDICATES else "f->f"
        if name == "bitwise_count":
            explicit = "i->B"
        elif name == "isnat":
            explicit = "m->?"
        yield case("explicit-loop", "f8", signature=explicit)
        yield case("explicit-input-cast", "f8", signature=explicit, casting="safe")
        yield case("explicit-weak-literal", "#int", signature=explicit, casting="no")
        yield case("explicit-weak-complex", "#complex", signature=explicit, casting="no")
        yield case("explicit-text-unsafe", "U4", signature=explicit, casting="unsafe")
        yield case("explicit-variable-text-unsafe", "T", signature=explicit, casting="unsafe")

        more = (None,) * (operator.nout - 1)
        first_output = "?" if name in PREDICATES else "f4"
        if name == "bitwise_count":
            first_output = "u1"
        yield case("output-only-widen", "i1", signature=(None, first_output, *more))
        yield case("output-only-narrow", "f8", signature=(None, first_output, *more))
        yield case("output-only-fixed-text", "U4", signature=(None, first_output, *more))
        yield case("output-only-variable-text", "T", signature=(None, first_output, *more))
        yield case("fixed-input", "f8", signature=("f4", None, *more))
        yield case("fixed-bool-input", "i2", signature=("?", None, *more), casting="unsafe")
        yield case("fixed-int16-input", "f8", signature=("i2", None, *more))
        yield case("fixed-temporal-input", "m8[2D]", signature=("m8", None, *more))
        yield case("fixed-complex-output", "f4", signature=(None, "D", *more))
        yield case("native-exact-output", "f4", out=("f4", *more), casting="no")
        if operator.nout == 2:
            yield case("weak-literal-partial-output", "#int", signature=(None, "f4", None))
            yield case("first-output-too-narrow", "f4", out=("i2", None))
            yield case("second-output-casting", "f4", out=(None, "i2"), casting="safe")
            yield case("partial-second-output", "i2", signature=(None, None, "i"))
            yield case("full-output-signature", "f8", signature=(None, "f4", "f4"))
        if name in ("absolute", "negative", "positive", "sign"):
            yield case("legacy-temporal-class", "M8[ms]", signature=("m8", None))
            yield case("legacy-temporal-string-cast", "T", signature=("m8", None))
        if name in ("absolute", "negative", "positive"):
            yield case("weak-float-temporal-output", "#float", signature=(None, "m8"), casting="unsafe")
            yield case("weak-complex-temporal-output", "#complex", signature=(None, "m8"), casting="unsafe")
        if name == "sign":
            yield case("legacy-timedelta-output", "m8[2D]", signature=(None, "f4"))
        if name == "negative":
            yield case("legacy-temporal-bool", "?", signature="m->m")
        if name in ("isfinite", "isinf", "isnan", "isnat"):
            yield case("fixed-temporal-classifier", "#int", signature="M->?", casting="no")
            yield case("fixed-temporal-classifier-text", "U4", signature="M->?", casting="unsafe")
        if name == "isnat":
            yield case("variable-text-signature-input", "M8[ms]", signature=("T", None), casting="unsafe")
            yield case("variable-text-signature-output", "m8[2D]", signature=(None, "T"), casting="unsafe")


if __name__ == "__main__":
    require(np, "unary dtype resolution")
    output = Path(__file__).resolve().parents[1] / "NumSharp.Tests.Oracle/Fuzz/corpus/unary_dtype_resolution.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in generate():
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
