"""Record text ufunc loop descriptors from NumPy."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from gen_strings_oracle import TEXT_UFUNC_NAMES
from gen_product_resolution_oracle import descriptor
from numpy_pin import require


ROOT = Path(__file__).resolve().parents[1] / "NumSharp.Tests.Oracle"


def resolved(name, label, dtypes, signature=None, casting="same_kind", reduction=False):
    operation = getattr(np.strings, name)
    row = {"id": f"text_method_resolution/{name}/{label}", "op": f"ufunc.strings.{name}.resolve_dtypes",
           "layout": label, "valueclass": "surface", "operands": [],
           "params": {"unary": True, "dtypes": dtypes, "signature": signature, "casting": casting, "reduction": reduction}}
    options = {"casting": casting, "reduction": reduction}
    if signature is not None:
        options["signature"] = tuple(None if dtype is None else type(np.dtype(dtype)) for dtype in signature)
    try:
        result = operation.resolve_dtypes(tuple(map(descriptor, dtypes)), **options)
        row["expected"] = {"kind": "text", "value": "\n".join(map(repr, result))}
    except (ValueError, TypeError) as error:
        row["expected"] = {"kind": "text"}
        row["expects_throw"] = True
        row["error"] = {"type": type(error).__name__, "text": str(error)}
    return row


def resolutions():
    dtypes = ("S0", "S3", "U0", "U6", ">U3", "T", "?", "i1", "i4", "i8", "u8", "f2", "f4", "f8", "c8", "c16",
              "V4", "m8[D]", "M8[D]", "#int", "#float", "#complex")
    for name in TEXT_UFUNC_NAMES:
        natural = "i8" if name == "str_len" else "?"
        for dtype in dtypes:
            yield resolved(name, f"default:{dtype}", (dtype, None))
        for dtype, loop, casting in product(dtypes, ("S", "U", "T"), ("same_kind", "safe", "unsafe")):
            yield resolved(name, f"fixed-input:{dtype}:{loop}:{casting}", (dtype, None), (loop, None), casting)
        for dtype, output, casting in product(("S3", "U3", "T", "i4"), ("f4", "i4", "S4", "U5", "T", "V1", "V32"), ("same_kind", "safe")):
            yield resolved(name, f"output:{dtype}:{output}:{casting}", (dtype, output), casting=casting)
        for dtype, fixed in product(("S3", "U3", "T", "i4"), (natural, "f4", "T")):
            yield resolved(name, f"fixed-output:{dtype}:{fixed}", (dtype, None), (None, fixed))
        yield resolved(name, "reduction-refused", ("U3", None), reduction=True)
        yield resolved(name, "missing-input-refused", (None, None))


if __name__ == "__main__":
    require(np, "text ufunc methods")
    path = ROOT / "Fuzz/corpus/text_ufunc_resolution.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in resolutions():
            stream.write(json.dumps(case, separators=(",", ":")) + "\n")
