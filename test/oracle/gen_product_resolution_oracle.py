"""Resolve the NumPy product gufuncs without constructing or multiplying arrays."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from numpy_pin import require


OPS = ("matmul", "matvec", "vecdot", "vecmat")
DTYPES = ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16",
          ">f4", "m8[D]", "M8[ms]", "S3", "U4", "T", "V4", "#int", "#float", "#complex")
WEAK = {"#int": int, "#float": float, "#complex": complex}


def descriptor(spec):
    if spec is None:
        return None
    return WEAK[spec] if spec in WEAK else np.dtype(spec)


def case(name, label, dtypes, signature=None, casting="same_kind", reduction=False):
    operation = f"ufunc.{name}.resolve_dtypes"
    params = {"dtypes": dtypes, "signature": signature, "casting": casting, "reduction": reduction}
    row = {"id": f"product_resolution/{name}/{label}", "op": operation, "layout": label,
           "valueclass": "surface", "operands": [], "params": params}
    options = {"casting": casting, "reduction": reduction}
    if signature is not None:
        options["signature"] = (tuple(None if item is None else type(np.dtype(item)) for item in signature)
                                if isinstance(signature, tuple) else signature)
    try:
        resolved = getattr(np, name).resolve_dtypes(tuple(map(descriptor, dtypes)), **options)
        row["expected"] = {"kind": "text", "value": "\n".join(map(repr, resolved))}
    except (TypeError, ValueError) as error:
        row["expected"] = {"kind": "text"}
        row["expects_throw"] = True
        row["error"] = {"type": type(error).__name__, "text": str(error)}
    return row


def generate():
    for name in OPS:
        # Probe partial signatures before other calls can populate NumPy's ufunc dispatch cache.
        yield case(name, "input-only", ("i4", "d", None), ("f", None, None))
        yield case(name, "asymmetric", ("i4", "d", None), "fd->f")
        yield case(name, "weak-fixed-input", ("?", "#float", None), (None, "i", None), "safe")
        yield case(name, "weak-fixed-output", ("?", "#float", None), (None, None, "i"), "safe")
        yield case(name, "weak-complex-to-single", ("?", "#complex", None), (None, None, "f"), "safe")
        yield case(name, "partial-void-input", ("?", "V4", None), ("f", None, None), "unsafe")
        yield case(name, "partial-temporal-signature", ("?", "?", None), ("M8[D]", None, None), "unsafe")
        yield case(name, "bytes-output-signature", ("h", "f", None), (None, None, "S3"))
        yield case(name, "temporal-output-signature", ("h", "f", None), (None, None, "M8[D]"))
        yield case(name, "reduce-first-input-cast", (None, "d", None), ("f", None, None), "safe", True)
        yield case(name, "unsafe-void-input", ("?", "V4", None), (None, None, "f"), "unsafe")
        yield case(name, "safe-void-output", ("i", "i", "V4"), casting="safe")
        yield case(name, "narrow-void-output", ("i", "i", "V1"), casting="safe")
        for left, right in product(DTYPES, repeat=2):
            yield case(name, f"default:{left}:{right}", (left, right, None))
        yield case(name, "explicit-c-int", ("i4", "b", None), "ii->i")
        yield case(name, "output-only", ("i4", "d", None), (None, None, "f"))
        yield case(name, "output-only-safe", ("i4", "d", None), (None, None, "f"), "safe")
        yield case(name, "out-cast", ("f", "d", "f"), casting="safe")
        yield case(name, "weak-left", ("#float", "f", None), "ff->f", "no")
        yield case(name, "unsafe-text", ("U4", "d", None), (None, None, "f"), "unsafe")
        yield case(name, "unsafe-variable-text", ("T", "d", None), "ff->f", "unsafe")
        yield case(name, "variable-text-output-only", ("T", "d", None), (None, None, "f"), "unsafe")
        yield case(name, "invalid-signature", ("i", "i", None), "i->i")
        yield case(name, "missing-second-input", ("i", None, None))
        yield case(name, "descriptor-only-reduction", (None, "i2", None), reduction=True)
        yield case(name, "reduction-with-output", (None, "i2", "i4"), reduction=True)


if __name__ == "__main__":
    require(np, "product ufunc dtype resolution")
    output = Path(__file__).resolve().parents[1] / "NumSharp.Tests.Oracle/Fuzz/corpus/product_dtype_resolution.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in generate():
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
