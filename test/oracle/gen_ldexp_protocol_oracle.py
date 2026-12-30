"""Generate ldexp's mixed-dtype method contracts from the NumPy pin."""

import os
from itertools import product

import numpy as np

import gen_surface_oracle as surface
from gen_binary_at_oracle import update
from gen_product_resolution_oracle import case as resolution
from gen_ufunc_ordered_folds import descriptor, record


def outer(label, descriptors, *, raise_errors=False, **params):
    def run(arrays):
        kwargs = {"dtype": params["dtype"]} if "dtype" in params else {}
        if "out" in params:
            kwargs["out"] = arrays[2]
        if "mask" in params:
            kwargs["where"] = arrays[-1]
        with np.errstate(all="raise" if raise_errors else "ignore"):
            return np.ldexp.outer(*arrays[:2], **kwargs)

    surface.emit("ldexp_protocol", "ufunc.ldexp.outer", label, descriptors,
                 {**params, "err": "raise"} if raise_errors else params, "array", run)


def generate():
    dtypes = ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16",
              ">f4", "m8[D]", "M8[D]", "S3", "U4", "T", "V4", "#int", "#float", "#complex")
    for left, right in product(dtypes, repeat=2):
        label = f"resolve:{left}:{right}"
        row = resolution("ldexp", label, (left, right, None))
        row["id"] = f"ldexp_protocol/{label}"
        surface.CASES.append(row)
    for dtype, out in product(dtypes[:20], (None, "f4", "i4")):
        label = f"reduce-resolve:{dtype}:{out}"
        row = resolution("ldexp", label, (out, dtype, None), reduction=True)
        row["id"] = f"ldexp_protocol/{label}"
        surface.CASES.append(row)
    for signature, casting in product(("fi->f", "ei->e", "di->d", "gg->g", ("f", None, None), (None, None, "f")),
                                      ("unsafe", "same_kind", "safe", "no")):
        label = f"signature:{signature}:{casting}"
        row = resolution("ldexp", label, ("f4", "i8", None), signature, casting)
        row["id"] = f"ldexp_protocol/{label}"
        surface.CASES.append(row)
    for label, operands, signature, casting, reduction in (
        ("wide-class-exact", ("g", "i", None), None, "no", False),
        ("refuse-dummy-input-cast", (None, "i", None), None, "no", True),
        ("right-signature-reduction", (None, "i1", None), (None, "i", None), "same_kind", True),
        ("weak-fixed-exponent", ("?", "#float", None), ("f", "i", None), "safe", False),
        ("void-fixed-exponent", ("?", "V4", None), ("f", "i", None), "unsafe", False),
    ):
        row = resolution("ldexp", label, operands, signature, casting, reduction)
        row["id"] = f"ldexp_protocol/{label}"
        surface.CASES.append(row)

    for dtype in dtypes[:17]:
        source = np.array([[2, 1, 0, 2], [3, 0, 1, 2], [1, 2, 2, 0]], dtype=dtype)
        for layout, operand in surface.kinds_of(source, ["c", "f", "strided_neg", "bcast_offset"]):
            record("ldexp", "reduce", f"{dtype}:{layout}", [operand], axis=-1, keepdims=True)
        operand = descriptor(source, dtype)
        record("ldexp", "reduce", f"explicit:{dtype}", [operand], axis=0, dtype="f4", initial=2)

    source = descriptor([[2, 1, 0, 2], [3, 0, 1, 2]], "i4")
    output = descriptor([42, 43], "i1", "reversed")
    mask = descriptor([True, False, False, True], "?")
    record("ldexp", "reduce", "int8-output-mask", [source, output, mask], axis=1, out=True, mask=True, initial=2)
    record("ldexp", "reduce", "mask-no-initial", [source, mask], axis=1, mask=True)
    record("ldexp", "reduce", "empty-no-identity", [descriptor([], "i4")])
    record("ldexp", "reduce", "empty-seeded", [descriptor([], "i4")], initial=2)
    record("ldexp", "reduce", "scalar", [descriptor(3, "i4")])
    record("ldexp", "reduce", "axis-tuple-empty", [source], axis=())
    record("ldexp", "reduce", "non-reorderable", [source], axis=(0, 1))

    for dtype, exponent in product(dtypes[:14], ("i4", "i8", "u8", "f4")):
        target = np.array([[2, 1, 3], [1, 4, 2]], dtype=dtype)
        exp = descriptor([2, 1, 2], exponent)
        for layout, operand in surface.kinds_of(target, ["c", "f", "strided_neg"]):
            update(np.ldexp, f"{dtype}:{exponent}:{layout}", operand, {"tuple": [":", [0, 0, -1]]}, exp)
        outer(f"{dtype}:{exponent}", [descriptor(target, dtype, "f"), exp])
    update(np.ldexp, "alias", descriptor([2, 1, 3, 2], "i4"), [2, 0, 0, -1], None, overlap=True)
    for dtype, grow, shrink in (("f2", 16, -25), ("f4", 128, -150), ("f8", 1024, -1075)):
        for exponent in (grow, shrink, 1 << 40, -(1 << 40)):
            source = descriptor([1, 2], dtype)
            exp = descriptor([exponent, 0], "i8")
            update(np.ldexp, f"{dtype}:status:{exponent}", source, [0, 1], exp, raise_errors=True)
            outer(f"{dtype}:status:{exponent}", [source, exp], raise_errors=True)
            record("ldexp", "reduce", f"{dtype}:status:{exponent}", [exp], dtype=dtype, initial=1, err="raise")

    source = descriptor([1, 2], "f4")
    exp = descriptor([128, 0], "i4")
    output = descriptor(np.full((2, 2), 42), "f4", "f")
    mask = descriptor([False, True], "?")
    outer("masked-overflow-output", [source, exp, output, mask], out=True, mask=True, raise_errors=True)
    for exponent, target in ((16, "f2"), (-25, "f2"), (128, "f4")):
        outer(f"narrow-output:{target}:{exponent}", [descriptor([1, 2], "f8"), descriptor(exponent, "i4"),
              descriptor([0, 0], target)], out=True, raise_errors=True)
    for exponent, loop, target in ((127, "f4", "f2"), (-149, "f4", "f2"), (1022, "f8", "i4")):
        record("ldexp", "reduce", f"narrow-output:{target}:{exponent}",
               [descriptor([exponent, 0], "i4"), descriptor(0, target)], dtype=loop, out=True, initial=1, err="raise")
    for integer, dtype, bits in (("u2", "f2", 0x7c01), ("u4", "f4", 0x7f800001), ("u8", "f8", 0x7ff0000000000001)):
        mantissa = descriptor(np.array([bits], integer).view(dtype), dtype)
        exponent = descriptor([1], "i4")
        outer(f"{dtype}:signaling-nan", [mantissa, exponent], raise_errors=True)
        update(np.ldexp, f"{dtype}:signaling-nan", mantissa, [0], exponent, raise_errors=True)


if __name__ == "__main__":
    generate()
    surface.write_jsonl(os.path.join(surface.CORPUS, "ldexp_protocol.jsonl"), surface.CASES)
