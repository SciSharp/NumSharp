#!/usr/bin/env python3
"""Generate the datetime64 and timedelta64 ufunc reduction contracts with pinned NumPy."""

import os

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, kinds_of, operand, write_jsonl


EXTREMA = (np.maximum, np.minimum, np.fmax, np.fmin)
NAT = -(1 << 63)


def case(ufunc, method, label, source, *, output=None, mask=None, **params):
    descs = [source]
    if output is not None:
        descs.append(output)
        params["out"] = True
    if mask is not None:
        descs.append(mask)
        params["mask"] = True

    def run(operands):
        kwargs = dict(params)
        indices = kwargs.pop("indices", None)
        if kwargs.pop("out", False):
            kwargs["out"] = operands[1]
        if kwargs.pop("mask", False):
            kwargs["where"] = operands[-1]
        args = (operands[0], indices) if method == "reduceat" else (operands[0],)
        return getattr(ufunc, method)(*args, **kwargs)

    emit("temporal_reductions", f"ufunc.{ufunc.__name__}.{method}", label, descs, params, "array", run)


def describe(a, layout="c"):
    return operand(a, layout)[1]


def generate():
    counts = np.arange(24, dtype="int64").reshape(2, 3, 4) % 17 - 8
    counts[0, 0, 1] = NAT
    counts[1, 1] = NAT
    mask = describe(np.array([True, False, True, True]))
    bounds = [0, 2, 2, 1]

    for dtype in ("M8[M]", "M8[2D]", "M8[15m]", "m8[Y]", "m8[3h]", "m8[ns]", "M8", "m8"):
        data = counts.view(dtype)
        ops = EXTREMA if data.dtype.kind == "M" else (*EXTREMA, np.add)
        for layout, desc in kinds_of(data, ("c", "f", "permuted", "strided_neg", "bcast_offset")):
            for op in ops:
                label = f"{dtype}:{layout}"
                case(op, "reduce", label, desc, axis=(0, -1), keepdims=True)
                case(op, "accumulate", label, desc, axis=(-1,))
                case(op, "reduceat", label, desc, axis=-1, indices=bounds)

        source = describe(data)
        empty = describe(np.empty((2, 0), dtype=dtype))
        scalar = describe(data[0, 0, 0].astype(dtype))
        for op in ops:
            case(op, "reduce", f"{dtype}:empty", empty, axis=-1)
            case(op, "reduce", f"{dtype}:scalar", scalar, axis=-1)
            case(op, "reduce", f"{dtype}:where", source, axis=-1, mask=mask)
            case(op, "reduce", f"{dtype}:where_initial", source, axis=-1, initial=NAT, mask=mask)
            case(op, "reduce", f"{dtype}:identity_free", source, axis=(), initial=None)
            case(op, "accumulate", f"{dtype}:empty", empty, axis=-1)
            case(op, "reduceat", f"{dtype}:empty", empty, axis=-1, indices=[])
            case(op, "reduceat", f"{dtype}:bounds", source, axis=-1, indices=[-1])

    for kind in ("M", "m"):
        data = np.array([[1, 5, -2], [8, NAT, -7]], dtype="int64").view(f"{kind}8[3h]")
        source = describe(data)
        for op in (*EXTREMA, np.add):
            for method in ("reduce", "accumulate", "reduceat"):
                shape = {"reduce": (2,), "accumulate": (2, 3), "reduceat": (2, 2)}[method]
                kw = {"axis": -1, **({"indices": [0, 2]} if method == "reduceat" else {})}
                case(op, method, f"{kind}:general_dtype", source, dtype=kind, **kw)
                case(op, method, f"{kind}:specific_dtype", source, dtype=f"{kind}8[h]", **kw)
                case(op, method, f"{kind}:numeric_dtype", source, dtype="int16", **kw)
                if op in EXTREMA:
                    case(op, method, f"{kind}:complex64_dtype", source, dtype="complex64", **kw)
                for out_dtype in (f"{kind}8[D]", f"{kind}8", "m8[2h]", "M8[2h]", "int64"):
                    target = describe(np.zeros(shape, dtype=out_dtype), "strided_offset" if method == "accumulate" else "c")
                    case(op, method, f"{kind}:out:{out_dtype}", source, output=target, **kw)

    for kind in ("M", "m"):
        source = describe(np.array([2, 5], dtype="int64").view(f"{kind}8[D]"))
        for out_dtype in (f"{kind}8[2h]", f"{kind}8"):
            target = describe(np.zeros((), dtype=out_dtype))
            for op in EXTREMA:
                label = f"{kind}:numeric_dtype:out:{out_dtype}"
                case(op, "reduce", label, source, output=target, dtype="int16")
                case(op, "reduce", f"{label}:no_initial", source, output=target, dtype="int16", initial=None)
                case(op, "reduce", f"{label}:zero_initial", source, output=target, dtype="int16", initial=0)

    for dtype in ("int64", "m8"):
        source = describe(np.array([1, 2], dtype="int64").view(dtype))
        target = describe(np.zeros((), dtype="M8"))
        label = f"{dtype}:out:M8:identity"
        case(np.add, "reduce", label, source, output=target)
        case(np.add, "reduce", f"{label}:no_initial", source, output=target, initial=None)
        case(np.add, "reduce", f"{label}:zero_initial", source, output=target, initial=0)

    for source_type, op in (("M8[h]", np.maximum), ("m8[h]", np.maximum), ("m8[h]", np.add)):
        for values in ([2, NAT, 1], []):
            source = describe(np.array(values, dtype="int64").view(source_type))
            for out_dtype in ("M8", "m8"):
                index = [0] if values else []
                label = f"{source_type}:out:{out_dtype}:size{len(values)}"
                case(op, "reduce", label, source, output=describe(np.zeros((), dtype=out_dtype)))
                case(op, "accumulate", label, source, output=describe(np.zeros(len(values), dtype=out_dtype)))
                case(op, "reduceat", label, source, output=describe(np.zeros(len(index), dtype=out_dtype)), indices=index)

    for values in ((np.iinfo("int64").max, 1, 0), (NAT + 1, -1, 0)):
        desc = describe(np.array(values, dtype="int64").view("m8[D]"))
        case(np.add, "reduce", "overflow", desc)
        case(np.add, "accumulate", "overflow", desc)
        case(np.add, "reduceat", "overflow", desc, indices=[0])


if __name__ == "__main__":
    generate()
    write_jsonl(os.path.join(CORPUS, "temporal_reductions.jsonl"), CASES)
