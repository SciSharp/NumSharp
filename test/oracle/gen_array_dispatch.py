"""Pinned direct calls of ndarray.__array_ufunc__ and ndarray.__array_function__."""

import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.format import dtype_to_descr
from numpy.ma import mrecords

import gen_surface_oracle as surface


def describe(value):
    if value is NotImplemented:
        return "NotImplemented"
    if isinstance(value, np.ma.MaskedArray):
        mask = np.ma.getmask(value)
        mask_bytes = "-" if mask is np.ma.nomask else mask.tobytes().hex().upper()
        return f"{type(value).__name__}:{describe(value.data)}:{mask_bytes}"
    if isinstance(value, tuple):
        return "/".join(map(describe, value))
    array = np.asarray(value)
    return f"{type(value).__name__}:{dtype_to_descr(array.dtype)!r}:{','.join(map(str, array.shape))}:{array.tobytes().hex().upper()}"


def receivers(path):
    mapped = np.memmap(Path(path) / "dispatch.bin", dtype="i4", mode="w+", shape=(3,))
    mapped[:] = [1, 2, 3]
    return {
        "ndarray": np.array([1, 2, 3], dtype="i4"),
        "matrix": np.matrix([[1, 2, 3]], dtype="i4"),
        "char.chararray": np.char.asarray(["a", "b", "c"]),
        "recarray": np.rec.fromrecords([(1, 2), (3, 4)], names="i,j", formats="i4,i4"),
        "memmap": mapped,
        "ma.MaskedArray": np.ma.array([1, 2, 3], mask=[False, True, False], dtype="i4"),
        "ma.mrecords.MaskedRecords": mrecords.fromrecords([(1, 2), (3, 4)], names="i,j", formats="i4,i4"),
    }


def run(receiver, method, scenario, samples):
    x = samples[receiver]
    a = samples["ndarray"]
    if method == "__array_function__":
        if scenario == "incompatible-types":
            return describe(x.__array_function__(np.copy, (str, type(x)), (x,), {}))
        return describe(x.__array_function__(np.copy, (type(x),), (x,), {"subok": scenario == "subclass"}))
    if scenario == "plain-input":
        return describe(x.__array_ufunc__(np.add, "__call__", a, a))
    if scenario == "not-implemented":
        class Declining(np.ndarray):
            def __array_ufunc__(self, *args, **kwargs):
                return NotImplemented

        return describe(x.__array_ufunc__(np.add, "__call__", a.view(Declining), a))
    if scenario == "reduction":
        return describe(x.__array_ufunc__(np.add, "reduce", x, axis=-1, keepdims=True))
    if scenario == "masked-outer":
        return describe(x.__array_ufunc__(np.add, "outer", x, a))
    if scenario == "subok-false":
        return describe(x.__array_ufunc__(np.add, "__call__", x, x, subok=False))
    if scenario == "outer-subok-false":
        return describe(x.__array_ufunc__(np.add, "outer", x, a, subok=False))
    if scenario == "numeric-record":
        value = x.__eq__(x.data)
        return describe(value.__array_ufunc__(np.add, "__call__", value, value))
    operation = np.add if receiver == "char.chararray" else np.negative
    operands = (x, x) if operation is np.add else (x,)
    return describe(x.__array_ufunc__(operation, "__call__", *operands))


if __name__ == "__main__":
    if np.__version__ != "2.5.4":
        raise RuntimeError(f"NumPy 2.5.4 is required, found {np.__version__}")
    with TemporaryDirectory() as path, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        samples = receivers(path)
        try:
            for receiver in samples:
                for method, scenarios in (
                    ("__array_function__", ("plain", "subclass", "incompatible-types")),
                    ("__array_ufunc__", ("plain-input", "receiver-input", "not-implemented")),
                ):
                    for scenario in scenarios:
                        parameters = {"api": f"{receiver}.{method}", "owner": receiver, "method": method, "scenario": scenario}
                        surface.emit("array_dispatch", "array_dispatch", scenario, [], parameters, "text",
                                     lambda _: run(receiver, method, scenario, samples))
            for receiver in ("ndarray", "matrix", "memmap", "ma.MaskedArray"):
                method, scenario = "__array_ufunc__", "reduction"
                parameters = {"api": f"{receiver}.{method}", "owner": receiver, "method": method, "scenario": scenario}
                surface.emit("array_dispatch", "array_dispatch", scenario, [], parameters, "text",
                             lambda _: run(receiver, method, scenario, samples))
            receiver, method, scenario = "ma.MaskedArray", "__array_ufunc__", "masked-outer"
            parameters = {"api": f"{receiver}.{method}", "owner": receiver, "method": method, "scenario": scenario}
            surface.emit("array_dispatch", "array_dispatch", scenario, [], parameters, "text",
                         lambda _: run(receiver, method, scenario, samples))
            for receiver, scenario in (("matrix", "subok-false"), ("matrix", "outer-subok-false"), ("ma.MaskedArray", "subok-false"),
                                       ("ma.mrecords.MaskedRecords", "numeric-record")):
                parameters = {"api": f"{receiver}.{method}", "owner": receiver, "method": method, "scenario": scenario}
                surface.emit("array_dispatch", "array_dispatch", scenario, [], parameters, "text",
                             lambda _: run(receiver, method, scenario, samples))
        finally:
            samples["memmap"]._mmap.close()
    output = Path(surface.CORPUS) / "array_dispatch.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in surface.CASES:
            stream.write(json.dumps(entry, separators=(",", ":")) + "\n")
    print(f"{len(surface.CASES)} cases written to {output}")
