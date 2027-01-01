"""Direct NumPy 2.5.4 buffer export contracts."""

import json
import os
import tempfile
import warnings

import numpy as np
from numpy.ma import mrecords

from gen_surface_oracle import CASES, CORPUS, emit, write_jsonl

SIMPLE, WRITABLE, FORMAT, ND, STRIDES = 0, 1, 4, 8, 0x18
C, F, ANY, FULL_RO, FULL = 0x38, 0x58, 0x98, 0x11c, 0x11d
SCALARS = ("bool", "byte", "cdouble", "csingle", "datetime64", "double", "half",
           "intc", "long", "longlong", "short", "single", "str_", "timedelta64",
           "ubyte", "uintc", "ulong", "ulonglong", "ushort", "void")


def array_variant(variant):
    if variant == "bytes":
        return np.arange(24, dtype=np.uint8)
    if variant == "empty_vector":
        return np.zeros(0, dtype=np.uint8)
    if variant == "misaligned":
        return np.ndarray((2,), dtype=np.int16, buffer=bytearray(range(8)), offset=1, strides=(3,))
    if variant == "empty":
        return np.zeros((2, 0, 3), dtype=np.int16, order="F")
    if variant == "ordinary_scalar":
        return np.array(5, dtype=np.int16)
    if variant == "swapped":
        return np.array([1, -2, 300], dtype=">i2")[::-1]
    if variant == "string":
        return np.array(["é", "qr"], dtype=">U2")
    if variant == "complex":
        return np.array([1 + 2j, 3 - 4j], dtype=np.complex64)
    if variant == "temporal":
        return np.arange(3, dtype="timedelta64[D]")
    if variant == "datetime":
        return np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    if variant == "vstring":
        return np.array(["0123456789abcdefghijkl", "sample"], dtype=np.dtypes.StringDType())
    if variant == "overlap":
        return np.zeros(2, dtype={"names": ["a", "b"], "formats": ["i2", "i2"], "offsets": [0, 1]})
    if variant == "nested":
        return np.zeros(2, dtype=[("nested", [("q", ">i2"), ("r", "i1")]), ("vector", ("f4", (2, 3)))])
    if variant == "bad-field-name":
        return np.zeros(2, dtype=[("x:y", "i2")])
    array = np.arange(6, dtype=np.int16).reshape(2, 3)
    if variant == "fortran":
        return array.T
    if variant == "reversed":
        return array[:, ::-1]
    if variant == "readonly":
        array.flags.writeable = False
    if variant == "broadcast":
        return np.broadcast_to(array[:1], array.shape)
    return array


def export_source(owner, variant, path):
    if owner in SCALARS:
        cls = getattr(np, owner)
        value = {
            "str_": "éQ", "void": b"\x01\x02\xfe", "datetime64": "2024-01-01", "timedelta64": 3,
            "csingle": 1 + 2j, "cdouble": 1 + 2j,
        }.get(owner, 1)
        return cls(value)
    if owner == "memmap":
        return np.memmap(path, dtype=np.int16, mode="r" if variant == "readonly" else "r+",
                         shape=(2, 3))
    if owner == "char.chararray":
        return np.array([b"ac", b"xy"], dtype="S2").view(np.char.chararray)
    if owner == "matrix":
        return np.asmatrix(array_variant(variant))
    if owner in ("recarray", "record", "ma.mrecords.MaskedRecords"):
        fields = [np.array([7, 8], dtype=np.int16), np.array([3, 9], dtype=np.int16)]
        if owner == "ma.mrecords.MaskedRecords":
            return mrecords.fromarrays([np.ma.array(fields[0], mask=[True, False]), fields[1]], names="x,y")
        records = np.rec.fromarrays(fields, names="x,y")
        return records[1] if owner == "record" else records
    if owner == "ma.MaskedArray":
        array = array_variant(variant)
        return np.ma.array(array, mask=array % 2 == 0)
    return array_variant(variant)


def join(values):
    return ",".join(str(x) for x in values)


def buffer_snapshot(view, source, owner):
    itemsize, length = view.itemsize, view.nbytes
    c, f = view.tobytes("C").hex(), view.tobytes("F").hex()
    if owner in ("long", "ulong"):
        expected = int(source).to_bytes(source.dtype.itemsize, byteorder="little").hex()
        itemsize, length = int(itemsize == source.dtype.itemsize), int(length == source.dtype.itemsize)
        c, f = int(c == expected), int(f == expected)
    return (f"{view.format}|{view.ndim}|{join(view.shape)}|{join(view.strides)}|{itemsize}|{length}|"
            f"{int(view.readonly)}|{int(view.c_contiguous)}|{int(view.f_contiguous)}|{int(view.obj is source)}|"
            f"{c}|{f}")


def run(owner, variant, flags, phase):
    with tempfile.TemporaryDirectory() as temp:
        path = os.path.join(temp, "sample.bin")
        if owner == "memmap":
            np.arange(6, dtype=np.int16).tofile(path)
        source = export_source(owner, variant, path)
        try:
            with (source.data if phase != "buffer" else source.__buffer__(flags)) as view:
                if phase == "snapshot":
                    source.shape = (6,)
                    return buffer_snapshot(view, source, owner)
                if phase == "release":
                    view.release()
                    view.release()
                    return view.format
                if phase == "length":
                    return str(len(view))
                return buffer_snapshot(view, source, owner)
        finally:
            if owner == "memmap":
                source._mmap.close()


def add(owner, variant, flags, phase="buffer"):
    api = owner + (".__buffer__" if phase == "buffer" else ".data")
    emit("buffer_exports", "buffer_export", f"{owner}:{variant}:{phase}:{flags}", [], {
        "api": api, "owner": owner, "variant": variant, "flags": flags, "phase": phase,
    }, "text", lambda _: run(owner, variant, flags, phase))


def view_operation(variant, operation, argument, target_shape, release):
    source = array_variant(variant)
    with source.data as parent:
        if operation == "partial-index":
            return str(parent[1])
        if operation == "tolist":
            return json.dumps(parent.tolist(), separators=(",", ":"))
        if operation == "iterate":
            return json.dumps(list(iter(parent)), separators=(",", ":"))
        if operation == "readonly":
            child = parent.toreadonly()
        elif operation == "slice":
            keys = tuple(slice(*[int(x) if x else None for x in token.split(":")])
                         for token in argument.split(","))
            child = parent[keys[0] if len(keys) == 1 else keys]
        else:
            child = parent.cast(argument) if target_shape is None else parent.cast(argument, target_shape)
        with child:
            if release:
                parent.release()
            return buffer_snapshot(child, source, "ndarray")


def add_view_operation(variant, op, argument, target_shape=None, release=False):
    emit("buffer_exports", "buffer_export", f"ndarray:{variant}:{op}:{argument}:{target_shape}:{release}", [], {
        "api": "ndarray.data", "owner": "ndarray", "variant": variant, "phase": "view-op",
        "view_op": op, "argument": argument, "target_shape": target_shape, "release": release,
    }, "text", lambda _: view_operation(variant, op, argument, target_shape, release))


def add_store(dtype, value):
    def run_store(_):
        source = np.zeros(2, dtype=dtype)
        with source.data as view:
            try:
                view[0] = value
                result = "ok"
            except (TypeError, ValueError) as error:
                result = f"{type(error).__name__}: {error}"
            return f"{result}|{view.hex()}"

    emit("buffer_exports", "buffer_export", f"ndarray:store:{dtype}:{value!r}", [], {
        "api": "ndarray.data", "owner": "ndarray", "phase": "store", "dtype": dtype, "value": value,
    }, "text", run_store)


def main():
    for variant in ("dense", "fortran", "reversed", "readonly", "broadcast", "empty", "ordinary_scalar"):
        for flags in (SIMPLE, WRITABLE, FORMAT, ND, STRIDES, C, F, ANY, FULL_RO, FULL):
            add("ndarray", variant, flags)
    for variant in ("swapped", "misaligned", "string", "complex", "temporal", "datetime",
                    "overlap", "nested", "bad-field-name", "vstring"):
        for flags in (FORMAT, FULL_RO) if variant == "vstring" else (SIMPLE, FORMAT, FULL_RO, FULL):
            add("ndarray", variant, flags)
    for flag in (-1, -(2**31) - 1, 2**31):
        add("ndarray", "dense", flag)

    for owner in SCALARS:
        for flags in (SIMPLE, WRITABLE, FORMAT, FULL_RO):
            add(owner, "scalar", flags)

    for owner in ("char.chararray", "matrix", "memmap", "recarray", "record", "ma.MaskedArray",
                  "ma.mrecords.MaskedRecords"):
        for variant in ("dense", "readonly") if owner in ("matrix", "memmap") else ("dense",):
            for flags in (SIMPLE, WRITABLE, FULL_RO):
                add(owner, variant, flags)

    for variant in ("fortran", "reversed", "readonly", "empty", "ordinary_scalar", "swapped", "complex",
                    "datetime", "temporal", "nested", "vstring"):
        add("ndarray", variant, 0, "data")
    add("ndarray", "dense", 0, "snapshot")
    add("ndarray", "dense", 0, "release")
    add("ndarray", "ordinary_scalar", 0, "length")

    for variant in ("dense", "fortran", "reversed", "swapped", "readonly", "empty", "empty_vector", "bytes"):
        for selection in ("::-1", "1:2:3", "3:1"):
            add_view_operation(variant, "slice", selection, release=True)
    for variant, selection in (("dense", "::0"), ("dense", ":,:"), ("ordinary_scalar", ":")):
        add_view_operation(variant, "slice", selection)
    add_view_operation("dense", "partial-index", None)

    for variant in ("dense", "fortran", "reversed", "broadcast", "empty", "ordinary_scalar",
                    "empty_vector", "bytes", "misaligned", "swapped", "complex"):
        add_view_operation(variant, "tolist", None)
    for variant in ("dense", "ordinary_scalar", "empty_vector", "bytes", "misaligned", "swapped", "complex"):
        add_view_operation(variant, "iterate", None)
    for variant in ("reversed", "fortran", "readonly", "empty", "ordinary_scalar", "swapped"):
        add_view_operation(variant, "readonly", None, release=True)

    for fmt in ("B", "@b", "c", "@h", "l", "q", "e", "d", "P", "n", "N", "g", "=h", "", None):
        add_view_operation("bytes", "cast", fmt, release=True)
    for variant, fmt, target in (("dense", "B", None), ("dense", "H", None),
                                 ("dense", "B", [3, 4]), ("readonly", "B", None),
                                 ("fortran", "B", None), ("reversed", "B", None),
                                 ("ordinary_scalar", "B", None), ("empty", "h", None),
                                 ("empty_vector", "h", None), ("empty_vector", "h", [1]),
                                 ("bytes", "H", [2, 6]), ("bytes", "H", [2, 7]),
                                 ("bytes", "H", []), ("bytes", "B", [0]), ("bytes", "B", [-1]),
                                 ("bytes", "B", [2**62, 2**62]), ("bytes", "B", [1] * 65),
                                 ("swapped", "B", None)):
        add_view_operation(variant, "cast", fmt, target, release=True)
    for dtype, value in (("int8", 128), ("int8", -128), ("uint8", -1), ("uint8", 255), ("int16", 32768),
                         ("int32", 1.25), ("int32", "3"), ("int32", None), ("uint64", 2**64 - 1),
                         ("int64", 2**64 - 1), ("float16", 65519), ("float16", 65520), ("float32", 1e40),
                         ("float32", "3"), ("bool", "x"), ("bool", None), ("bool", 0)):
        add_store(dtype, value)
    write_jsonl(os.path.join(CORPUS, "buffer_exports.jsonl"), CASES)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        main()
