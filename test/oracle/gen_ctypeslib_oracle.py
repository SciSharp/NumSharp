"""Pinned NumPy contracts for native ctypeslib buffer and library operations."""

import _ctypes
import ctypes as c
from pathlib import Path

import numpy as np

import gen_surface_oracle as surface


def array_text(mode):
    native = (c.c_int16 * 4)(3, 6, 9, 12)
    pointer = c.cast(native, c.POINTER(c.c_int16))
    if mode == "managed":
        array = np.ctypeslib.as_array(native, (2, 2))
    elif mode == "nested":
        matrix = ((c.c_int16 * 2) * 2)((3, 6), (9, 12))
        array = np.ctypeslib.as_array(matrix)
    elif mode == "null":
        array = np.ctypeslib.as_array(c.POINTER(c.c_int16)(), (1,))
    else:
        shapes = {"pointer": (2, 2), "scalar": (), "empty": (0, 2), "negative": (-1,)}
        array = np.ctypeslib.as_array(pointer, shapes.get(mode))
    shape = ",".join(map(str, array.shape))
    values = ",".join(map(str, array.ravel()))
    return f"{array.dtype.str}|{shape}|{values}|{array.flags.writeable}|{array.flags.owndata}"


def lease_text(mode):
    source = np.arange(6, dtype=np.int16).reshape(2, 3)
    if mode == "transpose":
        source = source.T
    elif mode == "reverse":
        source = source[::-1]
    elif mode == "complex":
        source = np.zeros(2, dtype=np.complex64)
    elif mode == "bytes":
        source = np.zeros(2, dtype="S3")
    elif mode == "readonly":
        source.flags.writeable = False
    lease = np.ctypeslib.as_ctypes(source)
    shape = ",".join(map(str, source.shape))
    lease[1][2] = 99
    return f"{source.dtype.str}|{shape}|{source.ravel()[5]}|{source.flags.writeable}"


def load_text(mode):
    path = Path(_ctypes.__file__)
    anchor = path.parent / "loader.py" if mode == "file-anchor" else path.parent
    names = {"missing": "numsharp_ctypes_no_library", "missing-extension": "numsharp_ctypes_no_library.bin"}
    library = np.ctypeslib.load_library(names.get(mode, path.name), anchor)
    return str(callable(library.PyInit__ctypes))


if __name__ == "__main__":
    if np.__version__ != "2.5.4":
        raise SystemExit("ctypeslib fixture generation requires NumPy 2.5.4")
    for op, fn, modes in [
        ("as_array", array_text, ("managed", "nested", "pointer", "null", "scalar", "empty", "negative", "missing")),
        ("as_ctypes", lease_text, ("success", "readonly", "reverse", "transpose", "complex", "bytes")),
        ("load_library", load_text, ("directory", "file-anchor", "missing", "missing-extension")),
    ]:
        for mode in modes:
            surface.emit("ctypeslib", "ctypeslib." + op, mode, [], {"mode": mode}, "text", lambda _: fn(mode))
    surface.write_jsonl(str(Path(surface.CORPUS) / "ctypeslib.jsonl"), surface.CASES)
