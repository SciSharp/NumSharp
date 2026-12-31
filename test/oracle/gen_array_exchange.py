"""NumPy 2.5.4 array namespace, buffer protocol snapshots and record metadata."""

import ctypes
from pathlib import Path
import warnings

import numpy as np
from numpy.ma import mrecords
from numpy.lib.format import dtype_to_descr

import gen_surface_oracle as surface
from gen_array_lifecycle import OWNERS, emit, source


MASKED_RECORDS = "ma.mrecords.MaskedRecords"


class ArrayStruct(ctypes.Structure):
    _fields_ = [
        ("two", ctypes.c_int), ("nd", ctypes.c_int), ("typekind", ctypes.c_char),
        ("itemsize", ctypes.c_int), ("flags", ctypes.c_int),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)), ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("data", ctypes.c_void_p), ("descr", ctypes.c_void_p),
    ]


capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
capsule_pointer.argtypes = (ctypes.py_object, ctypes.c_char_p)
capsule_pointer.restype = ctypes.c_void_p


def plain_records():
    return np.rec.fromarrays([[7, 8], [3, 9]], dtype=[("x", "i2"), ("y", "i4")])


def masked_records():
    a = np.ma.array([7, 8], dtype="i2", mask=[True, False])
    b = np.ma.array([3, 9], dtype="i4", mask=[True, True])
    return mrecords.fromarrays([a, b], names="x,y")


def exchange_source(owner, path, variant):
    if owner == MASKED_RECORDS:
        return masked_records()
    if variant == "packed":
        dtype = np.dtype({"names": ["id", "vec"], "formats": [">i2", ("f4", (3,))],
                          "offsets": [1, 4], "itemsize": 18})
        return np.zeros(2, dtype=dtype).view(np.recarray)
    if variant == "overlap":
        dtype = np.dtype({"names": ["a", "b"], "formats": ["i4", "i2"], "offsets": [0, 2]})
        return np.zeros(2, dtype=dtype).view(np.recarray)
    if variant == "packed-field":
        return plain_records()["y"]
    if variant == "empty":
        return np.empty((0, 4), dtype="f8")
    if variant == "broadcast":
        return np.broadcast_to(np.array([2, 3], dtype="i2"), (4, 2))
    if variant == "temporal":
        return np.empty(2, dtype="m8[3D]")
    if variant == "endian":
        return np.zeros(2, dtype=[("swapped", ">i4")])["swapped"]
    if variant == "vstring":
        return np.array(["abc", ""], dtype=np.dtypes.StringDType())
    return source(owner, path, variant == "scalar")


def describe_exchange(owner, member, p, path):
    root = exchange_source(owner, path, p.get("variant"))
    try:
        a = root[::-1] if p.get("reverse") else root
        if member == "__array_namespace__":
            version = p.get("version")
            namespace = a.__array_namespace__(api_version=version)
            return namespace.__name__
        d = a.__array_interface__
        address = d["data"][0]
        if member == "__array_interface__":
            strides = list(d["strides"]) if d["strides"] is not None else None
            return f"{d['version']}:{d['typestr']}:{d['descr']!r}:{list(d['shape'])!r}:{strides!r}:{d['data'][1]}"
        capsule = a.__array_struct__
        c = ArrayStruct.from_address(capsule_pointer(capsule, None))
        shape = c.shape[:c.nd] if c.shape else None
        strides = c.strides[:c.nd] if c.strides else None
        descr = ctypes.cast(c.descr, ctypes.py_object).value if c.descr else None
        return f"{c.two}:{c.nd}:{c.typekind.decode()}:{c.itemsize}:{c.flags}:{shape!r}:{strides!r}:{descr!r}:{c.data == address}"
    finally:
        if isinstance(root, np.memmap):
            root._mmap.close()


def array_text(a):
    return f"{dtype_to_descr(a.dtype)!r}:{list(a.shape)!r}:{list(a.strides)!r}:{a.tobytes().hex()}"


def describe_record(owner, member, p, path):
    if owner == "record":
        value = plain_records()[p.get("index", 1)]
    else:
        value = masked_records()
        if p.get("reverse"):
            value = value[::-1]
        if p.get("hard"):
            value.harden_mask()
        if p.get("recordmask_layout") is not None:
            value = mrecords.MaskedRecords(tuple(p["recordmask_layout"]), dtype=[("x", "i2", (2,)), ("y", "i4")])
    attr = getattr(value, member)
    if member == "base":
        return str(attr is not None and np.shares_memory(value, attr))
    if member == "baseclass":
        return attr.__name__
    if member in ("data", "real", "imag"):
        if isinstance(attr, memoryview):
            return f"buffer:{list(attr.shape)!r}:{list(attr.strides)!r}:{attr.readonly}:{attr.tobytes().hex()}"
        name = type(attr).__name__
        parts = array_text(attr.data) + "/" + array_text(attr.mask) if isinstance(attr, mrecords.MaskedRecords) else array_text(attr)
        return f"{name}:{attr is value}:{np.shares_memory(attr, value)}:{parts}"
    if member in ("recordmask", "mask"):
        return array_text(attr)
    if member == "flags":
        return str(attr.num)
    if member == "dtype":
        return repr(dtype_to_descr(attr))
    if member in ("shape", "strides"):
        return repr(list(attr))
    return str(attr)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for owner in (*OWNERS, MASKED_RECORDS):
            for version in (None, "2021.12", "2022.12", "2023.12", "2024.12", "2025.12", 7, True, []):
                emit("array_exchange", owner, "__array_namespace__", repr(version), describe_exchange, version=version)
            for member in ("__array_interface__", "__array_struct__"):
                emit("array_exchange", owner, member, "normal", describe_exchange)
                emit("array_exchange", owner, member, "reversed", describe_exchange, reverse=True)
        for member in ("__array_interface__", "__array_struct__"):
            for variant in ("scalar", "empty", "broadcast", "packed-field", "temporal", "endian", "vstring"):
                emit("array_exchange", "ndarray", member, variant, describe_exchange, variant=variant)
            for variant in ("packed", "overlap"):
                emit("array_exchange", "recarray", member, variant, describe_exchange, variant=variant)
    surface.write_jsonl(str(Path(surface.CORPUS) / "array_exchange.jsonl"), surface.CASES)

    surface.CASES.clear()
    for member in "base data device dtype flags imag itemsize nbytes ndim real shape size strides".split():
        for index in (0, 1):
            emit("record_metadata", "record", member, f"row-{index}", describe_record, index=index)
    for member in "base baseclass data device dtype flags hardmask imag itemsize mask nbytes ndim real recordmask shape sharedmask size strides".split():
        emit("record_metadata", MASKED_RECORDS, member, "normal", describe_record)
        emit("record_metadata", MASKED_RECORDS, member, "reversed", describe_record, reverse=True, hard=True)
    for shape in [(), (0,), (0, 2), (2, 0), (2, 3)]:
        emit("record_metadata", MASKED_RECORDS, "recordmask", repr(shape), describe_record, recordmask_layout=shape)
    surface.write_jsonl(str(Path(surface.CORPUS) / "record_metadata.jsonl"), surface.CASES)
