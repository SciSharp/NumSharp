"""Pinned NumPy behavior for DLPack dtype registration and CPU tensor exchange."""

from pathlib import Path

import numpy as np
from numpy._core._multiarray_umath import _dlpack_registry_replace

import gen_surface_oracle as surface


def apply(mode, code, bits, dtype):
    reg = np.dtypes.register_dlpack_dtype
    if mode == "null-key":
        return repr(reg(None, dtype))
    if mode == "short-key":
        return repr(reg((code,), dtype))
    if mode == "float-key":
        return repr(reg((float(code), bits), dtype))
    if mode == "numpy-scalar-key":
        return repr(reg((np.int16(code), np.uint8(bits)), dtype))
    if mode == "numpy-0d-key":
        return repr(reg((np.array(code, dtype="int16"), np.array(bits, dtype="uint8")), dtype))
    if mode == "numpy-bool-key":
        return repr(reg((np.bool_(True), bits), dtype))
    if mode == "numpy-vector-key":
        return repr(reg((np.array([code], dtype="int16"), bits), dtype))
    if mode == "str-dtype":
        return repr(reg((code, bits), dtype))
    outcome = reg((code, bits), dtype)
    if mode == "register-twice":
        return repr(reg([code, bits], dtype))
    if mode == "dtype-conflict":
        return repr(reg((code - 1, bits), dtype))
    if mode == "import-conflict":
        return repr(reg((code, bits), np.dtype(dtype.str)))
    if mode in ("borrow", "copy"):
        raw = np.arange(dtype.itemsize * 3, dtype=np.uint8)
        source = raw.view(dtype)[::-1]
        result = np.from_dlpack(source, copy=mode == "copy")
        return (f"{result.dtype.str}|{result.strides[0]}|{result.flags.writeable}|"
                f"{np.shares_memory(source, result)}|{result.tobytes().hex().upper()}")
    return repr(outcome)


def capture(label, mode, code, bits, dtype):
    previous = _dlpack_registry_replace({}, {})
    try:
        arg = dtype if mode == "str-dtype" else np.dtype(dtype)
        surface.emit("dlpack_registration", "dtypes.register_dlpack_dtype", label, [],
                     dict(mode=mode, code=code, bits=bits, dtype=dtype), "text",
                     lambda _: apply(mode, code, bits, arg))
    finally:
        _dlpack_registry_replace(*previous)


if __name__ == "__main__":
    if np.__version__ != "2.5.4":
        raise SystemExit("DLPack fixture generation requires NumPy 2.5.4")
    for label, mode, code, bits, dtype in [
        ("negative-code", "register", -1, 24, "S3"),
        ("code-too-wide", "register", 256, 24, "S3"),
        ("bits-mismatch", "register", 255, 23, "S3"),
        ("bits-too-wide", "register", 255, 256, "V32"),
        ("null-key", "null-key", 255, 24, "S3"),
        ("short-key", "short-key", 255, 24, "S3"),
        ("float-key", "float-key", 255, 24, "S3"),
        ("numpy-scalar-key", "numpy-scalar-key", 255, 24, "S3"),
        ("numpy-0d-key", "numpy-0d-key", 255, 24, "S3"),
        ("numpy-bool-key", "numpy-bool-key", 255, 24, "S3"),
        ("numpy-vector-key", "numpy-vector-key", 255, 24, "S3"),
        ("str-dtype", "str-dtype", 255, 24, "S3"),
        ("idempotent-sequence", "register-twice", 255, 24, "S3"),
        ("export-dtype-conflict", "dtype-conflict", 255, 24, "S3"),
        ("equal-import-conflict", "import-conflict", 255, 24, "S3"),
        ("borrow-bytes", "borrow", 255, 24, "S3"),
        ("borrow-date", "borrow", 250, 64, "M8[D]"),
        ("borrow-duration", "borrow", 251, 64, "m8[ms]"),
        ("copy-duration", "copy", 251, 64, "m8[ms]"),
        ("builtin-priority", "borrow", 1, 32, "S4"),
    ]:
        capture(label, mode, code, bits, dtype)
    surface.write_jsonl(str(Path(surface.CORPUS) / "dlpack_registration.jsonl"), surface.CASES)
