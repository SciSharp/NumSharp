"""
gen_npy_oracle.py — emit a committed, bytes-exact NumPy 2.5.4 (the pin) oracle for the .npy/.npz format.

NumPy is the oracle. This script writes REAL `np.save` / `np.savez` / `np.savez_compressed`
output into a single zip; the C# harness (`test/NumSharp.Tests/IO/NpyOracleTests.cs`)
replays it with NO Python at test time or in CI.

Output: test/NumSharp.Tests/IO/corpus/npy_oracle.zip
  manifest.json          the case list (schema below)
  cases/<name>.npy|.npz  the exact bytes NumPy produced

Each case asserts up to three independent things:

  read   — NumSharp loads the file; dtype + shape + raw C-order buffer must equal `ns_bytes`.
           `ns_bytes` is the array's LOGICAL values in NumSharp's native in-memory form, so
           big-endian files must byte-swap and fortran_order files must transpose to match.
  write  — NumSharp rebuilds the array from `ns_bytes` and saves it; the produced file must be
           BYTE-IDENTICAL to NumPy's. Only set where NumSharp can natively represent the dtype
           and layout (see `write_exact` below).
  error  — NumSharp must throw, and the message must contain `load_error` (verbatim NumPy text).

Case schema:
  {
    "name":          "float64_2d_c",
    "file":          "cases/float64_2d_c.npy",   # entry inside this zip
    "kind":          "npy" | "npz" | "raw",
    "descr":         "<f8",                      # dtype descriptor in the header
    "np_dtype":      "float64",
    "ns_dtype":      "Double",                   # NPTypeCode name NumSharp must load as (null => error case)
    "shape":         [2, 3],
    "fortran_order": false,
    "version":       [1, 0],
    "data_offset":   128,                        # where the data starts (always 64-aligned)
    "ns_bytes":      "<hex>",                    # logical values, native-endian, C-order
    "write_exact":   true,                       # if true, NumSharp's writer must reproduce `file` byte-for-byte
    "load_error":    null,                       # if set, loading MUST throw containing this text
    "note":          "..."                       # why this case exists
  }

NPZ cases carry `entries`: {name -> {ns_dtype, shape, ns_bytes}} instead of a single array.

NEP 55 StringDType cases (section 12; NumPy pickles such an array behind the descr '|O', decision D3):
  "tpickle"      a .npy file: `t_spec` (coerce + na_object), `t_values` (C-order texts, {"na": true} for an NA cell),
                 `t_build` (how NumSharp rebuilds it for the byte-exact write: C / F / strided / reversed), `t_cells`
                 (the memory-order cells np.load(allow_pickle=True) returns), `nopickle_file` (the header-only file
                 write_array leaves with allow_pickle=False) + `nopickle_error`, and `nopickle_load_error`.
  "tpickle_raw"  a bare pickle file (pickle.dumps, protocols 2-5) that np.load unpickles with allow_pickle=True.
  "tnpz"         an archive with a StringDType member: `t_entries`, every member's own .npy bytes (`t_members`) and
                 the error a StringDType member raises without allow_pickle (`t_member_error`).

Regenerate (deterministic; needs the numpy in numpy-version.txt):
    python test/oracle/gen_npy_oracle.py
"""
import io
import json
import os
import pickle
import struct
import sys
import warnings
import zipfile

import numpy as np
from numpy.lib import _format_impl as fmt
import numpy_pin  # noqa: E402  (test/oracle/numpy_pin.py: the one NumPy pin)

np.seterr(all="ignore")
warnings.simplefilter("ignore")  # the 2.0/3.0 "stored array in format X" warnings are expected here

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "NumSharp.Tests", "IO", "corpus", "npy_oracle.zip",
)

# NumPy dtype -> NPTypeCode. The fixed-width strings ('S' / 'U') map to NumSharp's String lane with their
# descriptor in "ns_descr". Char (UTF-16) and Decimal have no NumPy analog: Char is WRITTEN as NumPy's
# 4-byte '<U1' (the "write_only" cases — a '<U1' file reads back as NumPy's U1 string array), and
# Decimal cannot be written at all.
NS_DTYPE = {
    "bool": "Boolean",
    "uint8": "Byte",
    "int8": "SByte",
    "int16": "Int16",
    "uint16": "UInt16",
    "int32": "Int32",
    "uint32": "UInt32",
    "int64": "Int64",
    "uint64": "UInt64",
    "float16": "Half",
    "float32": "Single",
    "float64": "Double",
    "complex128": "Complex",
}

# dtypes NumSharp writes natively, in NumPy's declaration order
NATIVE_DTYPES = list(NS_DTYPE.keys())

CASES = []


def _ns_bytes(arr):
    """The logical values as NumSharp holds them in memory: native-endian, C-order.

    This is what `read` compares against, so it must be independent of how the file stored
    them (byte order / fortran_order / striding). A string array's bytes are its raw elements
    (UCS-4 code points for 'U', NUL padding included), never its Python-level values: NumPy's
    getitem strips trailing NULs, so an element holding U+0000 would read back as ''.
    """
    if arr.dtype.kind == "V":
        return arr.tobytes("C").hex()
    native = arr.dtype.newbyteorder("=")
    if native == np.dtype("complex64"):
        native = np.dtype("complex128")  # NumSharp widens c8 -> System.Numerics.Complex
    return np.ascontiguousarray(arr.astype(native)).tobytes("C").hex()


def _char_bytes(arr):
    """A '<U1' array's code points as NumSharp's Char holds them: one 2-byte UTF-16 unit each (BMP only)."""
    buf = np.ascontiguousarray(arr.astype("<U1")).tobytes()
    cps = struct.unpack(f"<{len(buf) // 4}I", buf)
    return b"".join(struct.pack("<H", c) for c in cps).hex()


def _ns_descr_of(arr):
    """The native descriptor for layouts with descriptor-sized elements."""
    if arr.dtype.kind == "V":
        descr = fmt.dtype_to_descr(arr.dtype)
        return repr(descr) if isinstance(descr, list) else descr
    if arr.dtype.kind in "SU":
        return arr.dtype.newbyteorder("=").str
    return None


def _ns_dtype_of(arr):
    if arr.dtype.kind in "SU":
        return "String"
    if arr.dtype.kind == "V":
        return "Void"
    native = arr.dtype.newbyteorder("=")
    if native == np.dtype("complex64"):
        return "Complex"  # NumSharp has no 64-bit complex; c8 widens on read
    return NS_DTYPE[native.name]


def add_npy(name, arr, *, version=None, write_exact=True, max_header_size=None, note=""):
    """Save `arr` with real NumPy and register it as a case."""
    buf = io.BytesIO()
    fmt.write_array(buf, arr, version=version)
    raw = buf.getvalue()

    major = raw[6]
    hlen_size = 2 if major == 1 else 4
    hlen = int.from_bytes(raw[8:8 + hlen_size], "little")

    descr = fmt.dtype_to_descr(arr.dtype)
    CASES.append({
        "name": name,
        "file": f"cases/{name}.npy",
        "kind": "npy",
        "bytes": raw,  # popped before manifest serialization
        "descr": repr(descr) if isinstance(descr, list) else descr,
        "np_dtype": arr.dtype.name,
        "ns_dtype": _ns_dtype_of(arr),
        "ns_descr": _ns_descr_of(arr),
        "shape": [int(d) for d in arr.shape],
        "fortran_order": bool(arr.flags.f_contiguous and not arr.flags.c_contiguous),
        "version": [raw[6], raw[7]],
        "data_offset": 8 + hlen_size + hlen,
        "ns_bytes": _ns_bytes(arr),
        "write_exact": write_exact,
        "load_error": None,
        "max_header_size": max_header_size,
        "note": note,
    })


def add_char_write(name, arr, *, note=""):
    """NumSharp's Char array written as NumPy's '<U1': the file must be byte-identical to np.save of `arr`.

    Write-only: reading that file gives NumPy's U1 string array (the "u1_*" cases), not Char.
    """
    buf = io.BytesIO()
    fmt.write_array(buf, arr)
    raw = buf.getvalue()
    CASES.append({
        "name": name,
        "file": f"cases/{name}.npy",
        "kind": "write_only",
        "bytes": raw,
        "descr": fmt.dtype_to_descr(arr.dtype),
        "np_dtype": arr.dtype.name,
        "ns_dtype": "Char",
        "ns_descr": None,
        "shape": [int(d) for d in arr.shape],
        "fortran_order": False,
        "version": [raw[6], raw[7]],
        "data_offset": None,
        "ns_bytes": _char_bytes(arr),
        "write_exact": True,
        "load_error": None,
        "note": note,
    })


def add_raw(name, raw, *, load_error, note="", ext="npy", load_via="load", max_header_size=None):
    """A hand-built (usually malformed) file that must fail to load with `load_error`.

    `load_via` picks the entry point, because the two disagree on purpose: np.load dispatches on
    magic bytes and treats anything unrecognized as a pickle, so a CORRUPT magic never reaches
    read_magic and surfaces the pickle message instead. numpy.lib.format.read_array (NumSharp's
    np.load_npy) is handed a .npy directly and does report the magic error.
    """
    CASES.append({
        "name": name,
        "file": f"cases/{name}.{ext}",
        "kind": "raw",
        "bytes": raw,
        "descr": None, "np_dtype": None, "ns_dtype": None,
        "shape": None, "fortran_order": None, "version": None, "data_offset": None,
        "ns_bytes": None, "write_exact": False,
        "load_error": load_error,
        "load_via": load_via,
        "max_header_size": max_header_size,
        "note": note,
    })


def add_npz(name, arrays, *, compressed=False, note="", write_exact=False):
    buf = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(buf, **arrays)
    CASES.append({
        "name": name,
        "file": f"cases/{name}.npz",
        "kind": "npz",
        "bytes": buf.getvalue(),
        "compressed": compressed,
        "descr": None, "np_dtype": None, "ns_dtype": None,
        "shape": None, "fortran_order": None, "version": None, "data_offset": None,
        "ns_bytes": None,
        "write_exact": write_exact,
        "load_error": None,
        "entries": {
            k: {"ns_dtype": _ns_dtype_of(v), "ns_descr": _ns_descr_of(v), "shape": [int(d) for d in v.shape],
                "ns_bytes": _ns_bytes(v)}
            for k, v in arrays.items()
        },
        "note": note,
    })


# ---------------------------------------------------------------------------------------------
# 1. Every NumSharp dtype x representative shapes, C-order, version 1.0 (the default write path)
# ---------------------------------------------------------------------------------------------
SHAPES = {
    "scalar": (),        # 0-d: count == 1, no growth padding (len(shape) == 0)
    "empty": (0,),       # zero elements, still a full 128-byte header
    "1d": (5,),          # trailing comma in the shape tuple: (5,)
    "2d": (2, 3),
    "3d": (2, 3, 4),
    "unit": (1,),
    "empty2d": (0, 4),   # zero-size but multi-dim
    "empty3d": (5, 0, 3),
}


def _values(dt, n):
    """Deterministic, dtype-appropriate values spanning the interesting range."""
    d = np.dtype(dt)
    if d.kind == "b":
        return np.arange(n) % 3 == 0
    if d.kind in "iu":
        info = np.iinfo(d)
        pool = [0, 1, info.max, info.min, info.max - 1] + list(range(2, 40))
        return np.array([pool[i % len(pool)] for i in range(n)], dtype=d)
    if d.kind == "f":
        finfo = np.finfo(d)
        pool = [0.0, -0.0, 1.0, -1.0, np.nan, np.inf, -np.inf,
                float(finfo.max), float(finfo.tiny), 0.5, -2.25, 3.14159]
        return np.array([pool[i % len(pool)] for i in range(n)], dtype=d)
    if d.kind == "c":
        re = _values(d.type(0).real.dtype, n)
        im = _values(d.type(0).real.dtype, n)[::-1]
        return (re + 1j * im).astype(d)
    if d.kind == "U":
        pool = list("aZ0 ~é中")
        return np.array([pool[i % len(pool)] for i in range(n)], dtype=d)
    raise AssertionError(dt)


for dt in NATIVE_DTYPES:
    for sname, shape in SHAPES.items():
        n = int(np.prod(shape)) if shape else 1
        arr = _values(dt, n).reshape(shape)
        add_npy(f"{dt}_{sname}", arr, note=f"{dt} {sname} C-order v1.0 — the default np.save path")

# NumPy's '<U1' reads and writes as NumSharp's U1 string array, byte for byte.
for sname, shape in SHAPES.items():
    n = int(np.prod(shape)) if shape else 1
    add_npy(f"u1_{sname}", _values("<U1", n).reshape(shape),
            note="NumPy '<U1' <-> NumSharp '<U1' string array (UCS-4 code points in both)")

# NumSharp's Char (2-byte UTF-16) has no NumPy analog and is WRITTEN as '<U1' (each unit widened to a
# 4-byte code point); the file it writes is np.save's of the same text.
for sname, shape in SHAPES.items():
    n = int(np.prod(shape)) if shape else 1
    add_char_write(f"char_write_{sname}", _values("<U1", n).reshape(shape),
                   note="NumSharp Char -> NumPy '<U1' (2-byte UTF-16 widened to 4-byte UCS-4); write-only")

# ---------------------------------------------------------------------------------------------
# 1b. Fixed-width strings: 'S' and 'U' of several widths x shapes, C and Fortran order, every
#     format version, NUL bytes inside and at the end (kept in the bytes; NumPy's getitem strips
#     only the trailing ones), the legacy '|S' / '<U' spellings NumPy writes.
# ---------------------------------------------------------------------------------------------
_S_POOL = [b"", b"a", b"bc", b"def", b"\x00x", b"y\x00", b"\xff\x80", b"it's", b'q"z', b"\\"]
_U_POOL = ["", "a", "bc", "def", "\x00x", "y\x00", "é", "中文", "\U0001F600", "it's"]


def _strings(dt, n):
    d = np.dtype(dt)
    pool = _S_POOL if d.kind == "S" else _U_POOL
    return np.array([pool[i % len(pool)] for i in range(n)], dtype=d)


for dt in ["|S1", "|S3", "|S7", "<U1", "<U2", "<U5"]:
    tag = dt[1:].lower()
    for sname, shape in SHAPES.items():
        n = int(np.prod(shape)) if shape else 1
        add_npy(f"str_{tag}_{sname}", _strings(dt, n).reshape(shape),
                note=f"{dt} {sname} C-order v1.0: a fixed-width string array, raw element bytes")
    add_npy(f"str_{tag}_fortran", np.asfortranarray(_strings(dt, 6).reshape(2, 3)),
            note=f"F-contiguous {dt} (2,3) -> fortran_order: True")
    add_npy(f"str_{tag}_strided", _strings(dt, 12).reshape(3, 4)[:, ::2],
            note=f"column-strided {dt} view -> written as a C-order copy")
for ver in [(2, 0), (3, 0)]:
    add_npy(f"str_u3_v{ver[0]}_{ver[1]}", _strings("<U3", 6).reshape(2, 3), version=ver,
            note=f"<U3 under explicit format version {ver}")
    add_npy(f"str_s4_v{ver[0]}_{ver[1]}", _strings("|S4", 4), version=ver,
            note=f"|S4 under explicit format version {ver}")
add_npy("str_be_u3", _strings("<U3", 5).astype(">U3"), write_exact=False,
        note="'>U3': each 4-byte code point swapped to native on read; NumSharp writes '<U3', so the bytes differ")
add_npy("str_wide_u40", np.array(["x" * 40, "y", ""], dtype="<U40"),
        note="a wide '<U40' element (160 bytes)")

# ---------------------------------------------------------------------------------------------
# 2. Fortran order — the layout the old implementation rejected outright
# ---------------------------------------------------------------------------------------------
for dt in ["int32", "float64", "complex128", "bool", "float16"]:
    for shape in [(2, 3), (3, 2), (2, 3, 4), (1, 5), (0, 4)]:
        n = int(np.prod(shape))
        arr = np.asfortranarray(_values(dt, n).reshape(shape))
        sname = "x".join(map(str, shape))
        add_npy(f"fortran_{dt}_{sname}", arr, note=f"F-contiguous {dt} {shape} -> fortran_order: True")

# A transposed view is F-contiguous: NumPy stores fortran_order=True and writes the base bytes.
add_npy("fortran_transposed_view", np.arange(12, dtype=np.int32).reshape(3, 4).T,
        note="transposed view is F-contiguous -> fortran_order: True")

# 1-D and 0-d are BOTH C- and F-contiguous; the C check runs first, so fortran_order stays False.
add_npy("fortran_1d_is_c", np.asfortranarray(np.arange(5, dtype=np.int32)),
        note="1-D is both C- and F-contiguous; C is tested first -> fortran_order: False")
# NOTE: asfortranarray is documented "ndim >= 1", so it PROMOTES a 0-d input to shape (1,). This case
# therefore pins that promotion, not 0-d contiguity — the true 0-d case is `int32_scalar`.
_promoted = np.asfortranarray(np.array(7, dtype=np.int32))
assert _promoted.shape == (1,)
add_npy("fortran_scalar_promoted_to_1d", _promoted,
        note="asfortranarray promotes 0-d to shape (1,) (it is documented ndim>=1); the result is both "
             "C- and F-contiguous -> fortran_order: False. True 0-d coverage is the *_scalar cases.")

# ---------------------------------------------------------------------------------------------
# 3. Non-contiguous sources — NumPy copies them to C-order on write (fortran_order: False)
# ---------------------------------------------------------------------------------------------
add_npy("strided_step2", np.arange(12, dtype=np.int32)[::2],
        note="strided slice is neither C- nor F-contiguous -> written as a C-order copy")
add_npy("strided_reversed", np.arange(6, dtype=np.float64)[::-1],
        note="negative-stride view -> written as a C-order copy")
add_npy("strided_2d_col", np.arange(12, dtype=np.int32).reshape(3, 4)[:, ::2],
        note="column-strided 2-D view -> C-order copy")
add_npy("strided_offset_row", np.arange(12, dtype=np.int32).reshape(3, 4)[1:, :],
        note="sliced view with a non-zero base offset")
add_npy("broadcast_view", np.broadcast_to(np.arange(3, dtype=np.int32), (4, 3)),
        note="stride-0 broadcast view -> materialized C-order on write")

# ---------------------------------------------------------------------------------------------
# 4. Format versions 2.0 and 3.0 — rejected outright by the old implementation
# ---------------------------------------------------------------------------------------------
for ver in [(1, 0), (2, 0), (3, 0)]:
    tag = f"v{ver[0]}_{ver[1]}"
    add_npy(f"version_{tag}_int32", np.arange(6, dtype=np.int32).reshape(2, 3), version=ver,
            note=f"explicit format version {ver} (4-byte header length for 2.0/3.0; utf8 for 3.0)")
    add_npy(f"version_{tag}_fortran", np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),
            version=ver, note=f"format {ver} + fortran_order")

# Use a real structured dtype to exercise automatic selection of a four-byte header length.
big_names = [(f"f{i:04d}", "u1") for i in range(12000)]
big_struct = np.zeros(1, dtype=np.dtype(big_names))
buf = io.BytesIO()
fmt.write_array(buf, big_struct)
assert buf.getvalue()[6] == 2, "12000 fields should force an auto-selected version 2.0 header"
add_npy("version_2_0_auto_large_header", big_struct, write_exact=False, max_header_size=500_000,
        note="12000 fields force a version 2.0 header; the raised size guard permits the full descriptor")
add_raw("version_2_0_auto_large_header_default_limit", buf.getvalue(),
        load_error="Header info length (218100) is large and may not be safe to load securely",
        note="the same file at the DEFAULT max_header_size: the size guard fires before the dtype is even parsed")

# ---------------------------------------------------------------------------------------------
# 5. Byte order — big-endian files must byte-swap to native on read
# ---------------------------------------------------------------------------------------------
for dt in ["int16", "int32", "int64", "uint16", "uint32", "uint64", "float16", "float32", "float64", "complex128"]:
    be = np.dtype(dt).newbyteorder(">")
    arr = _values(dt, 6).astype(be)
    add_npy(f"bigendian_{dt}", arr, write_exact=False,
            note=f"'>{np.dtype(dt).str[1:]}' big-endian -> byte-swapped to native on read; "
                 f"NumSharp always writes native, so it cannot reproduce these bytes")

# '=' (native) and '|' (not-applicable) descriptors must parse as native
add_raw_native = np.arange(3, dtype=np.int32)
for prefix, dt in [("=", "i4"), ("<", "i4")]:
    raw = fmt.magic(1, 0)
    body = ("{'descr': '%s%s', 'fortran_order': False, 'shape': (3,), }" % (prefix, dt)).encode()
    pad = 64 - ((8 + 2 + len(body) + 1) % 64)
    raw += struct.pack("<H", len(body) + 1 + pad) + body + b" " * pad + b"\n"
    raw += add_raw_native.tobytes()
    CASES.append({
        "name": f"endian_prefix_{'native' if prefix == '=' else 'little'}",
        "file": f"cases/endian_prefix_{'native' if prefix == '=' else 'little'}.npy",
        "kind": "npy", "bytes": raw,
        "descr": f"{prefix}{dt}", "np_dtype": "int32", "ns_dtype": "Int32",
        "shape": [3], "fortran_order": False, "version": [1, 0],
        "data_offset": 10 + len(body) + 1 + pad,
        "ns_bytes": add_raw_native.tobytes().hex(),
        "write_exact": False,
        "load_error": None,
        "note": f"'{prefix}' endian prefix must parse as native order",
    })

# ---------------------------------------------------------------------------------------------
# 6. complex64 -> widened to System.Numerics.Complex (read-only; NumSharp writes '<c16')
# ---------------------------------------------------------------------------------------------
add_npy("complex64_1d", _values("complex64", 6), write_exact=False,
        note="'<c8' complex64 widens to NumSharp's 128-bit Complex on read")
add_npy("complex64_2d", _values("complex64", 6).reshape(2, 3), write_exact=False,
        note="'<c8' complex64 2-D widen")

# ---------------------------------------------------------------------------------------------
# 7. Large-ish data — exercises the chunked read/write path (BUFFER_SIZE = 256 KB)
# ---------------------------------------------------------------------------------------------
add_npy("large_float64_100k", np.arange(100_000, dtype=np.float64),
        note="800 KB of data: >3 chunks through the 256 KB BUFFER_SIZE read loop")
add_npy("large_int8_300k", np.arange(300_000, dtype=np.int8),
        note="300 KB of 1-byte data: chunk boundary not a multiple of itemsize")
add_npy("large_fortran_2d", np.asfortranarray(np.arange(50_000, dtype=np.float64).reshape(500, 100)),
        note="400 KB F-order: chunked Fortran write path")

# ---------------------------------------------------------------------------------------------
# 8. Header edge cases
# ---------------------------------------------------------------------------------------------
add_npy("header_many_dims", np.zeros((1,) * 19, dtype=np.int8),
        note="19 dims pushes the header past 64 bytes -> hlen jumps 118 -> 182")
add_npy("header_big_growth_axis", np.zeros((100_000,), dtype=np.int8),
        note="6-digit growth axis shrinks the growth padding (21 - len(repr(dim)))")

# Already-64-aligned header: NumPy adds a FULL 64 bytes of padding rather than zero.
for extra in range(0, 80):
    body = ("{'descr': '|i1', 'fortran_order': False, 'shape': (1,), }" + " " * extra).encode()
    if (8 + 2 + len(body) + 1) % 64 == 0:
        wrapped = fmt._wrap_header(body.decode(), (1, 0))
        assert len(wrapped) % 64 == 0 and struct.unpack("<H", wrapped[8:10])[0] == len(body) + 1 + 64
        add_raw("header_exact_align_full_pad", wrapped + b"\x07",
                load_error=None,
                note="header already 64-aligned -> NumPy emits a FULL 64 bytes of padding, never 0")
        CASES[-1].update({
            "kind": "npy", "descr": "|i1", "np_dtype": "int8", "ns_dtype": "SByte",
            "shape": [1], "fortran_order": False, "version": [1, 0],
            "data_offset": len(wrapped), "ns_bytes": b"\x07".hex(),
        })
        break

# Whitespace / key-order / no-trailing-comma variants a reader MUST accept ("a reader MUST NOT
# depend on" the writer's alphabetical key order).
for vname, body_str in [
    ("header_reordered_keys", "{'shape': (3,), 'descr': '<i4', 'fortran_order': False}"),
    ("header_no_trailing_comma", "{'descr': '<i4', 'fortran_order': False, 'shape': (3,)}"),
    ("header_extra_whitespace", "{  'descr' :  '<i4' ,  'fortran_order' :  False ,  'shape' :  ( 3 , ) , }"),
    ("header_double_quotes", '{"descr": "<i4", "fortran_order": False, "shape": (3,), }'),
    ("header_py2_L_suffix", "{'descr': '<i4', 'fortran_order': False, 'shape': (3L,), }"),
]:
    body = body_str.encode()
    pad = 64 - ((8 + 2 + len(body) + 1) % 64)
    raw = fmt.magic(1, 0) + struct.pack("<H", len(body) + 1 + pad) + body + b" " * pad + b"\n"
    raw += np.arange(3, dtype=np.int32).tobytes()
    # Prove NumPy itself accepts each of these before demanding NumSharp does.
    assert np.array_equal(fmt.read_array(io.BytesIO(raw)), np.arange(3, dtype=np.int32)), vname
    CASES.append({
        "name": vname, "file": f"cases/{vname}.npy", "kind": "npy", "bytes": raw,
        "descr": "<i4", "np_dtype": "int32", "ns_dtype": "Int32",
        "shape": [3], "fortran_order": False, "version": [1, 0],
        "data_offset": 10 + len(body) + 1 + pad,
        "ns_bytes": np.arange(3, dtype=np.int32).tobytes().hex(),
        "write_exact": False, "load_error": None,
        "note": f"header variant NumPy's ast.literal_eval accepts: {body_str}",
    })

# ---------------------------------------------------------------------------------------------
# 9. Malformed / unsupported — NumSharp must throw NumPy's verbatim message
# ---------------------------------------------------------------------------------------------
def _hdr(body_str, ver=(1, 0), data=b""):
    body = body_str.encode()
    pad = 64 - ((8 + 2 + len(body) + 1) % 64)
    lenfmt = "<H" if ver[0] == 1 else "<I"
    return fmt.magic(*ver) + struct.pack(lenfmt, len(body) + 1 + pad) + body + b" " * pad + b"\n" + data


add_raw("bad_magic", b"\x93NUMPX\x01\x00" + b"\x00" * 120, load_via="load_npy",
        load_error="the magic string is not correct; expected b'\\x93NUMPY', got b'\\x93NUMPX'",
        note="magic \\x93 is byte 147, not the char '?' the old reader compared against")
add_raw("short_magic", b"\x93NU", load_via="load_npy",
        load_error="EOF: reading magic string, expected 8 bytes got 3",
        note="file shorter than the magic")
# ...but np.load dispatches on magic and never reaches read_magic for a corrupt one: an unrecognized
# magic is assumed to be a bare pickle. Same bytes, different entry point, different message.
add_raw("bad_magic_via_load", b"\x93NUMPX\x01\x00" + b"\x00" * 120,
        load_error="This file contains pickled (object) data",
        note="np.load treats an unrecognized magic as a pickle rather than reporting the magic error")
add_raw("short_magic_via_load", b"\x93NU",
        load_error="This file contains pickled (object) data",
        note="np.load on a too-short file: unrecognized magic -> pickle branch")
add_raw("bad_version_4_0", fmt.magic(4, 0) + struct.pack("<H", 118) + b" " * 117 + b"\n",
        load_error="we only support format version (1,0), (2,0), and (3,0), not (4, 0)",
        note="unknown major version")
add_raw("bad_version_1_1", fmt.magic(1, 1) + struct.pack("<H", 118) + b" " * 117 + b"\n",
        load_error="we only support format version (1,0), (2,0), and (3,0), not (1, 1)",
        note="known major, unknown minor")

_good = io.BytesIO()
fmt.write_array(_good, np.arange(3, dtype=np.int32))
add_raw("truncated_data", _good.getvalue()[:-4],
        load_error="EOF: reading array data, expected 12 bytes got 8",
        note="file ends mid-data")
add_raw("truncated_header", fmt.magic(1, 0) + struct.pack("<H", 118) + b"{'descr'",
        load_error="EOF: reading array header, expected 118 bytes got 8",
        note="file ends mid-header")
add_raw("truncated_header_length", fmt.magic(1, 0) + b"\x76",
        load_error="EOF: reading array header length, expected 2 bytes got 1",
        note="file ends inside the 2-byte header-length field")

add_raw("header_wrong_keys", _hdr("{'descr': '<i4', 'shape': (3,), }"),
        load_error="Header does not contain the correct keys: ['descr', 'shape']",
        note="missing fortran_order")
add_raw("header_extra_key", _hdr("{'descr': '<i4', 'fortran_order': False, 'shape': (3,), 'x': 1, }"),
        load_error="Header does not contain the correct keys: ['descr', 'fortran_order', 'shape', 'x']",
        note="unexpected 4th key")
add_raw("header_not_a_dict", _hdr("[1, 2, 3]"),
        load_error="Header is not a dictionary: [1, 2, 3]",
        note="header parses but is a list")
add_raw("header_bad_fortran", _hdr("{'descr': '<i4', 'fortran_order': 5, 'shape': (3,), }"),
        load_error="fortran_order is not a valid bool: 5",
        note="fortran_order must be a bool")
add_raw("header_shape_not_tuple", _hdr("{'descr': '<i4', 'fortran_order': False, 'shape': 3, }"),
        load_error="shape is not valid: 3",
        note="shape must be a tuple")
add_raw("header_shape_float", _hdr("{'descr': '<i4', 'fortran_order': False, 'shape': (3.5,), }"),
        load_error="shape is not valid: (3.5,)",
        note="shape entries must be ints")
add_raw("header_negative_shape", _hdr("{'descr': '<i4', 'fortran_order': False, 'shape': (-3,), }"),
        load_error="negative dimensions are not allowed",
        note="negative dim rejected at array construction")
add_raw("header_bad_descr", _hdr("{'descr': 'zz', 'fortran_order': False, 'shape': (3,), }"),
        load_error="descr is not a valid dtype descriptor: 'zz'",
        note="unparsable dtype descriptor")
add_raw("header_unparsable", _hdr("{'descr': "),
        load_error="Cannot parse header",
        note="truncated python literal")

# A tiny file whose header-length field claims a huge header. The message must name the CLAIMED
# size, and — the real point — reading it must not reserve that claim: NumPy shrugs these off in
# ~2 KB because Python's fp.read(n) only allocates what it returns, so allocating up front would
# turn a 28-byte file into a multi-gigabyte spike. NumSharp's ReadBytes grows as it reads.
add_raw("hostile_header_len_4gb", fmt.magic(2, 0) + struct.pack("<I", 0xFFFFFFF0) + b"{'descr': '|i1'}",
        load_via="load_npy", load_error="EOF: reading array header, expected 4294967280 bytes got 16",
        note="28-byte file claiming a ~4 GB header (v2.0's 4-byte length field)")
add_raw("hostile_header_len_1gb", fmt.magic(2, 0) + struct.pack("<I", 1_000_000_000) + b"{'descr': '|i1'}",
        load_via="load_npy", load_error="EOF: reading array header, expected 1000000000 bytes got 16",
        note="same trick just under int.MaxValue, where a naive size guard would not fire")
add_raw("hostile_header_len_64k_v1", fmt.magic(1, 0) + struct.pack("<H", 0xFFFF) + b"{'descr': '|i1'}",
        load_via="load_npy", load_error="EOF: reading array header, expected 65535 bytes got 16",
        note="v1.0's 2-byte length field claiming the maximum 65535")

# max_header_size: this file is legal but its header exceeds the 10000-byte default.
_pad_body = "{'descr': '|i1', 'fortran_order': False, 'shape': (1,), }" + " " * 11000
add_raw("header_over_max_size", _hdr(_pad_body) + b"\x01",
        load_error="is large and may not be safe to load securely",
        note="header > max_header_size (10000) -> refuse to parse; raise the limit or allow_pickle to bypass")

# Unsupported-but-valid dtypes: parse the header, then reject with a precise message.
for name, arr, msg in [
    ("dtype_object", np.array([{"a": 1}], dtype=object), "Object arrays cannot be loaded when allow_pickle=False"),
    ("dtype_datetime64", np.array(["2020-01-01"], dtype="datetime64[D]"), "datetime64"),
    ("dtype_timedelta64", np.array([5], dtype="timedelta64[s]"), "timedelta64"),
]:
    b = io.BytesIO()
    fmt.write_array(b, arr)
    add_raw(name, b.getvalue(), load_error=msg,
            note=f"valid NumPy file NumSharp cannot represent: {fmt.dtype_to_descr(arr.dtype)}")

add_npy("dtype_structured", np.array([(1, 2.5), (-2, -0.5)], dtype=[("x", "<i4"), ("y", "<f8")]),
        note="packed records with an unaligned double field")
add_npy("dtype_void", np.array([b"a", b"bc"], dtype="|V16"), note="opaque fixed-width data, including padding")
add_npy("dtype_V0_zero_width", np.empty(3, dtype="|V0"), note="zero-width void cells retain the element count")
structured_type = np.dtype([("id", "<i4"), ("score", ">f8"), ("more", [("溫度", "<i2"), ("label", "S3")])], align=True)
structured_rows = np.zeros((2, 2), dtype=structured_type, order="F")
structured_rows["id"] = [[1, 2], [3, 4]]
structured_rows["score"] = [[-2.5, -0.0], [4.25, 32.0]]
structured_rows["more"]["溫度"] = -75
structured_rows["more"]["label"] = b"abc"
add_npy("dtype_structured_mixed_endian_fortran_utf8", structured_rows,
        note="version 3.0 Unicode field name, nested padded fields, mixed endian bytes and Fortran order")

# float128/complex256 only exist on some platforms; emit hand-built headers so the corpus is
# identical on every OS.
add_raw("dtype_float128", _hdr("{'descr': '<f16', 'fortran_order': False, 'shape': (2,), }") + b"\x00" * 32,
        load_error="float128", note="'<f16' has no .NET analog")
add_raw("dtype_complex256", _hdr("{'descr': '<c32', 'fortran_order': False, 'shape': (2,), }") + b"\x00" * 64,
        load_error="complex256", note="'<c32' has no .NET analog")

# np.load-level file-type detection
add_raw("not_npy_not_zip", b"this is just some text, definitely not a numpy file at all",
        load_error="This file contains pickled (object) data",
        note="np.load falls through to pickle for unknown magic; NumSharp has no pickle -> same message")
add_raw("empty_file", b"",
        load_error="No data left in file",
        note="np.load on an empty file raises EOFError")

# ---------------------------------------------------------------------------------------------
# 9b. Value fidelity — exotic bit patterns that a naive conversion would round or normalize away
# ---------------------------------------------------------------------------------------------
def _f8(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def _f4(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


# NaN is not one value: the payload and sign bits must survive verbatim, and a signaling NaN must
# not be quieted. A raw byte copy gets this right; anything that routes through arithmetic will not.
_f8_nans = np.array([_f8(0x7FF8000000000000), _f8(0xFFF8000000000000),
                     _f8(0x7FF0000000000001), _f8(0x7FFDEADBEEFCAFE)], dtype="<f8")
add_npy("value_f8_nan_payloads", _f8_nans, note="float64 NaN payloads: quiet, negative, signaling, custom")
add_npy("value_f4_nan_payloads",
        np.array([_f4(0x7FC00000), _f4(0xFFC00000), _f4(0x7F800001), _f4(0x7FDEADBE)], dtype="<f4"),
        note="float32 NaN payloads incl. sNaN")
add_npy("value_f2_nan_payloads",
        np.frombuffer(struct.pack("<4H", 0x7E00, 0xFE00, 0x7C01, 0x7DAD), dtype="<f2"),
        note="float16 NaN payloads incl. sNaN")

add_npy("value_f8_subnormal",
        np.array([5e-324, -5e-324, 2.2250738585072014e-308, 1.1125369292536007e-308,
                  0.0, -0.0, np.finfo(np.float64).max, np.finfo(np.float64).min], dtype="<f8"),
        note="float64 smallest subnormal, tiny, +/-0.0 (the sign bit must survive), extremes")
add_npy("value_f4_subnormal",
        np.array([1.4e-45, -1.4e-45, 1.1754944e-38, 0.0, -0.0,
                  np.finfo(np.float32).max, np.finfo(np.float32).min], dtype="<f4"),
        note="float32 subnormals and signed zero")
add_npy("value_f2_subnormal", np.array([6e-8, -6e-8, 6.104e-5, 0.0, -0.0, 65504.0, -65504.0], dtype="<f2"),
        note="float16 subnormals, signed zero, max finite")

for _dt in ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]:
    _i = np.iinfo(_dt)
    add_npy(f"value_{_dt}_extremes",
            np.array([_i.min, _i.min + 1, -1 if _i.min < 0 else 0, 0, 1, _i.max - 1, _i.max], dtype=_dt),
            note=f"{_dt} min/max boundaries")

_cvals = [complex(0.0, -0.0), complex(-0.0, 0.0), complex(np.nan, 1), complex(1, np.nan),
          complex(np.inf, -np.inf), complex(np.nan, np.nan), complex(5e-324, 1e308)]
add_npy("value_c16_exotic", np.array(_cvals, dtype="<c16"),
        note="complex128 NaN/inf per component, signed zero, subnormal")
add_npy("value_c8_exotic", np.array(_cvals, dtype="<c8"), write_exact=False,
        note="complex64 -> Complex is a real WIDENING conversion, not a copy: NaN/inf must survive it")

# Big-endian + the conversion paths together: the swap unit is a COMPONENT, not an element.
add_npy("value_be_c16_exotic", np.array(_cvals, dtype=">c16"), write_exact=False,
        note="'>c16' swaps in 8s (per component), NOT in 16s — swapping the whole element corrupts it")
add_npy("value_be_c8_exotic", np.array(_cvals, dtype=">c8"), write_exact=False,
        note="'>c8' must byte-swap in 4s AND widen to complex128")
add_npy("value_be_f2_nan",
        np.frombuffer(struct.pack("<4H", 0x7E00, 0xFE00, 0x7C01, 0x7DAD), dtype="<f2").astype(">f2"),
        write_exact=False, note="'>f2' half NaN payloads survive the swap")
add_npy("value_be_f8_nan", _f8_nans.astype(">f8"), write_exact=False,
        note="'>f8' NaN payload survives the swap")
add_npy("value_be_bool", np.array([True, False, True], dtype=">b1"), write_exact=False,
        note="'>b1' is 1 byte: the swap must be a no-op, not a reversal")
add_npy("value_be_i1", np.array([-128, 0, 127], dtype=">i1"), write_exact=False,
        note="'>i1' is 1 byte: no-op swap")
add_npy("value_be_U1", np.array(["a", chr(0xFFFF), chr(0xE9), "Z"], dtype=">U1"), write_exact=False,
        note="'>U1': 4-byte code points swapped to native on read")

# UCS-4 seams. U+0000 is the interesting one: NumPy's '<U' treats NUL as string padding, so NumPy
# itself reports this element as '' — the bytes are there, its Python-level view just hides it.
add_npy("value_U1_bmp_edges",
        np.array([chr(c) for c in [0x20, 0x00, 0x01, 0x7F, 0x80, 0xFF, 0x7FF, 0x800,
                                   0xD7FF, 0xE000, 0xFFFD, 0xFFFF]], dtype="<U1"),
        note="BMP seams: U+0000 (which NumPy's <U reports as ''), the latin-1/UTF-8 boundaries, "
             "U+D7FF/U+E000 either side of the surrogate block, and U+FFFF")

# A '<U1' element holds one CODE POINT: a non-BMP character (one UCS-4 unit, a surrogate pair in UTF-16)
# and a lone surrogate (a str may hold one) are ordinary elements, read and written as their units.
add_npy("value_U1_astral", np.array([chr(0x1F600), "a"], dtype="<U1"),
        note="U+1F600 is one '<U1' element: its 4 bytes read as they are (it never fit NumSharp's Char)")
add_npy("value_U1_lone_surrogate", np.array(["\ud83d", "a"], dtype="<U1"),
        note="a lone surrogate is an element a NumPy str array holds; its unit reads as it is")

# ---------------------------------------------------------------------------------------------
# 9c. Python-grammar traps in the header (the parser stands in for ast.literal_eval)
# ---------------------------------------------------------------------------------------------
add_raw("header_tuple_no_comma", _hdr("{'descr': '|i1', 'fortran_order': False, 'shape': (1), }", data=b"\x07"),
        load_error="shape is not valid: 1",
        note="(1) is the INT 1 in grouping parens, not a 1-tuple — only a comma makes a tuple in "
             "Python, so NumPy sees an int here and rejects it")
add_raw("header_shape_bool", _hdr("{'descr': '|i1', 'fortran_order': False, 'shape': (True,), }", data=b"\x07"),
        load_error="shape is not valid",
        note="bool is a subclass of int in Python so NumPy's isinstance check passes, but building the "
             "array then fails; NumSharp rejects it up front — both refuse, the text differs")

# Zero-width dtypes: real NumPy dtypes with itemsize 0 that NumSharp has no analog for. They must be
# reported as unsupported, NOT as malformed descriptors.
for _name, _d, _msg in [
    ("dtype_U0_zero_width", "<U0", "Zero-width string dtype"),
    ("dtype_S0_zero_width", "|S0", "Zero-width string dtype"),
]:
    add_raw(_name, _hdr("{'descr': '%s', 'fortran_order': False, 'shape': (0,), }" % _d),
            load_via="load_npy", load_error=_msg,
            note=f"'{_d}' is a VALID zero-width NumPy dtype with no NumSharp analog — 'unsupported', not 'invalid'")

# ---------------------------------------------------------------------------------------------
# 9d. Header-only cases — writer logic no real array can reach
#
# These drive _write_array_header with a dict directly, because the shapes involved would need
# 10**17 elements to allocate. Two branches live here and nowhere else:
#
#   * The growth padding (21 - len(repr(growth_axis_dim)); first axis in C-order, LAST in F-order)
#     is normally INVISIBLE: shrink the body by 5 chars and the alignment padding grows by 5, so the
#     file is unchanged. It only shows when it tips the header across a 64-byte bucket. Using the
#     wrong axis would therefore pass every ordinary test — these are the shapes that catch it.
#   * The v1.0 -> v2.0 auto-selection boundary: NumSharp must switch at the same byte NumPy does.
# ---------------------------------------------------------------------------------------------
def add_header(name, d, note=""):
    buf = io.BytesIO()
    fmt._write_array_header(buf, d, None)  # None => auto-select the oldest version that fits
    raw = buf.getvalue()
    CASES.append({
        "name": name, "file": f"cases/{name}.hdr", "kind": "header", "bytes": raw,
        "descr": d["descr"], "np_dtype": None, "ns_dtype": None,
        "shape": [int(x) for x in d["shape"]], "fortran_order": d["fortran_order"],
        "version": [raw[6], raw[7]], "data_offset": None, "ns_bytes": None,
        "write_exact": True, "load_error": None, "note": note,
    })


def _hlen(shape, fortran):
    b = io.BytesIO()
    fmt._write_array_header(b, {"descr": "|i1", "fortran_order": fortran, "shape": shape}, None)
    return int.from_bytes(b.getvalue()[8:10], "little")


_observable = []
for _ndim in range(1, 12):
    for _df in range(1, 20):
        for _dl in range(1, 20):
            if _ndim == 1 and _df != _dl:
                continue
            _s = tuple(([10 ** (_df - 1)] + [1] * (_ndim - 2) + ([10 ** (_dl - 1)] if _ndim > 1 else []))[:_ndim])
            if _hlen(_s, False) != _hlen(_s, True):
                _observable.append(_s)

assert _observable, "expected shapes where the growth axis tips the header across a 64-byte bucket"
for _i, _s in enumerate(_observable[:12]):
    for _fo in (False, True):
        add_header(f"header_growth_axis_{_i}_{'F' if _fo else 'C'}",
                   {"descr": "|i1", "fortran_order": _fo, "shape": _s},
                   note=f"growth axis is OBSERVABLE here: shape {_s} in {'F' if _fo else 'C'}-order tips the "
                        f"header across a 64-byte bucket (C hlen={_hlen(_s, False)} vs F hlen={_hlen(_s, True)}), "
                        f"so using the wrong axis changes the file")

# The exact v1.0 -> v2.0 auto-selection boundary (found by bisection: 21817 dims is the last v1.0).
_lo, _hi = 1, 60000
while _lo + 1 < _hi:
    _mid = (_lo + _hi) // 2
    b = io.BytesIO()
    fmt._write_array_header(b, {"descr": "|u1", "fortran_order": False, "shape": (1,) * _mid}, None)
    if b.getvalue()[6] == 1:
        _lo = _mid
    else:
        _hi = _mid
for _nd, _tag in [(1, "tiny"), (_lo - 1, "just_under"), (_lo, "last_v1_0"), (_hi, "first_v2_0"), (_hi + 500, "well_into_v2_0")]:
    add_header(f"header_version_boundary_{_tag}",
               {"descr": "|u1", "fortran_order": False, "shape": (1,) * _nd},
               note=f"{_nd} dims: NumSharp's version auto-selection must flip to 2.0 at exactly the byte "
                    f"NumPy does (the last v1.0 header is {_lo} dims)")

# ---------------------------------------------------------------------------------------------
# 10. NPZ archives
# ---------------------------------------------------------------------------------------------
add_npz("npz_single", {"arr_0": np.arange(6, dtype=np.int32).reshape(2, 3)},
        note="single array, ZIP_STORED")
add_npz("npz_multi", {
    "arr_0": np.arange(6, dtype=np.int32).reshape(2, 3),
    "arr_1": _values("float64", 4),
    "weights": _values("float32", 8).reshape(2, 4),
    "flag": np.array(True),
}, note="mixed dtypes/shapes; .files strips '.npy'; both 'weights' and 'weights.npy' must resolve")
add_npz("npz_compressed", {
    "arr_0": np.arange(1000, dtype=np.int64),
    "text": _values("<U1", 5),
}, compressed=True, note="ZIP_DEFLATED (savez_compressed)")
add_npz("npz_fortran", {"f": np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3))},
        note="F-order array inside an npz")
add_npz("npz_empty_archive", {}, note="archive with no entries (PK\\x05\\x06 empty-zip magic)")
add_npz("npz_scalar_and_empty", {"s": np.array(42, dtype=np.int32), "e": np.array([], dtype=np.float64)},
        note="0-d and 0-element arrays inside an npz")
add_npz("npz_large", {"big": np.arange(100_000, dtype=np.float64)},
        note="800 KB entry: the ZipExtFile short-read path _read_bytes exists for")

# Ambiguous member names. Two mechanisms collide here and both are easy to get wrong:
#
#   * A zip may legally repeat a name. Python's zipfile builds a name->info dict as it scans, so the
#     LAST wins; .NET's ZipArchive.GetEntry returns the FIRST. NumPy's .files still lists both.
#   * NumPy maps names in TWO passes -- dict(zip(stripped, full)) then .update(zip(full, full)) --
#     so when an archive holds both 'a' and 'a.npy', pass 2 re-points the key 'a' at the entry
#     literally NAMED 'a'. A single interleaved loop resolves 'a' to whichever came last instead.
#
# Each entry stores its own index, so the expected value IS the entry a key must resolve to.
def add_npz_names(name, member_names, note=""):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i, n in enumerate(member_names):
            m = io.BytesIO()
            fmt.write_array(m, np.array([i], dtype=np.int8))
            # A fixed date_time keeps the case byte-stable across regenerations (writestr with a bare name stamps the
            # current time, which changed these archives on every run).
            zf.writestr(zipfile.ZipInfo(n, date_time=(1980, 1, 1, 0, 0, 0)), m.getvalue())
    raw = buf.getvalue()

    with np.load(io.BytesIO(raw)) as z:  # real NumPy decides the expectations
        files = list(z.files)
        entries = {}
        for key in dict.fromkeys(list(member_names) + [n.removesuffix(".npy") for n in member_names]):
            try:
                entries[key] = {"ns_dtype": "SByte", "shape": [1],
                                "ns_bytes": np.asarray(z[key], dtype=np.int8).tobytes().hex()}
            except KeyError:
                pass  # NumPy has no such key; the absent-key path is covered by npz_missing_key tests

    CASES.append({
        "name": name, "file": f"cases/{name}.npz", "kind": "npz", "bytes": raw, "compressed": False,
        "descr": None, "np_dtype": None, "ns_dtype": None, "shape": None,
        "fortran_order": None, "version": None, "data_offset": None, "ns_bytes": None,
        "write_exact": False, "load_error": None,
        "entries": entries, "files": files, "suffix_alias": False,
        "note": note,
    })


add_npz_names("npz_duplicate_names", ["dup.npy", "dup.npy"],
              note="a zip may repeat a name: .files lists both, but the lookup takes the LAST "
                   "(zipfile's name->info dict), where .NET's GetEntry would take the first")
add_npz_names("npz_stripped_and_full", ["a", "a.npy"],
              note="both members strip to the key 'a'. NumPy's SECOND mapping pass (full->entry) then "
                   "re-points 'a' at the entry literally named 'a' -> entry 0, not the later 'a.npy'. "
                   "A single interleaved loop gets entry 1 here")
add_npz_names("npz_full_and_stripped", ["a.npy", "a"],
              note="the reverse order: 'a' resolves to entry 1 and 'a.npy' to entry 0")
add_npz_names("npz_names_interleaved", ["b.npy", "a", "a.npy", "b"],
              note="both collisions at once, proving the passes are over ALL entries, not per entry")
add_npz_names("npz_names_triple", ["x.npy", "x.npy", "x"],
              note="a duplicate AND a stripped/full collision together")
add_npz_names("npz_name_empty_and_dotnpy", ["", ".npy"],
              note="'' and '.npy' both strip to the empty key")

# An npz holding a non-.npy member: NumPy returns its raw bytes.
_mixed = io.BytesIO()
with zipfile.ZipFile(_mixed, "w", zipfile.ZIP_DEFLATED) as zf:
    b = io.BytesIO()
    fmt.write_array(b, np.arange(3, dtype=np.int32))
    zf.writestr(zipfile.ZipInfo("data.npy", date_time=(1980, 1, 1, 0, 0, 0)), b.getvalue(),
                compress_type=zipfile.ZIP_DEFLATED)
    zf.writestr(zipfile.ZipInfo("readme.txt", date_time=(1980, 1, 1, 0, 0, 0)), b"not a numpy file",
                compress_type=zipfile.ZIP_DEFLATED)
CASES.append({
    "name": "npz_non_npy_member", "file": "cases/npz_non_npy_member.npz", "kind": "npz",
    "bytes": _mixed.getvalue(), "compressed": True,
    "descr": None, "np_dtype": None, "ns_dtype": None, "shape": None,
    "fortran_order": None, "version": None, "data_offset": None, "ns_bytes": None,
    "write_exact": False, "load_error": None,
    "entries": {"data": {"ns_dtype": "Int32", "ns_descr": None, "shape": [3],
                         "ns_bytes": np.arange(3, dtype=np.int32).tobytes().hex()}},
    "raw_entries": {"readme.txt": b"not a numpy file".hex()},
    "note": "npz members that are not .npy are returned as raw bytes by NumPy",
})

# ---------------------------------------------------------------------------------------------
# 11. Multiple arrays appended to ONE .npy stream (np.save(f, a); np.save(f, b))
# ---------------------------------------------------------------------------------------------
_multi = io.BytesIO()
_seq = [np.arange(3, dtype=np.int32), _values("float64", 4).reshape(2, 2), np.array(9, dtype=np.int8),
        np.array(["ab", "c"], dtype="<U2")]
for a in _seq:
    fmt.write_array(_multi, a)
CASES.append({
    "name": "stream_multi_array", "file": "cases/stream_multi_array.npy", "kind": "sequence",
    "bytes": _multi.getvalue(),
    "descr": None, "np_dtype": None, "ns_dtype": None, "shape": None,
    "fortran_order": None, "version": None, "data_offset": None, "ns_bytes": None,
    "write_exact": True, "load_error": None,
    "sequence": [
        {"ns_dtype": _ns_dtype_of(a), "ns_descr": _ns_descr_of(a), "shape": [int(d) for d in a.shape],
         "ns_bytes": _ns_bytes(a)}
        for a in _seq
    ],
    "note": "four arrays (a string array last) appended to one stream; each np.load reads exactly one and "
            "leaves the position at the next. A 5th load must raise EOFError.",
})


# ---------------------------------------------------------------------------------------------
# 12. NEP 55 StringDType: NumPy writes a protocol-4 PICKLE behind the header {'descr': '|O', ...}
#     (dtype_to_descr "lies that the dtype is object"), and np.load reads it back with allow_pickle=True.
#     NumSharp writes the same bytes and reads NumPy's (the owner's decision D3).
# ---------------------------------------------------------------------------------------------
TD = np.dtypes.StringDType

# The texts of a StringDType case: short cells, arena strings (16+ UTF-8 bytes), the empty string, non-ASCII,
# CJK and supplementary-plane text, and a 300-byte string (BINUNICODE rather than SHORT_BINUNICODE).
T_POOL = ["a", "bb", "abcdefghijklmnopq", "", "é", "中文", "\U0001F600", "x" * 300, "it's", "Ünï"]


def _t_spec(dt):
    """A StringDType descriptor as the manifest stores it: coerce, and the na_object when one is set (None, a float by
    its bits so a NaN keeps its sign and payload, a str, a bool or an int)."""
    spec = {"coerce": bool(dt.coerce)}
    if hasattr(dt, "na_object"):
        na = dt.na_object
        if na is None:
            spec["na"] = {"none": True}
        elif isinstance(na, bool):
            spec["na"] = {"bool": na}
        elif isinstance(na, int):
            spec["na"] = {"int": na}
        elif isinstance(na, float):
            spec["na"] = {"float_bits": struct.pack("<d", na).hex()}
        elif isinstance(na, str):
            spec["na"] = {"str": na}
        else:
            raise TypeError(f"unsupported na_object {na!r}")
    return spec


def _t_values(arr):
    """The logical values of a StringDType array in C order: the text, or {"na": true} for an NA cell (getitem returns
    the descriptor's na_object itself for one, so identity tells it apart from a text equal to the na_object)."""
    dt = arr.dtype
    has_na = hasattr(dt, "na_object")
    out = []
    for v in np.ravel(arr, order="C").tolist():
        if has_na and (v is dt.na_object or (isinstance(v, float) and isinstance(dt.na_object, float) and v != v)):
            out.append({"na": True})
        else:
            out.append(v)
    return out


def add_tpickle(name, arr, *, build="C", version=None, note=""):
    """A StringDType .npy case: NumPy's np.save bytes (write_exact for NumSharp's writer), the partial file NumPy leaves
    with allow_pickle=False (the header only) and its error, the load error without allow_pickle, and what np.load
    returns with it: the descriptor, shape, layout, values and memory-order cells (a fresh unpickled array holds no
    heap strings, so its cells are deterministic arena offsets).

    :param build: how NumSharp rebuilds the array for the write test: "C", "F", "strided" (base[::2]) or "reversed".
    """
    buf = io.BytesIO()
    fmt.write_array(buf, arr, version=version)
    raw = buf.getvalue()
    nb = io.BytesIO()
    try:
        fmt.write_array(nb, arr, version=version, allow_pickle=False)
        raise AssertionError("write_array accepted allow_pickle=False for a StringDType array")
    except ValueError as e:
        nopickle_error = str(e)
    try:
        np.load(io.BytesIO(raw))
        raise AssertionError("np.load read a pickled file without allow_pickle")
    except ValueError as e:
        nopickle_load_error = str(e)
    loaded = np.load(io.BytesIO(raw), allow_pickle=True)
    fortran = bool(loaded.flags.f_contiguous and not loaded.flags.c_contiguous)
    cells = (loaded.T if fortran else loaded).tobytes()
    major = raw[6]
    hlen_size = 2 if major == 1 else 4
    CASES.append({
        "name": name,
        "file": f"cases/{name}.npy",
        "kind": "tpickle",
        "bytes": raw,
        "extra_files": {f"cases/{name}.nopickle": nb.getvalue()},
        "nopickle_file": f"cases/{name}.nopickle",
        "nopickle_error": nopickle_error,
        "nopickle_load_error": nopickle_load_error,
        "descr": "|O", "np_dtype": None, "ns_dtype": None,
        "shape": [int(d) for d in arr.shape],
        "fortran_order": fortran,
        "version": [raw[6], raw[7]],
        "data_offset": 8 + hlen_size + int.from_bytes(raw[8:8 + hlen_size], "little"),
        "ns_bytes": None, "write_exact": False, "load_error": None,
        "t_spec": _t_spec(arr.dtype),
        "t_values": _t_values(arr),
        "t_build": build,
        "t_cells": cells.hex(),
        "t_explicit_version": list(version) if version else None,
        "note": note,
    })


def _t(values, dt=None, shape=None):
    """A C-ordered StringDType array of `values` (reshaped to `shape`)."""
    a = np.array(values, dtype=dt if dt is not None else TD())
    return a.reshape(shape) if shape is not None else a


add_tpickle("t_1d", _t(T_POOL), note="short, arena, empty, non-ASCII, CJK, emoji, a 300-byte text (BINUNICODE)")
add_tpickle("t_2d_c", _t(T_POOL[:6], shape=(2, 3)), note="TUPLE2 shape, C order")
add_tpickle("t_2d_f", np.asfortranarray(_t(T_POOL[:6], shape=(2, 3))), build="F",
            note="is_fortran True (NEWTRUE) and fortran_order True; the list is in C logical order")
add_tpickle("t_strided", _t(T_POOL)[::2], build="strided",
            note="a strided view pickles like its C copy (is_fortran False, the C-order list)")
add_tpickle("t_reversed", _t(T_POOL)[::-1], build="reversed", note="a reversed view: the list in logical order")
add_tpickle("t_0d", np.array("zero-d text value", dtype=TD()), note="EMPTY_TUPLE shape (never memoized), one item + APPEND")
add_tpickle("t_empty", np.array([], dtype=TD()), note="an empty list: EMPTY_LIST and no APPENDS")
add_tpickle("t_empty_2d", np.zeros((0, 3), dtype=TD()), note="zero-size, two dimensions")
add_tpickle("t_one", _t(["only"]), note="a one-element list is the item and APPEND, not MARK ... APPENDS")
add_tpickle("t_3d", _t((T_POOL * 3)[:24], shape=(2, 3, 4)), note="TUPLE3 shape")
add_tpickle("t_4d", _t((T_POOL * 2)[:16], shape=(2, 2, 2, 2)), note="a 4-D shape: MARK ... TUPLE")
add_tpickle("t_singletons", _t(["", "", "a", "a", "é", "é", "中", "中", "ab", "ab", "\x00", "\x00", "ÿ", "ÿ"]),
            note="CPython's cached strings ('' and one character below U+0100) come back as BINGET; '中' and 'ab' "
                 "are fresh objects written in full")
add_tpickle("t_memo_long", _t([f"s{i:04d}" for i in range(300)] + ["z", "z"]),
            note="memo index past 255: the second 'z' is LONG_BINGET")
add_tpickle("t_memo_boundary", _t([f"m{i:04d}" for i in range(238)] + ["z", "y", "z", "y"]),
            note="memo hits at exactly 255 (BINGET) and 256 (LONG_BINGET): 'z' is memoized at 255, 'y' at 256")
add_tpickle("t_batches_1001", _t([f"t{i}" for i in range(1001)]),
            note="1000 + 1 items: a last batch of one still uses MARK ... APPENDS (CPython's batch_list_exact)")
add_tpickle("t_frames", _t([f"string number {i:06d}" for i in range(9000)]),
            note="about 230 KB of pickle: frames committed at the first save() past 64 KiB")
add_tpickle("t_dims_bigint", _t(["q"] * 70000, shape=(70000, 1)),
            note="a 70000 dimension (BININT), 70 batches, every element the cached 'q' (BINGET)")
add_tpickle("t_dims_binint2", _t(["w", "ww"] * 150, shape=(300,)), note="a 300 dimension (BININT2)")
add_tpickle("t_huge_middle", _t(["a", "x" * 70000, "b"]),
            note="a text of 64 KiB or more commits the frame and is written outside any frame")
add_tpickle("t_huge_first", _t(["é" * 40000, "tail"]), note="a 80000-byte UTF-8 text as the first element")
add_tpickle("t_huge_pair", _t(["x" * 70000, "y" * 70000]),
            note="two large texts in a row: the frame between them holds only the first one's MEMOIZE, and a frame "
                 "under 4 bytes loses its header (_Pickler_CommitFrame)")
add_tpickle("t_boundary_65535", _t(["p" * 65535, "q"]), note="65535 bytes: still framed")
add_tpickle("t_boundary_65536", _t(["p" * 65536, "q"]), note="65536 bytes: the first unframed size")
add_tpickle("t_short_255_256", _t(["k" * 255, "m" * 256]), note="SHORT_BINUNICODE up to 255 bytes, BINUNICODE from 256")
add_tpickle("t_na_none", _t(["x", None, "y", None], TD(na_object=None)), note="na_object=None: NONE elements")
add_tpickle("t_na_nan", _t(["x", np.nan, "y"], TD(na_object=np.nan)), note="na_object=nan: BINFLOAT elements")
add_tpickle("t_na_str", _t(["x", None, "NA"], TD(na_object="NA")),
            note="a string na_object: memoized in the dtype's reduce, every NA element a BINGET to it "
                 "(the text 'NA' stored by setitem IS the NA value)")
add_tpickle("t_na_str_cached", _t(["a", None, "a", "b"], TD(na_object="a")),
            note="a one-character na_object is CPython's cached 'a': NA elements and the text 'a' share its memo entry")
add_tpickle("t_na_empty_str", _t(["", None, "x"], TD(na_object="")), note="na_object='' is the cached empty string")
add_tpickle("t_na_cjk", _t(["中", None, "中"], TD(na_object="中")),
            note="a one-character na_object above U+00FF is not cached: the text '中' is a fresh object")
add_tpickle("t_na_int", _t(["x", None], TD(na_object=7)), note="na_object=7: BININT1 elements")
add_tpickle("t_na_negint", _t(["x", None], TD(na_object=-1)), note="na_object=-1: BININT (4 bytes) elements")
add_tpickle("t_na_bigint", _t(["x", None], TD(na_object=2 ** 40)), note="na_object=2**40: LONG1 elements")
add_tpickle("t_na_bool", _t(["x", None], TD(na_object=True)), note="na_object=True: NEWTRUE elements")
add_tpickle("t_coerce_false", _t(["x", "yy"], TD(coerce=False)), note="coerce=False: the dtype's reduce passes 0")
add_tpickle("t_na_coerce_false", _t(["x", None], TD(na_object=None, coerce=False)), note="both parameters")
add_tpickle("t_na_2d_f", np.asfortranarray(_t(["a", None, "bcdefghijklmnopqrs", "d", None, "f"],
                                              TD(na_object=None), shape=(2, 3))), build="F",
            note="NA cells in an F-ordered array: NumPy setitem()s the list in C order into F memory")
add_tpickle("t_v2", _t(T_POOL[:4]), version=(2, 0), note="an explicit format version 2.0")
add_tpickle("t_v3", _t(T_POOL[:4]), version=(3, 0), note="an explicit format version 3.0")


def add_tpickle_raw(name, arr, protocol, note=""):
    """A BARE pickle file (no .npy magic) of a StringDType array: np.load unpickles it with allow_pickle=True."""
    raw = pickle.dumps(arr, protocol=protocol)
    loaded = np.load(io.BytesIO(raw), allow_pickle=True)
    fortran = bool(loaded.flags.f_contiguous and not loaded.flags.c_contiguous)
    CASES.append({
        "name": name, "file": f"cases/{name}.pkl", "kind": "tpickle_raw", "bytes": raw,
        "descr": None, "np_dtype": None, "ns_dtype": None, "shape": [int(d) for d in arr.shape],
        "fortran_order": fortran, "version": None, "data_offset": None, "ns_bytes": None,
        "write_exact": False, "load_error": None,
        "t_spec": _t_spec(arr.dtype), "t_values": _t_values(arr),
        "t_cells": (loaded.T if fortran else loaded).tobytes().hex(),
        "pickle_protocol": protocol, "note": note,
    })


for _p in (2, 3, 4, 5):
    add_tpickle_raw(f"t_raw_p{_p}", _t(["a", None, "bcdefghijklmnopqrstu", "a", "é"], TD(na_object=None)), _p,
                    note=f"pickle.dumps(protocol={_p}): GLOBAL / BINPUT before protocol 4, STACK_GLOBAL / MEMOIZE / "
                         "FRAME from 4")
add_tpickle_raw("t_raw_p3_f", np.asfortranarray(_t(T_POOL[:6], shape=(3, 2))), 3, note="protocol 3, F-ordered")


def add_tnpz(name, arrays, *, compressed=False, note=""):
    """An .npz archive holding a StringDType member: NumPy's archive (read with allow_pickle=True), each member's own
    .npy bytes (NumSharp's archive members must equal them), and the error a member raises without allow_pickle."""
    buf = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(buf, **arrays)
    raw = buf.getvalue()
    members = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for info in z.infolist():
            members[info.filename] = z.read(info.filename).hex()
    entries = {}
    for k, v in arrays.items():
        if v.dtype.kind == "T":
            loaded = np.load(io.BytesIO(raw), allow_pickle=True)[k]
            entries[k] = {"t_spec": _t_spec(v.dtype), "t_values": _t_values(v), "shape": [int(d) for d in v.shape],
                          "t_cells": loaded.tobytes().hex()}
        else:
            entries[k] = {"ns_dtype": _ns_dtype_of(v), "ns_descr": _ns_descr_of(v), "shape": [int(d) for d in v.shape],
                          "ns_bytes": _ns_bytes(v)}
    try:
        with np.load(io.BytesIO(raw)) as z:
            _ = z[next(k for k, v in arrays.items() if v.dtype.kind == "T")]
        raise AssertionError("an npz StringDType member loaded without allow_pickle")
    except ValueError as e:
        member_error = str(e)
    CASES.append({
        "name": name, "file": f"cases/{name}.npz", "kind": "tnpz", "bytes": raw, "compressed": compressed,
        "descr": None, "np_dtype": None, "ns_dtype": None, "shape": None, "fortran_order": None, "version": None,
        "data_offset": None, "ns_bytes": None, "write_exact": False, "load_error": None,
        "t_entries": entries, "t_members": members, "t_member_error": member_error, "note": note,
    })


add_tnpz("tnpz_mixed", {"t": _t(T_POOL), "f": np.arange(3.0)}, note="a StringDType member beside a float one")
add_tnpz("tnpz_na_compressed", {"names": _t(["a", None, "bcdefghijklmnopqrstu"], TD(na_object=None)),
                                "n": np.array([1, 2, 3], dtype=np.int32)},
         compressed=True, note="savez_compressed with an NA member")


# ---------------------------------------------------------------------------------------------
# Emit
# ---------------------------------------------------------------------------------------------
def main():
    numpy_pin.require(np, "gen_npy_oracle.py")       # the zip records np.save's bytes: only the pinned NumPy's
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    manifest = []
    # ZIP_DEFLATED + a fixed date_time keeps the committed zip byte-stable across regenerations.
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for case in CASES:
            case.setdefault("load_via", "load")
            case.setdefault("max_header_size", None)
            raw = case.pop("bytes")
            info = zipfile.ZipInfo(case["file"], date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, raw)
            case["size"] = len(raw)
            # A case's extra entries (a StringDType case's header-only file for allow_pickle=False).
            for entry, extra in case.pop("extra_files", {}).items():
                xinfo = zipfile.ZipInfo(entry, date_time=(1980, 1, 1, 0, 0, 0))
                xinfo.compress_type = zipfile.ZIP_DEFLATED
                xinfo.external_attr = 0o644 << 16
                zf.writestr(xinfo, extra)
            manifest.append(case)

        info = zipfile.ZipInfo("manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        zf.writestr(info, json.dumps({
            "numpy_version": np.__version__,
            "generator": "test/oracle/gen_npy_oracle.py",
            "cases": manifest,
        }, indent=1, sort_keys=True))

    kinds = {}
    for c in manifest:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(f"wrote {os.path.relpath(OUT)}  ({os.path.getsize(OUT):,} bytes)")
    print(f"  cases        : {len(manifest)}")
    for k, v in sorted(kinds.items()):
        print(f"    {k:10s} : {v}")
    print(f"  write_exact  : {sum(1 for c in manifest if c['write_exact'])}")
    print(f"  load_error   : {sum(1 for c in manifest if c['load_error'])}")
    print(f"  numpy        : {np.__version__}")


if __name__ == "__main__":
    sys.exit(main())
