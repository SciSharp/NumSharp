"""NumPy record construction, descriptors, storage flags and binary ownership."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.format import dtype_to_descr

import gen_surface_oracle as surface


def value(arg):
    if isinstance(arg, dict):
        return tuple(value(item) for item in arg["tuple"])
    if isinstance(arg, list):
        return [value(item) for item in arg]
    return arg


def describe(result):
    return (f"{type(result).__name__}:{dtype_to_descr(result.dtype)!r}:{list(result.shape)!r}:"
            f"{result.tobytes().hex()}:{int(result.flags.writeable)}:{int(result.flags.owndata)}")


def run(member, p):
    options = {key: value(p[key]) for key in ("dtype", "shape", "offset", "formats", "names", "titles", "aligned", "byteorder")
               if key in p}
    if "shape" in options:
        options["shape"] = tuple(options["shape"])
    if member == "find_duplicate":
        return repr(np.rec.find_duplicate(value(p["items"])))
    if member == "format_parser.dtype":
        return repr(dtype_to_descr(np.rec.format_parser(**options).dtype))
    if member == "fromrecords":
        if "source_dtype" in p:
            return describe(np.rec.fromrecords(np.array(value(p["items"]), dtype=p["source_dtype"]), **options))
        return describe(np.rec.fromrecords(value(p["items"]), **options))
    if member == "array":
        if "bytes" not in p:
            return describe(np.rec.array(value(p["items"]), **options))
        if p["input"] == "stream":
            with BytesIO(bytes.fromhex(p["bytes"])) as fp:
                return describe(np.rec.array(fp, **options)) + f":{fp.tell()}"
        return describe(np.rec.array(bytes.fromhex(p["bytes"]), **options))

    payload = bytes.fromhex(p["bytes"])
    if member == "fromstring":
        buffer = {
            "bytes": lambda: payload,
            "mutable": lambda: bytearray(payload),
            "ndarray": lambda: np.array(value(p["items"]), dtype=p["source_dtype"]),
            "text": lambda: payload.decode("ascii"),
        }[p["input"]]()
        result = np.rec.fromstring(buffer, **options)
        if p.get("mutate"):
            result["a"].flat[0] = 17
        if p.get("make_writable"):
            result.setflags(write=True)
        return describe(result) + (f":{buffer.hex()}" if p.get("mutate") else "")
    if p["input"] in ("path", "shared"):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "records.bin"
            path.write_bytes(payload)
            if p["input"] == "shared":
                with path.open("r+b"):
                    return describe(np.rec.fromfile(path, **options))
            return describe(np.rec.fromfile(path, **options))
    with BytesIO(payload) as fp:
        fp.seek(p.get("position", 0))
        result = np.rec.fromfile(fp, **options)
        return describe(result) + f":{fp.tell()}"


def record(member, label, **params):
    surface.emit("record_constructors", f"rec.{member}", label, [], params, "text",
                 lambda _: run(member, params))


def generate():
    for label, items in (
        ("empty", []), ("distinct", ["b", "a", "c"]), ("first-occurrence", ["b", "a", "a", "b", "c", "b"]),
        ("null-and-int", [None, 1, None, -3, 1]), ("ints", [3, 1, 1, 3, 2, 3, 2]),
        ("numeric-equality", [True, 1, 3, 3.0, 0, False, 2**53 + 1, float(2**53)]),
        ("unhashable", [[1]]),
    ):
        record("find_duplicate", label, items=items)
    for label, options in (
        ("defaults", dict(formats="u1,i4", names=None, titles=None)),
        ("names-and-titles", dict(formats=["u1", "i4"], names=" left , right ", titles=[" first "])),
        ("aligned", dict(formats=["u1", ">i4", "S2"], names=["flag"], titles=[], aligned=True)),
        ("byteorder", dict(formats="i2,f8", names="i,v", titles=[], byteorder="big")),
        ("scalar", dict(formats="i4", names=None, titles=None)),
        ("empty", dict(formats=[], names=None, titles=None)),
        ("duplicate", dict(formats="u1,u1,u1,u1", names=["b", "a", "a", "b"], titles=None)),
        ("missing", dict(formats=None, names=None, titles=None)),
        ("invalid-names", dict(formats="i4", names=17, titles=None)),
        ("false-names", dict(formats="i4", names=False, titles=None)),
        ("zero-names", dict(formats="i4", names=0, titles=None)),
        ("empty-byteorder", dict(formats="i4", names="p", titles=None, byteorder="")),
    ):
        record("format_parser.dtype", label, **options)

    data = "0a0b01020103020405060708090a0b"
    for label, options in (
        ("default-inference", dict(formats="u1,u1", names="a,b")),
        ("opaque-from-fixed", dict(dtype="i4", offset=2)),
        ("byteorder", dict(formats=">i2,u1", names="a,b", offset=1, shape=[2, 2])),
        ("one", dict(formats="u1,u1", shape=[])),
        ("empty-axis", dict(formats="u1,u1", shape=[3, 0])),
        ("empty-descriptor", dict(dtype="V0", shape=[2])),
        ("insufficient-buffer", dict(formats="u1,u1", shape=[30])),
        ("missing-dtype", dict()),
        ("references", dict(dtype="T")),
    ):
        record("fromstring", label, bytes=data, input="bytes", **options)
        record("fromfile", label, bytes=data, input="stream", **options)

    record("fromstring", "writable-alias", bytes=data, input="mutable", formats="u1,u1", names="a,b", offset=2, mutate=True)
    record("fromstring", "readonly", bytes=data, input="bytes", formats="u1,u1", names="a,b", make_writable=True)
    record("fromstring", "text-error", bytes=b"abc".hex(), input="text", dtype="i4")
    record("fromstring", "negative-count", bytes=data, input="bytes", formats="u1,u1", offset=24)
    record("fromstring", "floor-inference-sentinel", bytes=data, input="bytes", dtype="i4", offset=16)
    record("fromstring", "ndarray-inference", bytes="", input="ndarray", items=[1, 2, 3], source_dtype="i4", dtype="i4")
    record("fromstring", "ndarray-explicit", bytes="", input="ndarray", items=[1, 2, 3], source_dtype="i4", dtype="i4", shape=[3])
    record("fromfile", "path", bytes=data, input="path", formats="u1,>i4", offset=3)
    record("fromfile", "shared-path", bytes=data, input="shared", formats="u1,>i4", offset=3)
    record("fromfile", "relative-position", bytes=data, input="stream", formats="u1,u1", position=2, offset=1, shape=[2,-1])
    record("fromfile", "negative-offset", bytes=data, input="stream", formats="u1,u1", position=3, offset=-2)
    record("fromfile", "invalid-inference", bytes=data, input="stream", formats="u1,u1", shape=[0,-1])
    record("fromfile", "invalid-dimension", bytes=data, input="stream", formats="u1,u1", shape=[-2])

    rows = [{"tuple": [3, 1.5]}, {"tuple": [7, 2.5]}]
    for label, items, options in (
        ("infer", rows, dict(names="id,value")),
        ("explicit", rows, dict(formats=">i4,f8", names="id,value")),
        ("reshape", rows, dict(dtype="i4,f8", shape=[2,1])),
        ("nested", [rows, rows], dict(dtype="i4,f8")),
        ("scalar", rows[0], dict(dtype="i4,f8")),
        ("tuple-of-rows", {"tuple": rows}, dict(dtype="i4,f8")),
        ("list-elements", [[1,2], [3,4]], dict(dtype="i4,f8")),
        ("mixed-string", [{"tuple": [1, "A"]}, {"tuple": [7, "longer"]}], dict(names="i,s")),
        ("empty", [], dict(dtype="i4,f8")),
        ("bad-tuple", [{"tuple": [1,2,3]}], dict(dtype="i4,f8")),
        ("ragged-list", [[1,2], [3]], dict(dtype="i4,f8")),
        ("inferred-ragged-list", [[1,2], [3]], dict()),
        ("explicit-ragged-shape", [[1,2], [3]], dict(dtype="i4,f8", shape=[1, 2])),
        ("not-a-shape", rows, dict(dtype="i4,f8", shape=[3])),
    ):
        record("fromrecords", label, items=items, **options)
    record("fromrecords", "infer-existing-records", items=rows, source_dtype="i4,f8")
    record("fromrecords", "infer-narrow-integers", items=[1, 2], source_dtype="i4")
    record("fromrecords", "infer-narrow-floats", items=[[0.1], [0.2]], source_dtype="f4")
    record("fromrecords", "infer-unsigned-range", items=[[1, 2, 2**63 + 1], [1, 2**63 + 1, 2**63 + 2]], source_dtype="u8")
    record("fromrecords", "typed-ndarray-broadcast-fields", items=[[1, 2], [3, 4]], source_dtype="i4", dtype="i4,i4")
    record("fromrecords", "typed-ndarray-broadcast-subarray", items=[1, 2], source_dtype="i4", dtype="i4,(2,)i2")
    record("fromrecords", "typed-ndarray-pad-subarray", items=[{"tuple": [[1, 2]]}], source_dtype="(2,)i4,", dtype="(3,)i2,")
    record("fromrecords", "typed-ndarray-subarray-first", items=[{"tuple": [[1, 2]]}], source_dtype="(2,)i4,", dtype="V8")
    record("fromrecords", "typed-ndarray-record-cast", items=rows, source_dtype="i4,f8", dtype=">i8,f4")
    record("fromrecords", "typed-ndarray-record-cast-bad-count", items=rows, source_dtype="i4,f8", dtype="i4,i4,i4")
    record("fromrecords", "typed-ndarray-opaque", items=[1, 2], source_dtype="i8", dtype="f8")
    record("fromrecords", "typed-ndarray-unsized-opaque", items=[1, 2], source_dtype="i4", dtype="V0")
    record("fromrecords", "typed-ndarray-unsized-record", items=rows, source_dtype="i4,f8", dtype="V0")
    record("fromrecords", "vstring-record-refusal", items=rows, dtype="T")
    for label, items, options in (
        ("columns", [[1,2,3], [4,5,6]], dict(names="a,b")),
        ("tuple-rows", rows, dict(dtype="i4,f8")),
        ("missing-format", None, dict(shape=[0])),
        ("missing-shape", None, dict(dtype="i4,f8")),
        ("invalid-object", 27, dict(dtype="i4,f8")),
        ("empty-list", [], dict(dtype="i4,f8")),
        ("zero-records", None, dict(dtype="i4,f8",shape=[0])),
    ):
        record("array", label, items=items, **options)
    record("array", "bytes", bytes=data, input="bytes", dtype="i2,i2", offset=2)
    record("array", "stream", bytes=data, input="stream", dtype="i2,i2", offset=3)


if __name__ == "__main__":
    generate()
    path = Path(surface.CORPUS) / "record_constructors.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(",", ":")) + "\n")
    print(f"{len(surface.CASES)} cases written to {path}")
