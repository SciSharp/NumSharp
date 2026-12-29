"""NumPy 2.5.4 record helpers. Carry descriptors in .npy operands to preserve offsets and byte order."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from numpy.lib import recfunctions as rf

from numpy_pin import require


def packed(array):
    if array.dtype.names is not None:
        # NumPy leaves padding unspecified after a cast. Record only the field bytes and deterministic padding.
        def assign(destination, source):
            if source.dtype.names is None:
                destination[...] = source
                return
            for field in source.dtype.names:
                assign(destination[field], source[field])

        source = array
        array = np.zeros(source.shape, dtype=source.dtype)
        assign(array, source)
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue().hex()


def layout(dtype):
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        return "(" + layout(base) + ":" + str(list(shape)).replace(" ", "") + ")"
    if dtype.names is None:
        return dtype.str
    prefix = f"{dtype.itemsize}:{int(dtype.isalignedstruct)}:"
    return prefix + "[" + ",".join(
        f"{name}@{dtype.fields[name][1]}#{dtype.fields[name][2] if len(dtype.fields[name]) > 2 else ''}"
        + "=" + layout(dtype.fields[name][0]) for name in dtype.names
    ) + "]"


def values(array):
    def normalize(value):
        if isinstance(value, np.ndarray):
            return normalize(value.tolist())
        if isinstance(value, (tuple, list)):
            return [normalize(v) for v in value]
        if isinstance(value, float):
            return struct.pack(">d", value).hex()
        return value

    return json.dumps(normalize(array.tolist()), separators=(",", ":"))


def render(result):
    if isinstance(result, np.dtype):
        return layout(result)
    if isinstance(result, np.ma.MaskedArray):
        return layout(result.dtype) + "|" + str(list(result.shape)).replace(" ", "") + "|masked|" + values(result)
    return layout(result.dtype) + "|" + str(list(result.shape)).replace(" ", "") + "|array|" + values(result)


def generate():
    for spec in ("i2", "i4", "f4", "f8"):
        leaf = np.dtype(spec)
        plain = np.arange(12, dtype=leaf).reshape(4, 3)
        record = rf.unstructured_to_structured(plain, names=["a", "b", "c"], copy=True)
        nested = np.dtype([("a", leaf), ("pair", [("b", ">i2"), ("c", leaf)])])
        padded = np.dtype({"names": ["a", "b", "c"], "formats": [leaf] * 3,
                           "offsets": [0, 2 * leaf.itemsize, 4 * leaf.itemsize], "itemsize": 6 * leaf.itemsize})
        aligned = np.dtype([("a", "u1"), ("b", leaf), ("c", ">i2")], align=True)
        nonnative = np.dtype([("a", leaf), ("b", ">i2"), ("c", "u1")])
        require_type = np.dtype([("pair", [("new", "i4"), ("c", leaf)]), ("a", "f4")])
        names = {"a": "code", "b": "position"}

        def emit(op, flavor, source, call, **options):
            params = {"dtype": leaf.name, "input": packed(source), "source_aligned": source.dtype.isalignedstruct, **options}
            case = {"id": f"recfunctions/{op}/{flavor}/{leaf.name}", "op": f"recfunctions.{op}",
                    "params": params, "operands": [], "layout": flavor, "valueclass": "surface"}
            try:
                result = call()
                if options.get("flatten_result"):
                    result = rf.structured_to_unstructured(result)
                case["expected"] = {"kind": "text", "value": render(result)}
            except (TypeError, ValueError, IndexError) as exc:
                case["expected"] = {"kind": "text"}
                case["expects_throw"] = True
                case["error"] = {"type": type(exc).__name__, "text": str(exc)}
            return case

        for flavor, dt in (("packed", record.dtype), ("padded", padded), ("nested", nested),
                           ("mixed", nonnative), ("aligned", aligned)):
            source = rf.unstructured_to_structured(plain, dtype=dt)
            yield emit("structured_to_unstructured", flavor, source,
                       lambda: rf.structured_to_unstructured(source[::-1]), reverse=True)
            yield emit("structured_to_unstructured", flavor + "_copy", source,
                       lambda: rf.structured_to_unstructured(source, copy=True), copy=True)
            yield emit("unstructured_to_structured", flavor, plain,
                       lambda: rf.unstructured_to_structured(plain[:, ::-1], dtype=dt),
                       reverse=True, target=packed(np.empty(0, dtype=dt)), target_aligned=dt.isalignedstruct)
            yield emit("repack_fields", flavor, source, lambda: rf.repack_fields(source, recurse=True), recurse=True)
            yield emit("repack_fields", flavor + "_descriptor", source, lambda: rf.repack_fields(source.dtype, align=True),
                       align=True, descriptor=True)
            yield emit("drop_fields", flavor, source, lambda: rf.drop_fields(source, ["b"]),
                       names=["b"])
            yield emit("require_fields", flavor, source, lambda: rf.require_fields(source, require_type),
                       target=packed(np.empty(0, require_type)))

        yield emit("rename_fields", "packed", record, lambda: rf.rename_fields(record, names), mapper=names)
        yield emit("rename_fields", "nested", rf.unstructured_to_structured(plain, dtype=nested),
                   lambda: rf.rename_fields(rf.unstructured_to_structured(plain, dtype=nested), names), mapper=names)
        yield emit("rename_fields", "padded", rf.unstructured_to_structured(plain, dtype=aligned),
                   lambda: rf.rename_fields(rf.unstructured_to_structured(plain, dtype=aligned), names), mapper=names)
        yield emit("structured_to_unstructured", "empty", record[:0],
                   lambda: rf.structured_to_unstructured(record[:0]))
        yield emit("unstructured_to_structured", "empty", plain[:0],
                   lambda: rf.unstructured_to_structured(plain[:0]))
        yield emit("unstructured_to_structured", "scalar", plain[0],
                   lambda: rf.unstructured_to_structured(plain[0]))
        added = np.arange(20, 25, dtype=leaf)
        yield emit("append_fields", "masked", record, lambda: rf.append_fields(record, "extra", added),
                   names=["extra"], data=[packed(added)], usemask=True)
        yield emit("append_fields", "filled", record, lambda: rf.append_fields(record, "extra", added[:2], usemask=False),
                   names=["extra"], data=[packed(added[:2])], usemask=False)
        yield emit("append_fields", "ragged", record,
                   lambda: rf.append_fields(record, ["extra", "other"], [added[:2], added], fill_value=-42, usemask=False),
                   names=["extra", "other"], data=[packed(added[:2]), packed(added)], fill=-42, usemask=False)

        grid = np.arange(14, dtype=leaf).reshape(2, 7)
        fixed = np.dtype([("tag", ">i2"), ("v", leaf, (2,)), ("q", "u1", (2, 2))])
        records = rf.unstructured_to_structured(grid, dtype=fixed)
        yield emit("unstructured_to_structured", "subarray_mixed", grid,
                   lambda: rf.unstructured_to_structured(grid[:, ::-1], dtype=fixed),
                   target=packed(np.empty(0, dtype=fixed)), reverse=True)
        yield emit("structured_to_unstructured", "subarray_mixed", records,
                   lambda: rf.structured_to_unstructured(records[::-1]), reverse=True)
        yield emit("structured_to_unstructured", "subarray_safe_cast_refusal", records,
                   lambda: rf.structured_to_unstructured(records, dtype="u1", casting="safe", copy=True),
                   cast_dtype="u1", casting="safe", copy=True)

        subarray_code = "2" + leaf.str[1:]
        yield emit("structured_to_unstructured", "subarray_output", record,
                   lambda: rf.structured_to_unstructured(record, dtype=subarray_code, casting="safe"),
                   cast_dtype=subarray_code, casting="safe")
        empty_mask = np.zeros(record.shape, dtype=np.ma.make_mask_descr(record.dtype))
        yield emit("structured_to_unstructured", "subarray_masked_output", record,
                   lambda: rf.structured_to_unstructured(np.ma.array(record, mask=empty_mask), dtype=subarray_code),
                   cast_dtype=subarray_code, source_mask=packed(empty_mask))

        required_vector = np.dtype([("a", leaf, (2,))])
        yield emit("require_fields", "subarray_shape_mismatch", record,
                   lambda: rf.require_fields(record, required_vector), target=packed(np.empty(0, dtype=required_vector)))
        vectors = np.zeros(2, dtype=required_vector)
        vectors["a"] = [[1, 2], [3, 4]]
        required_matrix = np.dtype([("a", leaf, (2, 2))])
        yield emit("require_fields", "subarray_broadcast", vectors,
                   lambda: rf.require_fields(vectors, required_matrix), target=packed(np.empty(0, dtype=required_matrix)))
        padded_vectors = np.zeros(2, dtype=[("id", "u1"), ("a", leaf.newbyteorder(">"), (2,))])
        padded_vectors["id"] = [7, 8]
        padded_vectors["a"] = [[1, 2], [3, 4]]
        padded_matrix = np.dtype([("id", "u1"), ("a", leaf, (2, 2))])
        yield emit("require_fields", "subarray_packed_broadcast", padded_vectors,
                   lambda: rf.require_fields(padded_vectors, padded_matrix), target=packed(np.empty(0, dtype=padded_matrix)))
        required_opaque = np.dtype([("a", leaf), ("opaque", "V4")])
        yield emit("require_fields", "missing_opaque", record[:0],
                   lambda: rf.require_fields(record[:0], required_opaque), target=packed(np.empty(0, dtype=required_opaque)))

        with_zero = np.dtype([("zero", leaf, (2, 0)), ("id", "i2")])
        zero_records = np.zeros(2, dtype=with_zero)
        zero_records["id"] = [4, 7]
        yield emit("structured_to_unstructured", "subarray_empty", zero_records,
                   lambda: rf.structured_to_unstructured(zero_records, copy=True), copy=True)
        yield emit("unstructured_to_structured", "subarray_empty", np.arange(2, dtype=leaf).reshape(2, 1),
                   lambda: rf.unstructured_to_structured(np.arange(2, dtype=leaf).reshape(2, 1), dtype=with_zero),
                   target=packed(np.empty(0, dtype=with_zero)))
        yield emit("append_fields", "subarray_empty", zero_records,
                   lambda: rf.append_fields(zero_records, "extra", added), names=["extra"], data=[packed(added)], usemask=True)

        nested_dt = np.dtype([("pairs", [("id", "i2"), ("weight", leaf)], (2,)), ("stamp", leaf)])
        nested_grid = np.arange(10, dtype=leaf).reshape(2, 5)
        nested_records = rf.unstructured_to_structured(nested_grid, dtype=nested_dt)
        yield emit("unstructured_to_structured", "subarray_nested", nested_grid,
                   lambda: rf.unstructured_to_structured(nested_grid, dtype=nested_dt),
                   target=packed(np.empty(0, dtype=nested_dt)))
        yield emit("structured_to_unstructured", "subarray_nested", nested_records,
                   lambda: rf.structured_to_unstructured(nested_records[::-1]), reverse=True)

        field_masks = np.zeros(records.shape, dtype=np.ma.make_mask_descr(fixed))
        field_masks["v"][0, 1] = True
        field_masks["q"][1, 0, 1] = True
        field_masks["tag"][1] = True
        masked = np.ma.array(records, mask=field_masks)
        yield emit("structured_to_unstructured", "subarray_masked", records,
                   lambda: rf.structured_to_unstructured(masked), source_mask=packed(field_masks))
        yield emit("append_fields", "subarray_masked", records,
                   lambda: rf.append_fields(masked, "extra", added), source_mask=packed(field_masks),
                   names=["extra"], data=[packed(added)], usemask=True, flatten_result=True)


if __name__ == "__main__":
    require(np, "recfunctions oracle")
    output = Path(__file__).resolve().parents[1] / "NumSharp.Tests.Oracle/Fuzz/corpus/recfunctions.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in generate():
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
