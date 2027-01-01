"""NumPy 2.5.4 contracts for the managed ndarray reconstruction protocol."""

import os
import tempfile
import warnings

import numpy as np

from gen_buffer_exports import export_source
from gen_surface_oracle import CASES, CORPUS, emit, write_jsonl


def source_for(owner, variant, path):
    if owner == "memmap":
        np.arange(6, dtype=np.int16).tofile(path)
    if owner != "ndarray":
        return export_source(owner, variant, path)
    if variant == "permuted":
        return np.arange(24, dtype=np.int16).reshape(2, 3, 4).transpose(1, 0, 2)
    if variant == "zero_width":
        return np.zeros(2, dtype="V0")
    if variant == "ref_fortran":
        return np.array([["a", "b"], ["c", "d"]], dtype="T", order="F")
    return export_source(owner, variant, path)


def shape_text(shape):
    return ",".join(str(d) for d in shape)


def dtype_text(dtype):
    return "T" if dtype.kind == "T" else dtype.str


def value_text(values):
    return repr(values) if isinstance(values, list) else values.hex()


def managed_type_name(owner):
    return {"ndarray": "NDArray", "matrix": "NDMatrix", "char.chararray": "NDCharArray",
            "recarray": "NDRecArray", "memmap": "NDMemmap"}[owner]


def describe_reduction(source, owner, member, protocol, mutate):
    recipe = source.__reduce__() if member == "__reduce__" else source.__reduce_ex__(protocol)
    recipe_name = recipe[0].__name__
    if recipe_name == "_frombuffer":
        buffer, dtype, shape, order, *perm = recipe[1]
        try:
            with buffer.raw() as raw:
                before = raw.hex()
                if mutate:
                    source.flat[0] = 111
                return (f"{recipe_name}|{managed_type_name(owner)}|{dtype_text(dtype)}|{shape_text(shape)}|{order}|"
                        f"{shape_text(perm[0]) if perm else ''}|{int(raw.readonly)}|{before}|{raw.hex()}")
        finally:
            buffer.release()
    version, shape, dtype, fortran, payload = recipe[2]
    before = value_text(payload)
    if mutate:
        source.flat[0] = 111
    return (f"{recipe_name}|{managed_type_name(owner)}|{dtype_text(dtype)}|{shape_text(shape)}|"
            f"{'F' if fortran else 'C'}|{version}|{before}|{value_text(payload)}")


def restore(source, variant):
    if variant == "latin":
        state = ((2,), np.dtype("i2"), 0, "1234")
    elif variant == "invalid_latin":
        state = (1, (1,), np.dtype("i2"), 0, "ΩΩ")
    elif variant == "invalid_version":
        state = (2, (2,), np.dtype("i2"), 0, b"1234")
    elif variant == "negative_dim":
        state = (1, (-1,), np.dtype("i2"), 0, b"")
    elif variant == "overflow":
        state = (1, (2**62, 4), np.dtype("i2"), 0, b"")
    elif variant == "overflow_before_zero":
        state = (1, (2**62, 0), np.dtype("i2"), 0, b"")
    elif variant == "wrong_size":
        state = (1, (2,), np.dtype("i2"), 0, b"123")
    elif variant == "not_bytes":
        state = (1, (2,), np.dtype("i2"), 0, bytearray(b"1234"))
    elif variant == "not_list":
        state = (1, (2,), np.dtype("T"), 0, b"1234")
    elif variant in ("empty-c-strides", "empty-f-strides"):
        state = (1, (2, 0, 3), np.dtype("i2"), variant == "empty-f-strides", b"")
    else:
        state = source.__reduce__()[2]
    result = source.__setstate__(state)
    if variant in ("empty-c-strides", "empty-f-strides"):
        return shape_text(source.strides)
    payload = list(source.flat) if source.dtype.kind == "T" else source.tobytes(order="C")
    return (f"{int(result is None)}|{dtype_text(source.dtype)}|{shape_text(source.shape)}|"
            f"{int(source.flags.c_contiguous)}|{int(source.flags.f_contiguous)}|{int(source.flags.writeable)}|"
            f"{value_text(payload)}")


def run(owner, member, variant, protocol, mutate):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "array.raw")
        source = source_for(owner, variant, path)
        try:
            return restore(source, variant) if member == "__setstate__" else describe_reduction(source, owner, member, protocol, mutate)
        finally:
            if owner == "memmap":
                source._mmap.close()


def add(owner, member, variant, protocol=0, mutate=False):
    emit("ndarray_pickle", "ndarray_pickle", f"{owner}:{member}:{variant}:{protocol}:{mutate}", [], {
        "api": owner + "." + member, "owner": owner, "member": member, "variant": variant,
        "protocol": protocol, "mutate": mutate,
    }, "text", lambda _: run(owner, member, variant, protocol, mutate))


def main():
    for variant in ("dense", "fortran", "permuted", "reversed", "broadcast", "readonly", "empty",
                    "ordinary_scalar", "swapped", "string", "complex", "datetime", "temporal", "vstring",
                    "ref_fortran", "nested", "zero_width"):
        add("ndarray", "__reduce__", variant, mutate=variant in ("dense", "fortran", "permuted", "reversed"))
        for protocol in (-1, 4, 5, 6):
            add("ndarray", "__reduce_ex__", variant, protocol, mutate=variant in ("dense", "fortran", "permuted", "reversed"))
        add("ndarray", "__setstate__", variant)
    for owner in ("char.chararray", "matrix", "memmap", "recarray"):
        add(owner, "__reduce__", "dense")
        for protocol in (2, 4, 5, 6):
            add(owner, "__reduce_ex__", "dense", protocol)
        add(owner, "__setstate__", "dense")
    for variant in ("latin", "invalid_latin", "invalid_version", "negative_dim", "overflow", "overflow_before_zero", "wrong_size",
                    "not_bytes", "not_list", "empty-c-strides", "empty-f-strides"):
        add("ndarray", "__setstate__", variant)
    write_jsonl(os.path.join(CORPUS, "ndarray_pickle.jsonl"), CASES)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        main()
