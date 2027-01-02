"""Record memmap operators, including the file bytes that survive a flush."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import gen_surface_oracle as surface
from gen_array_operators import IN_PLACE, PRODUCTS, encode


ORDINARY = (
    "add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "mod", "rmod",
    "and", "rand", "or", "ror", "xor", "rxor",
    "lshift", "rlshift", "rshift", "rrshift", "invert", "neg", "pos",
    "eq", "ne", "lt", "le", "gt", "ge", "abs", "pow", "rpow",
    "floordiv", "rfloordiv", "divmod", "rdivmod",
)


def result_value(value):
    if isinstance(value, tuple):
        return "\n".join(encode(item) for item in value)
    if value is NotImplemented:
        return "NotImplemented"
    return encode(value)


def record(method, label, first, second=None, *, mode="r+", literal=None, strided=False):
    params = {"member": f"memmap.{method}", "owner": "memmap", "slot": method, "mode": mode}
    if second is None:
        params["literal"] = literal
    if strided:
        params["strided"] = True

    def run_file(path, arrays):
        source = arrays[0]
        path.write_bytes(b"TEST" + source.tobytes())
        mapped = np.memmap(path, dtype=source.dtype, shape=source.shape, offset=4, mode=mode)
        receiver = mapped[..., ::-1] if strided else mapped
        right = arrays[1] if second is not None else literal
        args = () if method in ("__abs__", "__invert__", "__neg__", "__pos__") else (right,)
        try:
            result = getattr(receiver, method)(*args)
            outcome = f"{'self' if result is receiver else 'new'}\n{result_value(result)}"
        except (ValueError, TypeError) as error:
            outcome = f"{type(error).__name__}:{error}"
        mapped.flush()
        return f"{outcome}\n{encode(receiver)}\n{path.read_bytes().hex()}"

    def run(arrays):
        with TemporaryDirectory() as directory:
            return run_file(Path(directory) / "map.bin", arrays)

    descs = [surface.operand(array, "c")[1] for array in (first, second) if array is not None]
    surface.emit("array_operators", "array_operator", label, descs, params, "text", run)


def generate():
    for name in ORDINARY:
        method = f"__{name}__"
        data = np.array([[1, 3], [4, 2]], dtype="i4")
        rhs = np.array([[2, 1], [1, 3]], dtype="i4")
        record(method, "map:numeric", data, rhs)
        record(method, "map:readonly", data, mode="r", literal=2)
        record(method, "map:reversed", data, rhs, strided=True, mode="c")
    for method in (*[f"__i{slot}__" for slot in IN_PLACE], *PRODUCTS):
        for dtype in ("i4", "f8"):
            data = np.array([[1, 3], [4, 2]], dtype=dtype)
            rhs = np.array([[2, 1], [1, 3]], dtype=dtype)
            for mode in ("r", "r+", "c"):
                record(method, f"map:{dtype}:{mode}", data, rhs, mode=mode, strided=mode != "r+")


if __name__ == "__main__":
    generate()
    path = Path(surface.CORPUS) / "mapped_array_operators.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for case in surface.CASES:
            stream.write(json.dumps(case, separators=(",", ":")) + "\n")
    print(f"{len(surface.CASES)} cases written to {path}")
