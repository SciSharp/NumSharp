"""Direct NumPy 2.5.4 iterator protocol traces across layouts and cursor states."""

import os
import re
import subprocess
import sys
import warnings

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, operand, write_jsonl


def case(owner, member, *descs, call, **params):
    layout = "+".join(desc[0] for desc in descs) or "no-operand"
    emit("iterator_protocols", owner + "." + member, layout, [d[1] for d in descs], params, "text", call)


def values(value):
    return ",".join(str(int(x)) for x in np.ravel(value))


def dims(shape):
    return ",".join(str(x) for x in shape)


def flat_call(member, args, mode="", position=-1):
    array = args[0]
    flat = array.flat
    if flat.__len__():
        flat.__next__()
    if member == "__array__":
        result = flat.__array__(dtype=np.float64, copy=True)
        shared = np.shares_memory(array, result)
        if result.flags.writeable and result.size:
            result[0] = 73
        return (f"{dims(result.shape)}|{result.dtype.name}|{int(result.flags.writeable)}|"
                f"{int(result.flags.owndata)}|{int(shared)}|{values(result)}|{values(array)}|{flat.index}")
    if member == "__len__":
        return f"{flat.__len__()}|{flat.index}"
    if member == "__next__":
        return f"{int(flat.__next__())}|{flat.index}|{dims(flat.coords)}"
    if member == "__iter__":
        return f"{int(flat.__iter__().__next__())}|{int(flat.__iter__().__next__())}|{flat.index}"
    if member in ("__getitem__", "__setitem__"):
        index = {
            "scalar": position, "slice": slice(None, None, -2),
            "indices": args[1] if len(args) > 1 else None, "overlap": slice(None, None, -1),
        }[mode]
        if member == "__getitem__":
            result = flat.__getitem__(index)
            return f"{dims(np.shape(result))}|{values(result)}|{flat.index}"
        rhs = 90 if mode == "scalar" else args[-1]
        flat.__setitem__(index, rhs)
        return f"{values(array)}|{flat.index}"

    other = {"scalar": 3, "none": None, "array": args[-1], "flat": args[-1].flat}[mode]
    result = getattr(flat, member)(other)
    return f"{dims(result.shape)}|{values(result)}|{flat.index}"


def enumerate_call(member, args):
    iterator = np.ndenumerate(args[0])
    if member == "iter":
        inner_value = iterator.iter.__next__()
        coords, value = iterator.__next__()
        return f"{int(inner_value)}|{dims(coords)}|{int(value)}|{iterator.iter.index}"
    coords, value = getattr(iterator, member)().__next__() if member == "__iter__" else iterator.__next__()
    return f"{dims(coords)}|{int(value)}|{iterator.iter.index}"


def ndindex_call(member, shape):
    iterator = np.ndindex(*shape)
    cursor = iterator.__iter__() if member == "__iter__" else iterator
    first = cursor.__next__()
    return f"{dims(first)}|{dims(iterator.__next__()) if np.prod(shape) > 1 else 'end'}"


def broadcast_call(member, args):
    iterator = np.broadcast(*args)
    cursor = iterator.__iter__() if member == "__iter__" else iterator
    first = cursor.__next__()
    second = dims(iterator.__next__()) if iterator.index < iterator.size else "end"
    return f"{dims(first)}|{second}|{iterator.index}"


def iter_value(value):
    if isinstance(value, tuple):
        return "/".join(f"{dims(x.shape)}:{values(x)}" for x in value)
    return f"{dims(value.shape)}:{values(value)}"


def iter_call(member, args, mode):
    flags = ["zerosize_ok"]
    if mode in ("external", "delayed", "reset"):
        flags.append("external_loop")
    if mode in ("delayed", "reset"):
        flags.extend(["buffered", "delay_bufalloc"])
    options = {}
    if mode == "write":
        options["op_flags"] = [["readwrite"]] + [["readonly"]] * (len(args) - 1)
    if mode == "writeback":
        options.update(op_flags=[["readwrite", "updateifcopy"]], op_dtypes=[np.float64], casting="unsafe")

    with np.nditer(args, flags=flags, order="K", **options) as iterator:
        if mode == "closed":
            iterator.close()
        if mode == "reset":
            iterator.reset()
        if mode == "spent":
            for _ in iterator:
                pass

        if member == "__len__":
            return str(iterator.__len__())
        if member == "__next__":
            return iter_value(iterator.__next__())
        if member == "__copy__":
            if mode in ("external", "copy-cursor"):
                iterator.__next__()
            duplicate = iterator.__copy__()
            with duplicate:
                if duplicate.finished:
                    return "finished"
                start = duplicate.iterindex
                current = iter_value(duplicate.__next__())
                return f"{start}|{current}|{iterator.iterindex}"
        if member == "__iter__":
            first = iterator.__iter__().__next__()
            return f"{iter_value(first)}|{iter_value(iterator.__iter__().__next__())}|{iterator.iterindex}"
        if member == "__getitem__":
            index = len(args) if mode == "oob" else -1
            result = iterator.__getitem__(index)
            return f"{iter_value(result)}|{int(result.flags.writeable)}"
        if member == "__setitem__":
            iterator.__setitem__(0, 44)
            return values(args[0])
        if member == "__enter__":
            return f"{iter_value(iterator.__next__())}|{iterator.iterindex}"
        iterator.__setitem__(0, 44)
        before = values(args[0])
    return f"{before}|{values(args[0])}|{iterator.__len__()}"


DEBUG_STATE = re.compile(r"^\| (NDim|NOp|IterSize|IterStart|IterEnd|IterIndex): (\d+)\s*$", re.M)


def debug_call(array, mode):
    action = {"closed": "it.close(); ", "advanced": "next(it); next(it); ", "open": ""}[mode]
    flags = ["ranged"] if mode == "advanced" else []
    script = (f"import numpy as np; a=np.arange({array.size}, dtype={array.dtype.name!r}).reshape({array.shape!r}); "
              f"it=np.nditer(a, flags={flags!r}); " + action + "it.debug_print()")
    output = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
    if mode == "closed":
        return output.strip()
    return "|".join(f"{key}:{value}" for key, value in DEBUG_STATE.findall(output))


def main():
    data = np.arange(6, dtype=np.int32).reshape(2, 3)
    arrays = [operand(data, name) for name in ("own", "c_offset", "f", "reversed", "strided_neg", "readonly")]
    arrays.extend([operand(np.full((2, 3), 2, dtype=np.int32), "scalar_bcast"),
                   operand(np.ones((2, 0), dtype=np.int32), "own"),
                   operand(np.array(4, dtype=np.int16), "own")])
    arrays = [desc for desc in arrays if desc is not None]
    basic, _, fortran, reversed_array = arrays[:4]
    empty, scalar = arrays[-2:]
    narrow = operand(data.astype(np.int8), "own")
    wide = operand(data.astype(np.int64), "f")
    arrays.extend([narrow, wide])
    other = operand(np.array([3, 5, 1, 4, 0, 2], dtype=np.int32), "reversed")
    for desc in arrays:
        for member in ("__array__", "__len__", "__next__", "__iter__"):
            case("flatiter", member, desc, call=lambda args, member=member: flat_call(member, args))

    for member in ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"):
        for mode, desc, rhs in (("scalar", narrow, other), ("flat", wide, other),
                                ("array", reversed_array, other), ("none", scalar, other)):
            case("flatiter", member, desc, rhs, mode=mode,
                 call=lambda args, member=member, mode=mode: flat_call(member, args, mode))

    rhs = operand(np.array([8, 9], dtype=np.int32), "own")
    rhs_for_iter = operand(np.array([7, 8, 9], dtype=np.int32), "own")
    ints = operand(np.array([[4, -1], [2, 0]], dtype=np.int64), "reversed")
    mask = operand(np.array([True, False, True, False, False, True]), "own")
    for desc in (basic, fortran, reversed_array, arrays[5]):
        for member in ("__getitem__", "__setitem__"):
            for mode, extra in (("scalar", ()), ("slice", (rhs,)), ("indices", (ints, rhs)), ("indices", (mask, rhs))):
                case("flatiter", member, desc, *extra, mode=mode, position=-2,
                     call=lambda args, member=member, mode=mode: flat_call(member, args, mode, -2))
    for index in (np.array([False, True]), np.zeros((2, 3), dtype=np.bool_), np.zeros(0, dtype=np.bool_),
                  np.array(True), np.array(False), np.array(-2, dtype=np.int16),
                  np.array(2**64 - 1, dtype=np.uint64), np.array([2**64 - 1], dtype=np.uint64)):
        desc = operand(index, "own")
        for member in ("__getitem__", "__setitem__"):
            case("flatiter", member, basic, desc, rhs, mode="indices",
                 call=lambda a, member=member: flat_call(member, a, "indices"))
    case("flatiter", "__getitem__", basic, mode="scalar", position=33, call=lambda a: flat_call("__getitem__", a, "scalar", 33))
    for desc in (basic, fortran, reversed_array):
        case("flatiter", "__setitem__", desc, mode="overlap", call=lambda a: flat_call("__setitem__", a, "overlap"))

    for desc in arrays:
        for member in ("__iter__", "__next__", "iter"):
            case("ndenumerate", member, desc, call=lambda args, member=member: enumerate_call(member, args))

    for member in ("__iter__", "__next__"):
        for shape in ([], [2, 1, 3], [1, 0, 5], [3], [1, 1, 1, 2]):
            case("ndindex", member, shape=shape, call=lambda _, shape=shape: ndindex_call(member, shape))
        for operands in ([], [scalar], [basic], [basic, operand(np.arange(3, dtype=np.int32), "own")],
                         [empty], [narrow], [wide]):
            case("broadcast", member, *operands, call=lambda args: broadcast_call(member, args))

    for member, modes in {
        "__len__": ("plain", "spent", "closed"),
        "__next__": ("plain", "spent", "external", "closed", "delayed", "reset"),
        "__copy__": ("plain", "spent", "copy-cursor", "external", "closed"),
        "__iter__": ("plain",), "__getitem__": ("plain", "write", "oob"),
        "__setitem__": ("plain", "write"), "__enter__": ("plain",), "__exit__": ("writeback",),
    }.items():
        for mode in modes:
            sets = ((basic,), (scalar,), (fortran,), (empty,), (narrow,), (wide,))
            if mode != "writeback":
                sets += ((basic, rhs_for_iter),)
            for operands in sets:
                case("nditer", member, *operands, mode=mode,
                     call=lambda args, member=member, mode=mode: iter_call(member, args, mode))

    debug_arrays = [(operand(np.arange(5, dtype=np.int8), "own"), "open"),
                    (scalar, "open"), (basic, "closed"),
                    (operand(np.arange(8, dtype=np.int64).reshape(2, 2, 2), "own"), "advanced")]
    for desc, mode in debug_arrays:
        case("nditer", "debug_print", desc, mode=mode, call=lambda args, mode=mode: debug_call(args[0], mode))

    write_jsonl(os.path.join(CORPUS, "iterator_protocols.jsonl"), CASES)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        main()
