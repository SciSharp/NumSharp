"""Direct NumPy 2.5.4 evidence for AxisError and Array API inspection."""

from pathlib import Path

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, write_jsonl


def case(owner, member, layout, call, **params):
    emit("runtime_metadata", "runtime_metadata", layout, [],
         {"api": f"{owner}.{member}", **params}, "text", lambda _: call())


def axis_error(member, params):
    if "message" in params:
        error = np.exceptions.AxisError(params["message"])
    else:
        error = np.exceptions.AxisError(params["axis"], params["ndim"], params.get("prefix"))
    if "set_axis" in params:
        error.axis = params["set_axis"]
    if "set_ndim" in params:
        error.ndim = params["set_ndim"]
    return repr(error.__str__() if member == "__str__" else getattr(error, member))


def kind_arg(value):
    return tuple(map(kind_arg, value["tuple"])) if isinstance(value, dict) else value


def inspect(member, params):
    call = getattr(np.__array_namespace_info__(), member)
    kwargs = {key: kind_arg(params[key]) for key in ("device", "kind") if key in params}
    if params.get("clear_previous"):
        call(**kwargs).clear()
    result = call(**kwargs)
    if member in ("dtypes", "default_dtypes"):
        return ";".join(f"{k}:dtype:{v.name}" if isinstance(v, np.dtype) else f"{k}:class:{v.__name__}"
                        for k, v in result.items())
    return repr(result)


def dtype_protocol(member, descriptor, count=None, array_count=False, masked_count=False,
                   large_masked_count=False, masked_constant=False):
    dtype = np.dtype([]) if descriptor == "empty record" else np.dtype(descriptor)
    if member == "__bool__":
        return repr(dtype.__bool__())
    if array_count:
        count = np.array(count["array"], dtype=count["dtype"])
    if large_masked_count:
        count = np.array(2**63, dtype="uint64")
    if masked_count:
        count = np.ma.array(count, mask=True)
    if masked_constant:
        count = np.ma.masked

    def signature(d):
        text = f"{d.str}:{d.itemsize}:{','.join(map(str, d.shape))}"
        return text + ";" + signature(d.subdtype[0]) if d.subdtype else text

    return signature(getattr(dtype, member)(count))


def main():
    if np.__version__ != "2.5.4":
        raise RuntimeError(f"NumPy 2.5.4 is required, found {np.__version__}")
    for layout, params in (
        ("negative", {"axis": -3, "ndim": 2}), ("zero-rank", {"axis": 1, "ndim": 0}),
        ("named", {"axis": 5, "ndim": 4, "prefix": "destination"}),
        ("empty-prefix", {"axis": 2, "ndim": 2, "prefix": ""}),
        ("message", {"message": "Axis outside array\nSecond line"}), ("null-message", {"message": None}),
        ("edited", {"axis": -3, "ndim": 2, "prefix": "axis1", "set_axis": 7, "set_ndim": 3}),
        ("cleared-rank", {"axis": -3, "ndim": 2, "set_ndim": None}),
        ("cleared", {"axis": -3, "ndim": 2, "prefix": "axis1", "set_axis": None, "set_ndim": None}),
    ):
        for member in ("axis", "ndim", "__str__"):
            case("exceptions.AxisError", member, layout,
                 lambda member=member, params=params: axis_error(member, params), **params)

    variants = {
        "capabilities": ({}, {"clear_previous": True}),
        "default_device": ({},),
        "devices": ({},),
        "default_dtypes": ({}, {"device": "cpu", "clear_previous": True}, {"device": "cuda"}),
        "dtypes": (
            {}, {"device": "cpu", "clear_previous": True}, {"device": "CPU"},
            *({"kind": kind} for kind in ("bool", "signed integer", "unsigned integer", "integral",
                                          "real floating", "complex floating", "numeric", "unknown", ["bool"], 3)),
            {"kind": {"tuple": []}}, {"kind": {"tuple": ["bool"]}},
            {"kind": {"tuple": ["real floating", "bool", "numeric"]}},
            {"kind": {"tuple": ["bool", {"tuple": ["complex floating", None]}]}},
            {"kind": {"tuple": ["bool", "oops"]}},
        ),
    }
    for member, cases in variants.items():
        for index, params in enumerate(cases):
            case("__array_namespace_info__", member, f"{member}-{index}",
                 lambda member=member, params=params: inspect(member, params), **params)

    descriptors = ("i4", "S", "S2", ">U", "V0", "T", "M8[D]", "(2,)i2", "(0,)i2", "i2,f4", "empty record")
    for descriptor in descriptors:
        case("dtype", "__bool__", descriptor, lambda: dtype_protocol("__bool__", descriptor), descriptor=descriptor)
        for member in ("__mul__", "__rmul__"):
            for count in (0, 1, 3, -1, 2**31):
                case("dtype", member, f"{descriptor}:{count}", lambda: dtype_protocol(member, descriptor, count),
                     descriptor=descriptor, count=count, **({"check_operator": True} if 0 <= count <= 3 else {}))

    for member in ("__mul__", "__rmul__"):
        for count in (True, False, None, 2.5, "3", [3], 2**63, -2**63 - 1, 2**30):
            case("dtype", member, "index-protocol", lambda: dtype_protocol(member, "i4", count),
                 descriptor="i4", count=count)
        for count in ({"array": 3, "dtype": "int64"}, {"array": [3], "dtype": "int64"}):
            case("dtype", member, "index-array", lambda: dtype_protocol(member, "i4", count, array_count=True),
                 descriptor="i4", count=count, array_count=True)
        for count in ({"array": 3, "dtype": "int64"}, {"array": 3, "dtype": "float64"}, {"array": [3], "dtype": "int64"}):
            case("dtype", member, "masked-index-array",
                 lambda: dtype_protocol(member, "i4", count, array_count=True, masked_count=True),
                 descriptor="i4", count=count, array_count=True, masked_count=True)
        case("dtype", member, "large-masked-index",
             lambda: dtype_protocol(member, "i4", masked_count=True, large_masked_count=True),
             descriptor="i4", count=None, masked_count=True, large_masked_count=True)
        case("dtype", member, "masked-constant", lambda: dtype_protocol(member, "i4", masked_constant=True),
             descriptor="i4", count=None, masked_constant=True)

    for descriptor in ("float16", "float32", "float64", "complex64", "complex128", ">f4", "int32"):
        case("finfo", "__str__", descriptor, lambda: str(np.finfo(descriptor)), descriptor=descriptor)
    for descriptor in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", ">i4", "float64"):
        case("iinfo", "key", descriptor, lambda: np.iinfo(descriptor).key, descriptor=descriptor)
        case("iinfo", "__str__", descriptor, lambda: str(np.iinfo(descriptor)), descriptor=descriptor)
    write_jsonl(Path(CORPUS) / "runtime_metadata.jsonl", CASES)


if __name__ == "__main__":
    main()
