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
    write_jsonl(Path(CORPUS) / "runtime_metadata.jsonl", CASES)


if __name__ == "__main__":
    main()
