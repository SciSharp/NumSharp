"""Direct NumPy 2.5.4 evidence for business-day membership."""

from pathlib import Path
import warnings

import numpy as np

from gen_surface_oracle import CASES, CORPUS, emit, kinds_of, operand, write_jsonl


def call(layout, operands=(), **params):
    def run(arrays):
        if "literal" in params:
            dates = params["literal"]
        else:
            dates = arrays[0].astype("T") if params.get("string_dates") else arrays[0].view(params["dtype"])
            if params.get("date_scalar"):
                dates = dates[()]
            if params.get("packed_dates"):
                width, offset = (9, 0) if params.get("packed_aligned_stride") else (10, 1)
                field = np.zeros(dates.shape, dtype=f"V{width}").getfield(dates.dtype, offset)
                field[...] = arrays[0].view(dates.dtype.newbyteorder("="))
                dates = field[::8] if params.get("packed_aligned_stride") else field
            if params.get("matrix"):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", PendingDeprecationWarning)
                    dates = np.asmatrix(dates)
        kwargs = {key: params[key] for key in ("weekmask", "holidays") if key in params}
        if params.get("calendar"):
            kwargs["busdaycal"] = np.busdaycalendar("1111111")
        if "invalid_calendar" in params:
            kwargs["busdaycal"] = params["invalid_calendar"]
        if params.get("null_calendar"):
            kwargs["busdaycal"] = None
        if params.get("null_out"):
            kwargs["out"] = None
        if params.get("out_array"):
            kwargs["out"] = arrays[-1]
            if "out_dtype" in params:
                kwargs["out"] = kwargs["out"].view(params["out_dtype"])
        if "raw_output" in params:
            dtype = np.dtype(params["raw_output"])
            if params.get("opaque_overlap"):
                kwargs["out"] = dates[::-1].view(dtype)
            elif dtype.itemsize == 0 or dtype.hasobject:
                kwargs["out"] = np.empty(dates.shape, dtype=dtype)
            else:
                payload = bytearray(b"\xaa" * (dates.size * dtype.itemsize))
                kwargs["out"] = np.ndarray(dates.shape, dtype=dtype, buffer=payload)
        before = kwargs["out"].tobytes() if params.get("preserve_out_on_error") else None
        try:
            result = np.is_busday(dates, **kwargs)
        except TypeError:
            if before is not None and kwargs["out"].tobytes() != before:
                raise RuntimeError("np.is_busday modified out after refusing the input cast")
            raise
        if (params.get("out_array") or "raw_output" in params) and result is not kwargs["out"]:
            raise RuntimeError("np.is_busday did not return its supplied out")
        if params.get("matrix") and "out" not in kwargs and not isinstance(result, np.matrix):
            raise RuntimeError("np.is_busday did not allocate a matrix for a matrix input")
        return np.frombuffer(result.tobytes(), dtype="uint8") if "raw_output" in params else result

    emit("business_days", "is_busday", layout, list(operands), params, "array", run)


def main():
    if np.__version__ != "2.5.4":
        raise RuntimeError(f"NumPy 2.5.4 is required, found {np.__version__}")
    dates = np.array([-(1 << 63), -8, -7, -6, -5, -4, -3, -2, -1, 0, 19814, 19815], dtype="int64").reshape(3, 4)
    layouts = ["c", "f", "c_offset", "reversed", "strided_neg", "bcast", "empty"]
    for layout, desc in kinds_of(dates, layouts):
        for weekmask in ("1111100", "Sun Mon Tue Thu Sat", "1111111", "0000010"):
            call(f"{layout}:{weekmask}", [desc], dtype="M8[D]", weekmask=weekmask,
                 holidays=["1969-12-26", "NaT", "2024-04-01", "2024-04-01"])

    data = operand(dates, "c")[1]
    for dtype in ("M8[Y]", "M8[M]", "M8[W]", "M8[2D]", "M8[h]", "M8[ns]", "m8[D]", "int64"):
        call(f"unit:{dtype}", [data], dtype=dtype)
    for literal in (None, "2024-04-01", "NaT", ["2024-04-01", "2024-04-06", "NaT"], [None], [0, 1]):
        call("literal", literal=literal)
    day_or_ns = operand(np.array(19814 * 86_400_000_000_000, dtype="int64"), "c")[1]
    call("scalar-time", [day_or_ns], dtype="M8[ns]", date_scalar=True)
    call("array-time", [day_or_ns], dtype="M8[ns]")
    call("all-week", [data], dtype="M8[D]", calendar=True)
    call("no-weekdays", [data], dtype="M8[D]", weekmask="0000000")
    edge_dates = operand(np.array([-2**63, -2**63 + 1, -2**63 + 2, -2**63 + 3, -2**63 + 4, 2**63 - 1], dtype="int64"), "c")[1]
    call("boundary-ticks", [edge_dates], dtype="M8[D]")
    call("boundary-holidays", [edge_dates], dtype="M8[D]", weekmask="Sat",
         holidays=[-2**63 + 1, -2**63 + 2, -2**63 + 3])
    call("calendar-conflict", [data], dtype="M8[D]", calendar=True, weekmask="1111111")
    call("weekmask-before-conflict", [data], dtype="M8[D]", calendar=True, weekmask="Bad")
    call("weekmask-before-holidays", [data], dtype="M8[D]", weekmask="Bad", holidays=None)
    call("holidays-before-calendar", [data], dtype="M8[D]", holidays=["junk"], invalid_calendar="bad")
    call("holidays-before-conflict", [data], dtype="M8[D]", holidays=["junk"], calendar=True)
    call("null-calendar", [data], dtype="M8[D]", null_calendar=True)
    call("null-weekmask", [data], dtype="M8[D]", weekmask=None)
    call("null-holidays", [data], dtype="M8[D]", holidays=None)
    call("null-output", [data], dtype="M8[D]", null_out=True)

    for dtype in ("bool", "int8", "float64"):
        for layout, desc in kinds_of(np.zeros(dates.shape, dtype=dtype), ["c", "f", "c_offset", "strided_neg", "readonly"]):
            call(f"out:{layout}:{dtype}", [data, desc], dtype="M8[D]", out_array=True)
    for shape in ((2, 3, 4), (2, 2), (3, 1), (1, 4), (), (4,)):
        desc = operand(np.zeros(shape, dtype="bool"), "c")[1]
        call(f"out:{shape}", [data, desc], dtype="M8[D]", out_array=True)
    readonly = operand(np.zeros(dates.shape, dtype="bool"), "readonly")[1]
    wrongshape = operand(np.zeros(2, dtype="int64"), "c")[1]
    call("readonly-before-cast", [data, readonly], dtype="int64", out_array=True)
    call("reference-before-readonly", [data, readonly], string_dates=True, out_array=True)
    call("reference-before-zero-width", [data], string_dates=True, raw_output="V0")
    call("broadcast-before-input-cast", [data, wrongshape], dtype="int64", out_array=True)
    call("broadcast-before-output-cast", [data, wrongshape], dtype="M8[D]", out_array=True, out_dtype="M8[D]")
    for dtype in ("V0", "V1", "V3", "m8[D]", "m8[3h]", ">m8[h]", "T"):
        call(f"raw-out:{dtype}", [data], dtype="M8[D]", raw_output=dtype)
    call("opaque-overlap", [data], dtype="M8[D]", raw_output="V8", opaque_overlap=True)
    for dtype in ("M8[D]", ">M8[D]", "M8[W]", ">M8[W]"):
        call(f"packed:{dtype}", [data], dtype=dtype, packed_dates=True)
    packed_owner = operand(np.arange(32, dtype="int64"), "c")[1]
    sentinel = operand(np.full(4, 99.0), "c")[1]
    call("packed-invalid-cast-keeps-out", [packed_owner, sentinel], dtype="M8[h]", packed_dates=True,
         packed_aligned_stride=True, out_array=True, preserve_out_on_error=True)
    call("matrix", [data], dtype="M8[D]", matrix=True)
    write_jsonl(Path(CORPUS) / "is_busday.jsonl", CASES)


if __name__ == "__main__":
    main()
