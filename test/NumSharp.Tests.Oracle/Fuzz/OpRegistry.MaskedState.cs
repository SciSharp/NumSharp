using System;
using System.Collections.Generic;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyMaskedState(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string layout = SurfStr(parameters, "layout");
            string member = SurfStr(parameters, "member");
            NDMaskedArray source = MaskedStateFixture(layout);
            if (member == "__getstate__")
                return DescribeMaskedState(source.__getstate__());
            if (member is "__reduce__" or "__reduce_ex__")
            {
                NDMaskedArrayReduction reduced = member == "__reduce__" ? source.__reduce__()
                    : source.__reduce_ex__(parameters["protocol"].GetInt32());
                if (reduced.State is null)
                    return reduced.Reconstructor + ":" + PythonBool(ReferenceEquals(reduced.Reconstruct(), np.ma.masked));
                string restored = layout is "records-subarray" or "records-aligned" ? "" : ":" + DescribeMaskedStateValue(reduced.Reconstruct());
                return $"{reduced.Reconstructor}:{MaskedStateType(reduced.Subtype)}:{MaskedStateType(reduced.BaseClass)}:" +
                       DescribeMaskedState(reduced.State) + restored;
            }

            NDMaskedArrayState state = source.__getstate__();
            string variant = SurfNullableStr(parameters, "variant");
            state = variant switch
            {
                "invalid-data" => state with { Data = state.Data with { Bytes = state.Data.Bytes[..^1] } },
                "invalid-mask" => state with { Mask = state.Mask[..^1] },
                "version" => state with { Version = 700 },
                _ => state,
            };
            NDMaskedArray target = variant switch
            {
                "no-mask" => np.ma.array(np.array(new[] { 11 })),
                "existing-fill" or "shared-fill" => np.ma.array(np.array(new[] { 11 }), mask: new[] { true }, fill_value: 90, hard_mask: true),
                _ when source is NDMaskedConstant => source,
                _ when source is NDMaskedRecords => new NDMaskedRecords(np.empty(0, DType.SByte), np.empty(0, DType.Boolean)),
                _ => new NDMaskedArray(np.empty(0, DType.SByte), np.empty(0, DType.Boolean), fill_value: null),
            };
            NDArray oldData = target._data, oldMask = target._mask, oldFill = target._fill_value;
            NDMaskedArray child = variant == "shared-fill" ? (NDMaskedArray)target[":"] : null;
            try
            {
                target.__setstate__(state);
                string result = DescribeMaskedStateValue(target);
                if (child is not null)
                    result += ":" + PythonBool(ReferenceEquals(target._fill_value, child._fill_value)) + ":" + DescribeMaskedStateValue(child);
                return result;
            }
            finally
            {
                if (!ReferenceEquals(oldData, target._data))
                    target._data.Dispose();
                if (!ReferenceEquals(oldMask, target._mask))
                    target._mask?.Dispose();
                if (!ReferenceEquals(oldFill, target._fill_value))
                    target._fill_value?.Dispose();
            }
        }

        private static NDMaskedArray MaskedStateFixture(string layout)
        {
            switch (layout)
            {
                case "constant": return np.ma.masked;
                case "regular-f": return np.ma.array(np.arange(6, dtype: DType.Int16).reshape(2, 3).T);
                case "regular-scalar": return np.ma.array(np.array(3.0), mask: true);
                case "string-f": return np.ma.array(np.array(new[,] { { "a", "b" }, { "cd", "" } }, np.dtype("T")).T,
                    mask: new bool[,] { { true, false }, { false, true } }, fill_value: "?");
                case "regular-endian":
                {
                    NDArray data = np.array(new short[] { 300, 400 });
                    DType swapped = np.dtype(">i2");
                    if (!swapped.isnative)
                    {
                        data.byteswap(inplace: true);
                        data.Storage.SetByteOrderForCopy(swapped);
                    }
                    return np.ma.array(data, mask: new[] { false, true });
                }
                case "regular-structured":
                {
                    DType dtype = np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int32)]);
                    NDArray data = np.rec.fromrecords(new[] { (1, 2), (3, 4) }, dtype);
                    NDArray mask = np.rec.fromrecords(new[] { (true, false), (false, true) }, NDRecordMask.MaskRecordType(dtype));
                    return np.ma.array(data, mask: mask);
                }
            }
            if (layout.StartsWith("records", StringComparison.Ordinal))
                return MaskedStateRecordFixture(layout);
            NDMaskedArray source = np.ma.array(np.array(new short[] { 2, 4, 8 }), mask: new[] { true, false, false },
                fill_value: 18, hard_mask: true);
            return layout == "regular-reverse" ? (NDMaskedArray)source["::-1"] : source;
        }

        private static NDMaskedArray MaskedStateRecordFixture(string layout)
        {
            if (layout == "records-f")
            {
                DType dtype = np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int32)]);
                NDMaskedRecords records = np.ma.mrecords.MaskedRecords(new Shape(3, 2), dtype, buf: new byte[36], strides: [6L, 18L]);
                NDRecArray data = records.data;
                np.copyto(data["x"], np.arange(2, 8, dtype: DType.Int16).reshape(3, 2));
                np.copyto(data["y"], np.arange(20, 26, dtype: DType.Int32).reshape(3, 2));
                records._mask["x"][0, 1] = true;
                return records;
            }
            DType descriptor = layout switch
            {
                "records-subarray" => np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", np.dtype(DType.Int32, [2L]))]),
                "records-aligned" => np.dtype([new DTypeField("x", DType.SByte), new DTypeField("y", DType.Int32)], align: true),
                "records-title" => np.dtype([new DTypeField("x", DType.Int16, title: "primary"), new DTypeField("y", DType.Int32)]),
                _ => null,
            };
            if (descriptor is not null)
                return np.ma.mrecords.MaskedRecords(2, descriptor, buf: new byte[2 * descriptor.itemsize]);
            NDMaskedRecords value = np.ma.mrecords.fromarrays([
                np.ma.array(np.array(new short[] { 2, 4, 8 }), mask: new[] { true, false, false }),
                np.array(new[] { 3, 5, 9 }),
            ], names: "x,y");
            if (layout == "records-bool")
                return (NDMaskedRecords)value.__eq__(value);
            value._fill_value = NDRecordMask.TypedRecordFill(value.dtype, (30, 40));
            value.harden_mask();
            return layout switch
            {
                "records-reverse" => (NDMaskedRecords)value["::-1"],
                "records-scalar" => (NDMaskedRecords)value[0],
                "records-empty" => (NDMaskedRecords)value[":0"],
                _ => value,
            };
        }

        private static string DescribeMaskedState(NDMaskedArrayState state)
        {
            NDMaskedArrayState.ArrayPayload data = state.Data;
            string payload = data.DType.kind == 'T' ? PyLiteral.Repr(new List<object>(data.StringValues.ToArray())) : StateHex(data.Bytes.Span);
            NDMaskedArrayState.ArrayPayload fill = state.FillValue;
            string fillString = fill is null ? "None" : $"{MaskedStateDType(fill.DType)}:{PyRepr(fill.Shape.Dimensions)}:" +
                $"{PyRepr(StateStrides(fill))}:{(fill.DType.kind == 'T' ? PyLiteral.Repr(new List<object>(fill.StringValues.ToArray())) : StateHex(fill.Bytes.Span))}";
            return $"{state.Version}:{MaskedStateDType(data.DType)}:{PyRepr(data.Shape.Dimensions)}:{PythonBool(data.FortranOrder)}:" +
                   $"{payload}:{StateHex(state.Mask.Span)}:{fillString}";
        }

        private static long[] StateStrides(NDMaskedArrayState.ArrayPayload payload)
            => Shape.FillByteStrides(payload.Shape.dimensions, payload.DType.itemsize, payload.FortranOrder);

        private static string DescribeMaskedStateValue(NDMaskedArray value)
            => $"{MaskedStateType(value.GetType())}:{MaskedStateArrayText(value._data)}:{MaskedStateArrayText(value._mask)}:" +
               $"{MaskedStateArrayText(value._fill_value)}:{PythonBool(value.hardmask)}:{PythonBool(value.sharedmask)}";

        private static string MaskedStateArrayText(NDArray value)
        {
            if (value is null)
                return "None";
            string data = value.dtype.kind == 'T' ? NDPyObject.Repr(np.ravel(value).tolist()) : StateHex(value.tobytes());
            return $"{MaskedStateDType(value.dtype)}:{PyRepr(value.shape)}:{PyRepr(value.strides)}:{data}";
        }

        private static string MaskedStateDType(DType dtype) => dtype.kind == 'T' ? dtype.ToString()
            : PyLiteral.Repr(dtype.RecordLayout is null ? (object)dtype.str : np.lib.format.dtype_to_descr(dtype));

        private static string MaskedStateType(Type type) => type == typeof(NDMaskedRecords) ? "MaskedRecords"
            : type == typeof(NDMaskedArray) ? "MaskedArray" : type == typeof(NDMaskedConstant) ? "MaskedConstant"
            : type == typeof(NDRecArray) ? "recarray" : "ndarray";

        private static string StateHex(ReadOnlySpan<byte> bytes) => Convert.ToHexString(bytes).ToLowerInvariant();
    }
}
