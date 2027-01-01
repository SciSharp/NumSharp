using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Interop;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyArrayExchange(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string owner = parameters["owner"].GetString();
            string member = parameters["member"].GetString();
            string path = owner == "memmap" ? Path.GetTempFileName() : null;
            try
            {
                using NDScope scope = NDScope.Open();
                string variant = SurfNullableStr(parameters, "variant");
                object source = member == "ctypes" && variant == "wide-axis"
                    ? np.broadcast_to(NDArray.Scalar((byte)7), Shape.Vector(70_000)) : ExchangeSource(owner, path, variant);
                if (member == "ctypes" && variant == "temporal")
                    ((NDArray)source).SetAtIndex(new TimeDelta64Value(7), 0);
                if (parameters.ContainsKey("reverse"))
                    source = source switch
                    {
                        NDMaskedRecords records => records.__getitem__("::-1"),
                        NDMaskedArray parent => parent["::-1"],
                        NDArray array => array["::-1"],
                        _ => throw new InvalidOperationException(),
                    };
                NDMaskedArray masked = source as NDMaskedArray;
                NDArray data = masked?._data ?? (NDArray)source;
                if (member == "ctypes")
                    return DescribeCtypes(masked, data);
                if (member == "__array_namespace__")
                {
                    object version = parameters.TryGetValue("version", out JsonElement option) ? ExchangeVersion(option) : null;
                    Type result = masked is null ? data.__array_namespace__(api_version: version)
                        : masked.__array_namespace__(api_version: version);
                    return result == typeof(np) ? "numpy" : result.FullName;
                }
                if (member == "__array_interface__")
                {
                    using NDArrayInterface layout = masked is null ? data.__array_interface__ : masked.__array_interface__;
                    return FormattableString.Invariant($"{layout.version}:{layout.typestr}:{PyLiteral.Repr(layout.descr)}:{PyRepr(layout.shape)}:{PyRepr(layout.strides)}:{PythonBool(layout.data.read_only)}");
                }

                using NDArrayStruct structure = masked is null ? data.__array_struct__ : masked.__array_struct__;
                using NDArrayInterface reference = data.__array_interface__;
                return FormattableString.Invariant($"{structure.two}:{structure.nd}:{structure.typekind}:{structure.itemsize}:{structure.flags}:{PyRepr(structure.shape)}:{PyRepr(structure.strides)}:{PyLiteral.Repr(structure.descr)}:{PythonBool(structure.data == reference.data.pointer)}");
            }
            finally
            {
                if (path is not null)
                    File.Delete(path);
            }
        }

        private static object ExchangeVersion(JsonElement option) => option.ValueKind switch
        {
            JsonValueKind.Null => null,
            JsonValueKind.String => option.GetString(),
            JsonValueKind.Number => option.GetInt64(),
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            JsonValueKind.Array when option.GetArrayLength() == 0 => Array.Empty<object>(),
            _ => throw new InvalidOperationException("Unknown array namespace oracle argument."),
        };

        private static object ExchangeSource(string owner, string path, string variant)
        {
            if (owner == "ma.mrecords.MaskedRecords")
                return MetadataMaskedRecords();
            DType dtype;
            switch (variant)
            {
                case "packed":
                    dtype = np.dtype([new DTypeField("id", np.dtype(">i2"), 1),
                        new DTypeField("vec", np.dtype(DType.Single, [3]), 4)], itemsize: 18);
                    return np.rec.array(np.zeros(2, dtype), copy: false);
                case "overlap":
                    dtype = np.dtype([new DTypeField("a", DType.Int32), new DTypeField("b", DType.Int16, 2)]);
                    return np.rec.array(np.zeros(2, dtype), copy: false);
                case "packed-field": return MetadataRecords().field("y");
                case "empty": return np.empty(new Shape(0, 4), DType.Double);
                case "broadcast": return np.broadcast_to(np.array(new short[] { 2, 3 }), (4, 2));
                case "temporal": return np.empty(2, np.dtype("m8[3D]"));
                case "endian": return np.zeros(2, np.dtype([new DTypeField("swapped", np.dtype(">i4"))]))["swapped"];
                case "vstring": return np.array(new[] { "abc", "" }, dtype: np.dtypes.StringDType());
                default: return LifecycleSource(owner, path, variant == "scalar");
            }
        }

        private static NDRecArray MetadataRecords() => np.rec.fromarrays(
            [new short[] { 7, 8 }, new int[] { 3, 9 }], MetadataRecordType());

        private static DType MetadataRecordType() => np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int32)]);

        private static NDMaskedRecords MetadataMaskedRecords()
            => np.ma.mrecords.fromarrays([np.ma.array(new short[] { 7, 8 }, mask: new[] { true, false }),
                np.ma.array(new int[] { 3, 9 }, mask: new[] { true, true })], names: "x,y");

        private static string ApplyRecordMetadata(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string member = parameters["member"].GetString();
            if (parameters["owner"].GetString() == "record")
            {
                NDArray record = MetadataRecords().__getitem__(parameters["index"].GetInt32());
                return member switch
                {
                    "base" => PythonBool(np.shares_memory(record, record.@base)),
                    "data" => RecordMemoryViewText(record.data),
                    "real" => RecordArrayText(record.real, record),
                    "imag" => RecordArrayText(record.imag, record),
                    _ => RunArrayMetadata(record, member, path: null, parameters),
                };
            }

            NDMaskedRecords masked;
            if (parameters.TryGetValue("recordmask_layout", out JsonElement layout))
            {
                DType dtype = np.dtype([new DTypeField("x", np.dtype(DType.Int16, [2])),
                    new DTypeField("y", DType.Int32)]);
                masked = np.ma.mrecords.MaskedRecords(new Shape(ParseLongArray(layout), copy: false), dtype);
            }
            else
            {
                masked = MetadataMaskedRecords();
                if (parameters.ContainsKey("reverse"))
                    masked = (NDMaskedRecords)masked.__getitem__("::-1");
                if (parameters.ContainsKey("hard"))
                    masked.harden_mask();
            }
            return member switch
            {
                "base" => PythonBool(np.shares_memory(masked._data, masked.@base)),
                "baseclass" => masked.baseclass == typeof(NDRecArray) ? "recarray" : masked.baseclass.Name,
                "data" => RecordArrayText(masked.data, masked._data, same: false),
                "flags" => FormattableString.Invariant($"{masked.flags.num}"),
                "real" => RecordMaskedText(masked.real, masked),
                "imag" => RecordMaskedText(masked.imag, masked),
                "recordmask" => RecordValueText(masked.recordmask),
                "mask" => RecordValueText(masked.mask),
                "sharedmask" => PythonBool(masked.sharedmask),
                _ => RunArrayMetadata(masked, member, path: null, new Dictionary<string, JsonElement>()),
            };
        }

        private static string RecordValueText(NDArray value)
            => $"{PyLiteral.Repr(np.lib.format.dtype_to_descr(value.dtype))}:{PyRepr(value.shape)}:{PyRepr(value.strides)}:" +
                Convert.ToHexString(value.tobytes()).ToLowerInvariant();

        private static string RecordArrayText(NDArray result, NDArray source, bool? same = null)
        {
            string name = result is NDRecord ? "record" : result is NDRecArray ? "recarray" : "ndarray";
            return $"{name}:{PythonBool(same ?? ReferenceEquals(source, result))}:{PythonBool(np.shares_memory(source, result))}:" +
                RecordValueText(result);
        }

        private static string RecordMaskedText(NDMaskedRecords result, NDMaskedRecords source)
            => $"MaskedRecords:{PythonBool(ReferenceEquals(source, result))}:{PythonBool(np.shares_memory(source._data, result._data))}:" +
                $"{RecordValueText(result.data)}/{RecordValueText(result.mask)}";

        private static string RecordMemoryViewText(np.MemoryView data)
        {
            using (data)
                return $"buffer:{PyRepr(data.shape)}:{PyRepr(data.strides)}:{PythonBool(data.@readonly)}:" +
                    Convert.ToHexString(data.tobytes()).ToLowerInvariant();
        }
    }
}
