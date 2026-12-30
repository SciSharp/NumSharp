using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyMaskedRecords(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string member = parameters["member"].GetString();
            string name = member[(member.LastIndexOf('.') + 1)..];
            string source = parameters["source"].GetString();
            using NDScope scope = NDScope.Open();
            if (source is "not-structured" or "no-data" or "no-mask")
            {
                DType dtype = source switch
                {
                    "no-data" => np.dtype([new DTypeField("_mask", DType.Boolean)]),
                    "no-mask" => np.dtype([new DTypeField("_data", DType.Int32)]),
                    _ => DType.Int32,
                };
                return MaskedRecordState(np.ma.fromflex(np.zeros(3, dtype)));
            }
            if (source == "record-mask-cast")
                return FlexRecordMaskCastCase(parameters);
            if (source is "packed-nested" or "packed-subarray")
                return PackedNestedFlexCase(source);
            if (source.StartsWith("packed-", StringComparison.Ordinal))
                return PackedFlexFieldCase(source, parameters);
            if (source == "subarray-fill")
            {
                DType descriptor = np.dtype([new DTypeField("samples", np.dtype(DType.Int16, [2L]))]);
                NDArray data = np.rec.fromrecords(new[] { ValueTuple.Create(new[] { 1, 2 }), ValueTuple.Create(new[] { 3, 4 }) }, descriptor);
                NDArray flags = np.rec.fromrecords(new[] { ValueTuple.Create(new[] { true, false }), ValueTuple.Create(new[] { false, true }) },
                    NDRecordMask.MaskRecordType(descriptor));
                NDArray fill = parameters.ContainsKey("empty_fill") ? np.empty(Shape.Vector(0), descriptor) :
                    np.rec.fromrecords(new[] { ValueTuple.Create(new[] { 10, 20 }), ValueTuple.Create(new[] { 30, 40 }) }, descriptor);
                return PackedRecordText(np.ma.array(data, mask: flags).filled(fill));
            }
            NDMaskedArray array = MaskedRecordsSource(source, parameters.ContainsKey("hard"));
            object value = ReadOptionalRecordArgument(parameters, "value");
            switch (name)
            {
                case "toflex":
                    return PackedRecordText(array.toflex());
                case "torecords":
                    return PackedRecordText(array.torecords());
                case "fromflex":
                {
                    using NDArray packed = parameters.ContainsKey("padded") ? PaddedFlex() : array.toflex();
                    NDMaskedArray unpacked = np.ma.fromflex(packed);
                    if (parameters.ContainsKey("mutate"))
                    {
                        unpacked._data[1] = 14;
                        unpacked._mask[0] = false;
                        string prefix = $"{packed["_data"][1].GetInt32()}:{NDPyObject.Repr(packed["_mask"][0].GetBoolean())}:";
                        packed.Dispose();
                        return prefix + MaskedRecordState(unpacked);
                    }
                    return $"{MaskedRecordState(unpacked)}:{NDPyObject.Repr(np.shares_memory(unpacked._data, packed))}:" +
                        NDPyObject.Repr(np.shares_memory(unpacked._mask, packed));
                }
                case "flatten_structured_array":
                    return parameters.ContainsKey("masked") ? MaskedRecordState(np.ma.flatten_structured_array(array))
                        : PackedRecordText(np.ma.flatten_structured_array(array._data));
                case "__setmask__":
                    array.__setmask__(value, copy: parameters.ContainsKey("copy"));
                    return MaskedRecordState(array);
            }
            NDMVoid row = (NDMVoid)array[0];
            object key = ReadOptionalRecordArgument(parameters, "key");
            switch (name)
            {
                case "__len__":
                    return row.__len__().ToString(CultureInfo.InvariantCulture);
                case "__iter__":
                {
                    List<object> values = new();
                    using IEnumerator<object> items = row.__iter__();
                    while (items.MoveNext())
                        values.Add(items.Current is NDArray item ? item.item() : null);
                    return NDPyObject.Repr(values);
                }
                case "__getitem__":
                    return row.__getitem__(key) is NDArray selected ? PackedRecordText(selected) : "masked";
                case "__setitem__":
                    row.__setitem__(key, 8);
                    return MaskedRecordState(array);
                case "__repr__":
                    return row.__repr__();
                case "__str__":
                    return row.__str__();
                case "filled":
                    return PackedRecordText(row.filled(value));
                case "tolist":
                    return PyLiteral.Repr(new PyTuple(new List<object>(row.tolist())));
                default:
                    throw new InvalidOperationException($"Unknown masked record protocol: {member}.");
            }
        }

        private static string FlexRecordMaskCastCase(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            DType data = parameters["data_kind"].GetString() switch
            {
                "one" => np.dtype([new DTypeField("x", DType.Int32)]),
                "two" => np.dtype([new DTypeField("x", DType.Int32), new DTypeField("y", DType.Int32)]),
                "empty-data" => np.dtype(Array.Empty<DTypeField>()),
                "nested" => np.dtype([new DTypeField("x", DType.Int32),
                    new DTypeField("nested", np.dtype([new DTypeField("a", DType.Int32)]))]),
                "nested-only" => np.dtype([new DTypeField("nested", np.dtype(
                    [new DTypeField("a", DType.Int32), new DTypeField("b", DType.Int32)]))]),
                "subarray" => np.dtype([new DTypeField("x", np.dtype(DType.Int32, [2L]))]),
                "subarray-and-bool" => np.dtype([new DTypeField("x", np.dtype(DType.Int32, [2L])),
                    new DTypeField("y", DType.Boolean)]),
                "nested-subarray" => np.dtype([new DTypeField("x", np.dtype(np.dtype(
                    [new DTypeField("a", DType.Int32), new DTypeField("b", DType.Int32)]), [2L]))]),
                _ => DType.Int32,
            };
            int count = parameters["mask_fields"].GetInt32();
            string maskKind = parameters.TryGetValue("mask_kind", out JsonElement maskKindValue)
                ? maskKindValue.GetString()
                : null;
            DTypeField[] fields = new DTypeField[count];
            for (int i = 0; i < count; i++)
                fields[i] = new DTypeField($"m{i}", DType.Boolean);
            if (maskKind == "subarray-record")
                fields[0] = new DTypeField("m0", np.dtype(np.dtype([new DTypeField("l", np.dtype(">f4"))]), [1L]));
            else if (maskKind == "record")
                fields[0] = new DTypeField("m0", np.dtype([new DTypeField("l", np.dtype(">f4")),
                    new DTypeField("r", np.dtype("S3"))]));
            DType dtype = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("_data", data),
                new DTypeField("_mask", np.dtype(fields))]);
            JsonElement dims = parameters["dims"];
            long[] shape = new long[dims.GetArrayLength()];
            for (int i = 0; i < shape.Length; i++)
                shape[i] = dims[i].GetInt64();
            NDArray records = np.zeros(new Shape(shape, copy: false), dtype);
            if (count != 0 && records.size != 0)
            {
                if (maskKind is not null)
                    records["_mask"]["m0"]["l"].fill(2f);
                else
                    records["_mask"][$"m{count - 1}"].SetAtIndex(true, 0);
            }
            NDArray input = parameters["record_scalar"].GetBoolean() ? records[0] : records;
            NDMaskedArray result = np.ma.fromflex(input);
            return $"{MaskedRecordState(result)}:{NDPyObject.Repr(np.shares_memory(result._data, records))}:" +
                NDPyObject.Repr(np.shares_memory(result._mask, records));
        }

        private static string PackedFlexFieldCase(string source, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            DType dtype = np.dtype(source switch
            {
                "packed-swapped" => ">i4",
                "packed-bytes" => "S3",
                "packed-unicode" => "U1",
                _ => "i4",
            });
            DType descriptor = np.dtype([new DTypeField("_data", dtype), new DTypeField("_mask", DType.Boolean)]);
            NDArray packed = np.rec.fromrecords(new[] { (5, true), (7, false), (9, false), (11, true) }, descriptor).reshape(2, 2);
            NDArray view = parameters.ContainsKey("reverse") ? packed.T["::-1"] : packed;
            bool readOnly = parameters.ContainsKey("readonly");
            if (readOnly)
                view.flags.writeable = false;

            NDMaskedArray rebuilt = np.ma.fromflex(view);
            using NDArray data = rebuilt.data;
            using NDArray mask = rebuilt.mask;
            string info = $"{NDPyObject.Repr(data.strides)}:{NDPyObject.Repr(mask.strides)}:{NDPyObject.Repr(data.flags.aligned)}:" +
                $"{NDPyObject.Repr(data.flags.writeable)}:{NDPyObject.Repr(mask.flags.writeable)}:" +
                $"{NDPyObject.Repr(np.shares_memory(data, packed))}:{NDPyObject.Repr(np.shares_memory(mask, packed))}:" +
                NDPyObject.Repr(np.shares_memory(data, mask));
            if (readOnly)
                np.copyto(data, 6);
            data[1, 1] = 3;
            mask[0, 0] = false;
            return $"{info}:{MaskedRecordState(rebuilt)}:{PackedRecordText(packed)}:{PackedRecordText(data.copy('K'))}:" +
                PackedRecordText(rebuilt.filled(8));
        }

        private static string PackedNestedFlexCase(string source)
        {
            NDArray data;
            NDArray mask;
            if (source == "packed-nested")
            {
                DType inner = np.dtype([new DTypeField("x", np.dtype(">i2")), new DTypeField("y", DType.Byte)]);
                DType dtype = np.dtype([new DTypeField("a", DType.Int32), new DTypeField("b", inner)]);
                data = np.rec.fromrecords(new[] { (11, (22, 33)), (44, (55, 66)) }, dtype);
                mask = np.rec.fromrecords(new[] { (false, (true, false)), (true, (false, false)) }, NDRecordMask.MaskRecordType(dtype));
            }
            else
            {
                DType dtype = np.dtype([new DTypeField("tile", np.dtype(DType.Int32, [2L])), new DTypeField("tag", DType.Int16)]);
                data = np.rec.fromrecords(new[] { (new[] { 11, 22 }, 33), (new[] { 44, 55 }, 66) }, dtype);
                mask = np.rec.fromrecords(new[] { (new[] { false, true }, false), (new[] { true, false }, false) },
                    NDRecordMask.MaskRecordType(dtype));
            }

            NDArray packed = np.ma.array(data, mask: mask).toflex();
            NDMaskedArray rebuilt = np.ma.fromflex(packed["::-1"]);
            NDArray leaf;
            if (source == "packed-nested")
            {
                leaf = rebuilt._data["b"]["x"];
                leaf[1] = 91;
                rebuilt._mask["b"]["x"][0] = true;
            }
            else
            {
                leaf = rebuilt._data["tile"];
                leaf[1, 1] = 91;
                rebuilt._mask["tile"][0, 0] = false;
            }
            return $"{NDPyObject.Repr(leaf.strides)}:{NDPyObject.Repr(np.shares_memory(leaf, packed))}:" +
                $"{MaskedRecordState(rebuilt)}:{PackedRecordText(packed)}:{PackedRecordText(leaf.copy('K'))}";
        }

        private static NDArray PaddedFlex()
        {
            DType descriptor = np.dtype([new DTypeField("_data", DType.Int32, offset: 0),
                new DTypeField("_mask", DType.Boolean, offset: 4)], itemsize: 8);
            NDArray packed = np.zeros(Shape.Vector(2), descriptor);
            packed["_data"] = np.array(new[] { 5, 7 });
            packed["_mask"] = np.array(new[] { true, false });
            return packed;
        }

        private static NDMaskedArray MaskedRecordsSource(string source, bool hard)
        {
            if (source == "vector")
                return np.ma.array(np.array(new byte[] { 5, 7 }), mask: new[] { true, false });
            if (source == "scalar")
                return np.ma.array(NDArray.Scalar(5), mask: true);
            if (source is "i8-u8" or "u8-range" or "i4-U1" or "no-fields")
            {
                NDArray input = source switch
                {
                    "i8-u8" => np.rec.fromrecords(new[] { (9007199254740993L, 5UL) }, np.dtype("i8,u8")),
                    "u8-range" => np.rec.fromrecords(new[] { (9223372036854775810UL, 5UL) }, np.dtype("u8,u8")),
                    "i4-U1" => np.rec.fromrecords(new[] { (123, "x") }, np.dtype("i4,U1")),
                    _ => np.zeros(Shape.Vector(2), np.dtype(Array.Empty<DTypeField>())),
                };
                return np.ma.array(input);
            }
            if (source == "nested")
            {
                DType nested = np.dtype([new DTypeField("outer", np.dtype([new DTypeField("a", DType.Int16), new DTypeField("b", DType.Int16)]))]);
                NDArray values = np.rec.fromrecords(new[] { ValueTuple.Create((1, 2)) }, nested);
                NDArray flags = np.rec.fromrecords(new[] { ValueTuple.Create((true, false)) }, NDRecordMask.MaskRecordType(nested));
                return np.ma.array(values, mask: flags);
            }
            if (source == "temporal")
            {
                NDArray values = np.rec.fromrecords(new[] { (1, 19723L, long.MinValue, -1L) }, np.dtype("i2,M8[D],M8[D],m8[s]"));
                NDArray flags = np.rec.fromrecords(new[] { (true, false, false, false) }, np.dtype("?,?,?,?"));
                return np.ma.array(values, mask: flags);
            }
            if (source is "subarray" or "swapped-subarray")
            {
                DType subarray = np.dtype([new DTypeField("a", np.dtype(np.dtype(source == "subarray" ? "i2" : ">i2"), [2L]))]);
                NDArray values = np.rec.fromrecords(new[] { ValueTuple.Create(new[] { 1, 2 }) }, subarray);
                NDArray flags = np.rec.fromrecords(new[] { ValueTuple.Create(new[] { true, true }) }, NDRecordMask.MaskRecordType(subarray));
                return np.ma.array(values, mask: flags);
            }
            NDArray data = np.rec.fromrecords(new[] { (1, 2), (3, 4) }, np.dtype("i2,i2"));
            NDArray mask = np.rec.fromrecords(new[] { (true, false), (false, false) }, np.dtype("?,?"));
            if (source == "transposed")
            {
                data = data.reshape(1, 2).T;
                mask = mask.reshape(1, 2).T;
            }
            else if (source == "empty")
            {
                data = data[":0"];
                mask = mask[":0"];
            }
            return np.ma.array(data, mask: mask, hard_mask: hard);
        }

        private static string MaskedRecordState(NDMaskedArray array)
            => PackedRecordText(array._data) + "/" + PackedRecordText(np.ma.getmaskarray(array));
    }
}
