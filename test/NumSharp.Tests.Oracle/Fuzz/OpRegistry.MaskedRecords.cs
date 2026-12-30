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
