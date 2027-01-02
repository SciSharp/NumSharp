using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyMRecords(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            if (parameters.ContainsKey("value_methods"))
                return ApplyMaskedRecordValueMethods(parameters);
            if (parameters.ContainsKey("record_slots"))
                return ApplyMaskedRecordSlots(parameters);
            string api = parameters["api"].GetString();
            string member = api[(api.LastIndexOf('.') + 1)..];
            using NDScope scope = NDScope.Open();
            if (member == "MaskedRecords")
            {
                NDMaskedRecords result = np.ma.mrecords.MaskedRecords(Shape.Vector(2), np.dtype("i2,i2"),
                    buf: new byte[8], mask: ReadOptionalRecordArgument(parameters, "mask"),
                    hard_mask: true, fill_value: 12, copy: parameters.ContainsKey("copy"));
                try
                {
                    return DescribeMRecords(result) + ":" + NDPyObject.Repr(result.hardmask) + ":" +
                        PyLiteral.Repr(new PyTuple(new List<object>((object[])result.fill_value)));
                }
                finally
                {
                    result._fill_value?.Dispose();
                }
            }
            if (member == "fromtextfile")
            {
                using StringReader text = new(parameters["text"].GetString());
                DType[] types = parameters.TryGetValue("types", out JsonElement names)
                    ? Array.ConvertAll(JsonSerializer.Deserialize<string[]>(names), static name => np.dtype(name)) : null;
                return DescribeMRecords(np.ma.mrecords.fromtextfile(text, SurfNullableStr(parameters, "delimiter"),
                    missingchar: SurfNullableStr(parameters, "missing") ?? "", vartypes: types));
            }
            if (member == "fromrecords")
            {
                NDArray rows = np.rec.fromrecords(new[] { (1, 2), (3, 4) }, np.dtype("i2,i2"));
                return DescribeMRecords(np.ma.mrecords.fromrecords(rows, mask: ReadRecordArgument(parameters["mask"])));
            }
            NDMaskedRecords records = parameters.ContainsKey("padding") ? PaddedMRecords(parameters.ContainsKey("padded_subarray")) :
                parameters.ContainsKey("index_alias")
                ? np.ma.mrecords.fromarrays([
                    np.ma.array(np.array(new[] { 1, 0, 2 }), mask: new[] { false, true, true }),
                    np.ma.array(np.array(new[] { 11, 22, 33 }), mask: new[] { true, false, true }),
                ], names: "x,y")
                : parameters.ContainsKey("columns")
                ? MRecordsMatrix(parameters.ContainsKey("sequence_refusal"))
                : np.ma.mrecords.fromarrays([
                np.ma.array(np.array(new short[] { 1, 2 }), mask: new[] { true, false }),
                np.ma.array(parameters.ContainsKey("packed") ? np.array(new[] { 3, 4 }) : np.array(new short[] { 3, 4 }),
                    mask: new[] { false, true }),
            ], names: "x,y", fill_value: ReadOptionalRecordArgument(parameters, "fill"));
            switch (member)
            {
                case "fromarrays":
                    return DescribeMRecords(records);
                case "addfield":
                    return DescribeMRecords(np.ma.mrecords.addfield(records,
                        np.ma.array(np.array(new short[] { 12, 14 }), mask: new[] { false, true }), SurfNullableStr(parameters, "field")));
                case "__getitem__":
                {
                    object index = parameters.ContainsKey("columns") ? new object[] { Slice.All, np.array(new[] { 3L, 0L }) } :
                        parameters.ContainsKey("slice") ? new Slice(0, 1) : MRecordsIndex(parameters);
                    NDMaskedArray selected = (NDMaskedArray)records.__getitem__(index);
                    return DescribeMRecords(selected) + ":" + NDPyObject.Repr(np.shares_memory(selected._data, records._data)) +
                        ":" + PyRepr(selected.strides);
                }
                case "__setitem__":
                    if (parameters.ContainsKey("hard"))
                        records.harden_mask();
                    object value = parameters.ContainsKey("masked") ? np.ma.masked : parameters.ContainsKey("overlap") ?
                        records.__getitem__(new Slice(0, 2)) : ReadRecordArgument(parameters["value"]);
                    if (parameters.ContainsKey("masked_values"))
                        value = np.ma.array(value, mask: new[] { true, false });
                    object assignmentKey = parameters.ContainsKey("index_alias") ? (object)((NDMaskedArray)records["x"]).data :
                        MRecordsIndex(parameters);
                    records.__setitem__(assignmentKey, value);
                    return DescribeMRecords(records);
                case "__len__":
                    return records.__len__().ToString(CultureInfo.InvariantCulture);
                case "__repr__":
                    try { return records.__repr__(); }
                    finally { records._fill_value?.Dispose(); }
                case "__str__":
                    return records.__str__();
                case "harden_mask":
                    records.harden_mask();
                    return NDPyObject.Repr(records.hardmask);
                case "soften_mask":
                    records.harden_mask();
                    records.soften_mask();
                    return NDPyObject.Repr(records.hardmask);
                case "copy":
                case "view":
                {
                    NDMaskedArray result = member == "copy" ? records.copy() : records.view();
                    return DescribeMRecords(result) + ":" + NDPyObject.Repr(np.shares_memory(result._data, records._data)) + ":" +
                        NDPyObject.Repr(np.shares_memory(result._mask, records._mask));
                }
                case "tolist":
                    return NDPyObject.Repr(records.tolist());
                default:
                    throw new InvalidOperationException($"Unknown mrecords member: {member}.");
            }
        }

        private static NDMaskedRecords PaddedMRecords(bool subarray)
        {
            DType dtype = np.dtype([new DTypeField("x", DType.Int16, offset: 0),
                new DTypeField("y", DType.Int32, offset: 4)], itemsize: 12);
            if (subarray)
                dtype = np.dtype([new DTypeField("s", np.dtype(dtype, [2L]))]);
            byte[] bytes = new byte[2 * dtype.itemsize];
            bytes.AsSpan().Fill(90);
            return np.ma.mrecords.MaskedRecords(Shape.Vector(2), dtype, buf: bytes);
        }

        private static NDMaskedRecords MRecordsMatrix(bool fromColumns)
        {
            NDArray first = np.arange(12, dtype: DType.Int16).reshape(3, 4);
            NDArray second = np.arange(20, 32, dtype: DType.Int16).reshape(3, 4);
            if (fromColumns)
                return np.ma.mrecords.fromarrays([first, second], names: "x,y");
            DType dtype = np.dtype([new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int16)]);
            NDMaskedRecords records = np.ma.mrecords.MaskedRecords(new Shape(3, 4), dtype, buf: new byte[48]);
            records["x"] = first;
            records["y"] = second;
            return records;
        }

        private static object MRecordsIndex(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            object key = ReadRecordArgument(parameters["key"]);
            return parameters.ContainsKey("advanced") ? (object)NDArray.asanyarray(key, null, 'K') : key;
        }

        private static string DescribeMRecords(NDMaskedArray result)
            => (result is NDMaskedRecords ? "MaskedRecords:" : "MaskedArray:") + MaskedRecordState(result);
    }
}
