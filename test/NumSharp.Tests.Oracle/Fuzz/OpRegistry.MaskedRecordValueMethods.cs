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
        private static string ApplyMaskedRecordValueMethods(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string api = SurfStr(parameters, "api");
            string method = api[(api.LastIndexOf('.') + 1)..];
            NDMaskedRecords records = np.ma.mrecords.fromarrays([
                np.ma.array(np.array(new[] { 2, 4, 8 }), mask: new[] { true, false, false }),
                np.ma.array(np.array(new short[] { 3, 5, 9 }), mask: new[] { false, true, false }),
            ], names: "x,y");
            records = SurfStr(parameters, "layout") switch
            {
                "reverse" => (NDMaskedRecords)records[new Slice(step: -1)],
                "scalar" => (NDMaskedRecords)records[1],
                "empty" => (NDMaskedRecords)records[new Slice(0, 0)],
                _ => records,
            };
            try
            {
                if (parameters.ContainsKey("preset"))
                {
                    records.SetFillValue((30, 40));
                    records.harden_mask();
                }
                if (method is "get_fill_value" or "set_fill_value")
                {
                    if (method == "set_fill_value")
                        records.SetFillValue(SurfNullableStr(parameters, "value") switch
                        {
                            "tuple" => (object)(90, 10),
                            "scalar" => 5,
                            _ => null,
                        });
                    return RecordFillRepr(records);
                }

                NDMaskedArray result = method == "get_real" ? records.GetReal() : records.GetImag();
                try
                {
                    return $"{DescribeMRecords(result)}:{NDPyObject.Repr(np.shares_memory(result._data, records._data))}:" +
                           $"{NDPyObject.Repr(np.shares_memory(result._mask, records._mask))}:{NDPyObject.Repr(result.hardmask)}:" +
                           RecordFillRepr(result);
                }
                finally
                {
                    result._fill_value?.Dispose();
                }
            }
            finally
            {
                records._fill_value?.Dispose();
            }
        }

        private static string RecordFillRepr(NDMaskedArray owner)
            => PyLiteral.Repr(new PyTuple(new List<object>((object[])owner.GetFillValue())));
    }
}
