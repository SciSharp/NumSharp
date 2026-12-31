using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyMaskedRecordSlots(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string api = SurfStr(parameters, "api");
            string member = api[(api.LastIndexOf('.') + 1)..];
            string layout = SurfStr(parameters, "layout");
            using NDScope scope = NDScope.Open();
            if (api.StartsWith("ma.MaskedArray.", StringComparison.Ordinal))
                return ApplyMaskedArraySlot(member, layout);

            NDMaskedRecords records = MakeRecordSlotInput(layout);
            if (parameters.TryGetValue("inherited_mask", out JsonElement inherited))
            {
                records.__array_finalize__(np.ma.array(new[] { 0, 0, 0 },
                    mask: inherited.GetString() == "bool" ? new[] { true, false, true } : null));
                // The fixture owns this receiver. Release any newly retained mask with the other inputs.
                if (records._mask is { } mask)
                    NDScope.Track(mask);
            }
            if (parameters.ContainsKey("metadata"))
            {
                records._fill_value = NDRecordMask.TypedRecordFill(records.dtype, (30, 40));
                records.harden_mask();
            }
            object other = RecordSlotOperand(SurfNullableStr(parameters, "other"));
            if (parameters.ContainsKey("expression"))
                return DescribeRecordSlot(RecordSlotExpression(member, records, other));

            switch (member)
            {
                case "__array__":
                {
                    NDArray values = records.__array__(copy: false);
                    string type = values is NDRecArray ? "recarray" : "ndarray";
                    return $"{type}:{PackedRecordText(values)}:{NDPyObject.Repr(np.shares_memory(values, records._data))}";
                }
                case "__array_priority__":
                    return NDPyObject.Repr(records.__array_priority__);
                case "__array_wrap__":
                {
                    NDMaskedArray result = records.__array_wrap__(records);
                    return $"{DescribeMRecords(result)}:{NDPyObject.Repr(ReferenceEquals(records, result))}";
                }
                case "__dlpack__":
                    using (records.__dlpack__())
                        return "DLPack";
                case "__dlpack_device__":
                {
                    (int type, int id) = records.__dlpack_device__();
                    return $"({type}, {id})";
                }
                case "__copy__":
                case "__deepcopy__":
                {
                    Hashtable memo = new(ReferenceEqualityComparer.Instance);
                    NDMaskedArray result = member == "__copy__" ? records.__copy__() : records.__deepcopy__(memo);
                    string fill = PyLiteral.Repr(new PyTuple(new List<object>((object[])result.fill_value)));
                    return $"{DescribeMRecords(result)}:{fill}:{NDPyObject.Repr(result.hardmask)}:" +
                           $"{NDPyObject.Repr(np.shares_memory(records._data, result._data))}:" +
                           $"{NDPyObject.Repr(np.shares_memory(records._mask, result._mask))}:" +
                           NDPyObject.Repr(ReferenceEquals(memo[records], result));
                }
                case "__iter__":
                {
                    using IEnumerator<object> iterator = records.__iter__();
                    StringBuilder text = new();
                    while (iterator.MoveNext())
                    {
                        NDMaskedArray row = (NDMaskedArray)iterator.Current;
                        if (text.Length != 0)
                            text.Append('|');
                        text.Append(DescribeMRecords(row)).Append(':').Append(NDPyObject.Repr(np.shares_memory(row._data, records._data)));
                    }
                    return text.ToString();
                }
                case "__setmask__":
                    records.__setmask__(parameters["mask"].GetBoolean());
                    return DescribeMRecords(records);
                case "__format__":
                    return records.__format__(SurfStr(parameters, "format"));
            }

            object resultValue = member switch
            {
                "__add__" => records.__add__(other),
                "__and__" => records.__and__(other),
                "__ge__" => records.__ge__(other),
                "__gt__" => records.__gt__(other),
                "__invert__" => records.__invert__(),
                "__le__" => records.__le__(other),
                "__lt__" => records.__lt__(other),
                "__mod__" => records.__mod__(other),
                "__mul__" => records.__mul__(other),
                "__neg__" => records.__neg__(),
                "__or__" => records.__or__(other),
                "__radd__" => records.__radd__(other),
                "__rand__" => records.__rand__(other),
                "__rmod__" => records.__rmod__(other),
                "__rmul__" => records.__rmul__(other),
                "__ror__" => records.__ror__(other),
                "__rsub__" => records.__rsub__(other),
                "__rtruediv__" => records.__rtruediv__(other),
                "__rxor__" => records.__rxor__(other),
                "__sub__" => records.__sub__(other),
                "__truediv__" => records.__truediv__(other),
                "__xor__" => records.__xor__(other),
                "__abs__" => records.__abs__(),
                "__bool__" => records.__bool__(),
                "__complex__" => records.__complex__(),
                "__contains__" => records.__contains__(other),
                "__divmod__" => records.__divmod__(other),
                "__eq__" => records.__eq__(other),
                "__float__" => records.__float__(),
                "__floordiv__" => records.__floordiv__(other),
                "__iadd__" => records.__iadd__(other),
                "__iand__" => records.__iand__(other),
                "__ifloordiv__" => records.__ifloordiv__(other),
                "__ilshift__" => records.__ilshift__(other),
                "__imatmul__" => records.__imatmul__(other),
                "__imod__" => records.__imod__(other),
                "__imul__" => records.__imul__(other),
                "__index__" => records.__index__(),
                "__int__" => records.__int__(),
                "__ior__" => records.__ior__(other),
                "__ipow__" => records.__ipow__(other),
                "__irshift__" => records.__irshift__(other),
                "__isub__" => records.__isub__(other),
                "__itruediv__" => records.__itruediv__(other),
                "__ixor__" => records.__ixor__(other),
                "__lshift__" => records.__lshift__(other),
                "__matmul__" => records.__matmul__(other),
                "__ne__" => records.__ne__(other),
                "__pos__" => records.__pos__(),
                "__pow__" => records.__pow__(other),
                "__rdivmod__" => records.__rdivmod__(other),
                "__rfloordiv__" => records.__rfloordiv__(other),
                "__rlshift__" => records.__rlshift__(other),
                "__rmatmul__" => records.__rmatmul__(other),
                "__rpow__" => records.__rpow__(other),
                "__rrshift__" => records.__rrshift__(other),
                "__rshift__" => records.__rshift__(other),
                _ => throw new InvalidOperationException($"Unknown masked record slot: {member}."),
            };
            return DescribeRecordSlot(resultValue);
        }

        private static string ApplyMaskedArraySlot(string member, string layout)
        {
            NDMaskedArray values = np.ma.array(np.array(new[] { 2, 4, 8 }), mask: new[] { true, false, false });
            switch (member)
            {
                case "__getitem__":
                    return layout == "reverse" ? DescribeMRecords((NDMaskedArray)values[new Slice(step: -1)])
                        : ReferenceEquals(values[0], np.ma.masked) ? "masked singleton" : "unmasked";
                case "__setitem__":
                    if (layout == "hard")
                        values.harden_mask();
                    values[new Slice(0, 2)] = 10;
                    return DescribeMRecords(values);
                case "__str__":
                    return values.ToString();
                case "__repr__":
                    return values.ToString(true);
                default:
                    throw new InvalidOperationException($"Unknown masked array slot: {member}.");
            }
        }

        private static NDMaskedRecords MakeRecordSlotInput(string layout, string names = "x,y")
        {
            NDMaskedRecords records = np.ma.mrecords.fromarrays([
                np.array(new[] { 2, 4, 8 }),
                np.ma.array(np.array(new short[] { 3, 5, 9 }), mask: new[] { true, false, false }),
            ], names: names);
            return layout switch
            {
                "reverse" => (NDMaskedRecords)records[new Slice(step: -1)],
                "empty" => (NDMaskedRecords)records[new Slice(0, 0)],
                "scalar" => (NDMaskedRecords)records[1],
                "single" => (NDMaskedRecords)records[new Slice(1, 2)],
                "comparison" => (NDMaskedRecords)records.__eq__(RecordSlotOperand("plain")),
                _ => records,
            };
        }

        private static object RecordSlotOperand(string name)
        {
            switch (name)
            {
                case "record": return MakeRecordSlotInput("vector");
                case "different-mask": return MakeRecordSlotInput("vector", names: "p,q");
                case "row": return MakeRecordSlotInput("scalar");
                case "integer": return 3;
                case "masked-integer": return np.ma.array(new long[] { 2, 2, 2 }, mask: new[] { true, false, false });
                case "scalar16": return NDArray.Scalar((short)3);
                case "object": return new object();
                case "text": return np.array(new[] { "a" }, np.dtype("T"));
                case "plain":
                {
                    NDRecArray records = np.rec.fromrecords(new[] { (1, 3), (4, 5), (8, 9) },
                        np.dtype([new DTypeField("x", DType.Int32), new DTypeField("y", DType.Int16)]));
                    return records.__array__(copy: false);
                }
                default: return null;
            }
        }

        private static NDMaskedArray RecordSlotExpression(string member, NDMaskedRecords records, object other) => member switch
        {
            "__add__" => records + other,
            "__radd__" => other + records,
            "__sub__" => records - other,
            "__rsub__" => other - records,
            "__mul__" => records * other,
            "__rmul__" => other * records,
            "__truediv__" => records / other,
            "__rtruediv__" => other / records,
            "__mod__" => records % other,
            "__rmod__" => other % records,
            "__and__" => records & other,
            "__rand__" => other & records,
            "__or__" => records | other,
            "__ror__" => other | records,
            "__xor__" => records ^ other,
            "__rxor__" => other ^ records,
            "__lt__" => records < other,
            "__le__" => records <= other,
            "__gt__" => records > other,
            "__ge__" => records >= other,
            "__neg__" => -records,
            "__invert__" => ~records,
            _ => throw new InvalidOperationException($"Unknown masked record operator: {member}."),
        };

        private static string DescribeRecordSlot(object result) => result switch
        {
            null => "NotImplemented",
            NDMaskedArray masked => DescribeMRecords(masked),
            ValueTuple<NDMaskedArray, NDMaskedArray> pair => $"{DescribeMRecords(pair.Item1)}|{DescribeMRecords(pair.Item2)}",
            _ => NDPyObject.Repr(result),
        };
    }
}
