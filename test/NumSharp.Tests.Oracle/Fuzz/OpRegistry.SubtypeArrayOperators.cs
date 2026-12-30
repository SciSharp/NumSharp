using System;
using System.Collections.Generic;
using System.Text.Json;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplySubtypeArrayOperator(IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands, string owner)
        {
            using NDScope scope = NDScope.Open();
            using IDisposable errors = np.errstate(all: "ignore");
            string textDtype = parameters.TryGetValue("text_dtype", out JsonElement text) ? text.GetString() : null;
            bool numericView = parameters.ContainsKey("numeric_view");
            NDArray left = MakeOperatorSubtype(operands[0], owner, textDtype, numericView);
            object right;
            if (operands.Length == 2)
            {
                string rhsOwner = parameters.TryGetValue("rhs_owner", out JsonElement subclass) ? subclass.GetString() : "ndarray";
                NDArray input = parameters.TryGetValue("rhs_dtype", out JsonElement dtype)
                    ? operands[1].astype(np.dtype(dtype.GetString())) : operands[1];
                string recordDtype = parameters.TryGetValue("rhs_record_dtype", out JsonElement recordType)
                    ? recordType.GetString() : textDtype;
                right = MakeOperatorSubtype(input, rhsOwner, recordDtype, numericView);
            }
            else
                right = ReadNumericProtocolLiteral(parameters["literal"]);
            if (parameters.ContainsKey("readonly"))
                left.setflags(write: false);
            string slot = parameters["slot"].GetString();
            object result = left switch
            {
                NDCharArray chars => ApplyCharArraySlot(parameters, slot, chars, right),
                NDRecArray records => ApplyRecordArraySlot(parameters, slot, records, right),
                _ => ApplyExistingArraySlot(parameters, left, right)
            };
            string relation = ReferenceEquals(left, result) ? "self"
                : result is NDArray array && np.shares_memory(left, array) ? "view" : "new";
            string flags = parameters.ContainsKey("result_flags") && result is NDArray output
                ? $"\n{(output.Shape.IsFContiguous ? 1 : 0)}:{(output.Shape.IsContiguous ? 1 : 0)}:{(output.Shape.IsWriteable ? 1 : 0)}"
                : "";
            return $"{relation}\n{EncodeAndDisposeOperatorResult(result, left)}\n{EncodeOperatorArray(left)}{flags}";
        }

        private static NDArray MakeOperatorSubtype(NDArray input, string owner, string dtype, bool numericView)
        {
            if (owner == "matrix")
                return np.asmatrix(input);
            if (owner == "char.chararray")
            {
                NDArray fixedText = input.astype(np.dtype(dtype));
                NDCharArray chars = (NDCharArray)NDCharArray.WrapResult(fixedText);
                return numericView ? chars.view(DType.UInt32) : chars;
            }
            if (owner == "recarray")
            {
                if (dtype == "numeric")
                    return new NDRecArray(input.Storage.Alias());
                if (dtype is not null)
                    return MakeStructuredComparisonOperand(input, dtype);
                NDArray second = input + 1;
                NDArray record = np.rec.fromarrays(new object[] { input, second }, names: "a,b");
                return input.Shape.IsFContiguous && !input.Shape.IsContiguous
                    ? new NDRecArray(record.copy('F').Storage.Alias()) : record;
            }
            return input;
        }

        private static NDRecArray MakeStructuredComparisonOperand(NDArray input, string dtype)
        {
            DType descriptor = dtype switch
            {
                "V2" => np.dtype("V2"),
                "fieldless" => np.dtype(Array.Empty<DTypeField>()),
                "subarray" => np.dtype(new DTypeField[] { new("tag", DType.SByte), new("a", np.dtype(np.dtype(">i4"), [2])) }),
                "temporal" => np.dtype(new DTypeField[] { new("a", np.dtype("M8[D]")) }),
                "hours" => np.dtype(new DTypeField[] { new("a", np.dtype("M8[h]")) }),
                "duration" => np.dtype(new DTypeField[] { new("a", np.dtype("m8[D]")) }),
                "integer" => np.dtype(new DTypeField[] { new("a", DType.Int32) }),
                "bytes" => np.dtype(new DTypeField[] { new("a", np.dtype("S2")) }),
                "unicode" => np.dtype(new DTypeField[] { new("a", np.dtype("U2")) }),
                "opaque-field" => np.dtype(new DTypeField[] { new("a", np.dtype("V2")) }),
                "opaque-subarray" => np.dtype(new DTypeField[] { new("a", np.dtype(np.dtype("V2"), [2])) }),
                _ => throw new ArgumentOutOfRangeException(nameof(dtype))
            };
            NDRecArray record = new(descriptor, NDIter.CopyAsShape(input.Shape, 'K'));
            if (dtype is "V2" or "opaque-field")
            {
                using NDArray lane = record.getfield(DType.UInt16);
                np.copyto(lane, input, casting: "unsafe");
            }
            if (dtype is "subarray" or "temporal" or "hours" or "duration" or "integer")
            {
                for (long i = 0; i < input.size; i++)
                {
                    int value = input.GetAtIndex<int>(i);
                    long ticks = value == 1 ? long.MinValue : value;
                    object item = dtype switch
                    {
                        "subarray" => ((sbyte)0, new[] { value, 9 }),
                        "duration" => new ValueTuple<TimeDelta64Value>(new(ticks)),
                        "hours" => new ValueTuple<DateTime64Value>(new(value == 1 ? ticks : ticks * 24)),
                        "integer" => new ValueTuple<int>(value),
                        _ => new ValueTuple<DateTime64Value>(new(ticks))
                    };
                    record.SetAtIndex(item, i);
                }
            }
            return record;
        }

        private static object ApplyCharArraySlot(IReadOnlyDictionary<string, JsonElement> parameters, string slot, NDCharArray left, object right)
            => slot switch
            {
                "__sub__" => left.__sub__(right),
                "__rsub__" => left.__rsub__(right),
                "__truediv__" => left.__truediv__(right),
                "__rtruediv__" => left.__rtruediv__(right),
                "__and__" => left.__and__(right),
                "__rand__" => left.__rand__(right),
                "__or__" => left.__or__(right),
                "__ror__" => left.__ror__(right),
                "__xor__" => left.__xor__(right),
                "__rxor__" => left.__rxor__(right),
                "__lshift__" => left.__lshift__(right),
                "__rlshift__" => left.__rlshift__(right),
                "__rshift__" => left.__rshift__(right),
                "__rrshift__" => left.__rrshift__(right),
                "__invert__" => left.__invert__(),
                "__neg__" => left.__neg__(),
                "__pos__" => left.__pos__(),
                _ => ApplyExistingArraySlot(parameters, left, right)
            };

        private static object ApplyRecordArraySlot(IReadOnlyDictionary<string, JsonElement> parameters, string slot, NDRecArray left, object right)
            => slot switch
            {
                "__add__" => left.__add__(right),
                "__radd__" => left.__radd__(right),
                "__sub__" => left.__sub__(right),
                "__rsub__" => left.__rsub__(right),
                "__mul__" => left.__mul__(right),
                "__rmul__" => left.__rmul__(right),
                "__truediv__" => left.__truediv__(right),
                "__rtruediv__" => left.__rtruediv__(right),
                "__mod__" => left.__mod__(right),
                "__rmod__" => left.__rmod__(right),
                "__and__" => left.__and__(right),
                "__rand__" => left.__rand__(right),
                "__or__" => left.__or__(right),
                "__ror__" => left.__ror__(right),
                "__xor__" => left.__xor__(right),
                "__rxor__" => left.__rxor__(right),
                "__lshift__" => left.__lshift__(right),
                "__rlshift__" => left.__rlshift__(right),
                "__rshift__" => left.__rshift__(right),
                "__rrshift__" => left.__rrshift__(right),
                "__invert__" => left.__invert__(),
                "__neg__" => left.__neg__(),
                "__pos__" => left.__pos__(),
                "__eq__" => left.__eq__(right),
                "__ne__" => left.__ne__(right),
                "__lt__" => left.__lt__(right),
                "__le__" => left.__le__(right),
                "__gt__" => left.__gt__(right),
                "__ge__" => left.__ge__(right),
                "__abs__" => left.__abs__(),
                "__floordiv__" => left.__floordiv__(right),
                "__rfloordiv__" => left.__rfloordiv__(right),
                "__pow__" => left.__pow__(right),
                "__rpow__" => left.__rpow__(right),
                "__divmod__" => left.__divmod__(right),
                "__rdivmod__" => left.__rdivmod__(right),
                _ => InvokeArrayOperator(parameters, left, right)
            };
    }
}
