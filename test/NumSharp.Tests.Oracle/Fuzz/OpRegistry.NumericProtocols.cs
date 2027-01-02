using System;
using System.Collections.Generic;
using System.Globalization;
using System.Numerics;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyNumericProtocol(string method, IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands)
        {
            string dtype = parameters.TryGetValue("dtype", out JsonElement dtypeSpec) ? dtypeSpec.GetString() : null;
            DType requested = dtype is null ? operands[0].dtype : np.dtype(dtype);
            using NDArray cast = requested.Meta == operands[0].dtype.Meta && requested == operands[0].dtype
                ? null : operands[0].astype(requested);
            NDArray input = cast ?? operands[0];
            using NDArray scalar = parameters["scalar"].GetBoolean() ? NDArray.PyArray_Scalar(input.Storage) : null;
            NDArray receiver = scalar ?? input.MarkExplicitZeroDimArray();
            using NDArray scalarOperand = parameters.ContainsKey("scalar_operand") ? NDArray.PyArray_Scalar(operands[1].Storage) : null;
            object other = parameters.ContainsKey("operand") ? scalarOperand ?? operands[1].MarkExplicitZeroDimArray() : parameters.TryGetValue("value", out JsonElement value)
                ? ReadNumericProtocolLiteral(value) : null;
            object modulo = parameters.TryGetValue("modulo", out JsonElement mod) ? ReadNumericProtocolLiteral(mod) : null;
            DType portable = dtype switch
            {
                "l" => DType.Int64, "L" => DType.UInt64, "g" => DType.Double, "G" => DType.Complex,
                _ => null
            };
            using IDisposable errors = np.errstate(all: parameters.TryGetValue("err", out JsonElement errorMode) ? errorMode.GetString() : "ignore");
            object result = method switch
            {
                "__abs__" => receiver.__abs__(),
                "__floordiv__" => receiver.__floordiv__(other),
                "__rfloordiv__" => receiver.__rfloordiv__(other),
                "__divmod__" => receiver.__divmod__(other),
                "__rdivmod__" => receiver.__rdivmod__(other),
                "__pow__" => receiver.__pow__(other, modulo),
                "__rpow__" => receiver.__rpow__(other, modulo),
                "__index__" => receiver.__index__(),
                "__round__" => receiver.__round__(other),
                _ => throw new InvalidOperationException("Unknown numeric protocol in the corpus.")
            };
            return EncodeNumericProtocol(result, receiver, portable);
        }

        private static object ReadNumericProtocolLiteral(JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.Null => null,
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            JsonValueKind.Number => value.TryGetInt64(out long integer) ? (object)integer : value.GetDouble(),
            JsonValueKind.Array => new Complex(value[0].GetDouble(), value[1].GetDouble()),
            _ => BigInteger.Parse(value.GetString(), CultureInfo.InvariantCulture)
        };

        private static string EncodeNumericProtocol(object value, NDArray original, DType portable)
        {
            if (value is null)
                return "NotImplemented";
            if (value is BigInteger integer)
                return "int:" + integer.ToString(CultureInfo.InvariantCulture);
            if (value is ValueTuple<NDArray, NDArray> pair)
                return EncodeNumericProtocol(pair.Item1, original, portable) + "\n" + EncodeNumericProtocol(pair.Item2, original, portable);

            NDArray array = (NDArray)value;
            using NDArray result = ReferenceEquals(array, original) ? null : array;
            using NDArray canonical = portable is not null && array.typecode == original.typecode && array.dtype != portable
                ? array.astype(portable) : null;
            NDArray encoded = canonical ?? array;
            string shape = string.Join(",", array.Shape.dimensions);
            string values = Convert.ToHexString(encoded.tobytes()).ToLowerInvariant();
            return $"{(array.IsNumPyScalar ? "scalar" : "array")}:{encoded.dtype.name}:{shape}:{values}";
        }
    }
}
