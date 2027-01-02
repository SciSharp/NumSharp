using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyArrayOperator(IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands)
        {
            NDArray source = operands[0].MarkExplicitZeroDimArray();
            string owner = parameters["owner"].GetString();
            if (owner == "ma.MaskedArray")
                return ApplyMaskedArrayOperator(parameters, operands);
            if (owner == "memmap")
                return ApplyMappedArrayOperator(parameters, operands);
            if (parameters.ContainsKey("ordinary"))
                return ApplySubtypeArrayOperator(parameters, operands, owner);
            using NDArray subclass = owner == "matrix" ? np.asmatrix(source) : null;
            DType requested = parameters.TryGetValue("dtype", out JsonElement dtype) ? np.dtype(dtype.GetString()) : null;
            using NDArray cast = requested is null ? null : requested.kind == 'V'
                ? source.view(requested) : source.astype(requested);
            NDArray receiver = subclass ?? cast ?? source;
            using NDArray leftSlice = parameters.ContainsKey("overlap") ? receiver["1:"] : null;
            using NDArray rightSlice = leftSlice is not null ? receiver[":-1"] : null;
            NDArray left = leftSlice ?? receiver;
            object right = rightSlice is not null ? rightSlice
                : operands.Length == 2 ? operands[1].MarkExplicitZeroDimArray()
                : ReadNumericProtocolLiteral(parameters["literal"]);

            if (parameters.ContainsKey("readonly"))
                left.setflags(write: false);
            using IDisposable errors = np.errstate(all: parameters.TryGetValue("err", out JsonElement err) ? err.GetString() : "ignore");
            NDArray result;
            try
            {
                result = InvokeArrayOperator(parameters, left, right);
            }
            catch (Exception error) when (parameters.ContainsKey("observe_failure") && error is (ValueError or FloatingPointError))
            {
                return $"{error.GetType().Name}:{error.Message}\n{EncodeOperatorArray(left)}\n{EncodeOperatorArray(source)}";
            }
            using NDArray owned = ReferenceEquals(left, result) ? null : result;
            string relation = ReferenceEquals(left, result) ? "self" : np.shares_memory(left, result) ? "view" : "new";
            return $"{relation}\n{EncodeOperatorArray(result)}\n{EncodeOperatorArray(left)}\n{EncodeOperatorArray(source)}";
        }

        private static NDArray InvokeArrayOperator(IReadOnlyDictionary<string, JsonElement> parameters, NDArray left, object right)
            => parameters["slot"].GetString() switch
            {
                "__iadd__" => left.__iadd__(right),
                "__isub__" => left.__isub__(right),
                "__imul__" => left.__imul__(right),
                "__itruediv__" => left.__itruediv__(right),
                "__ifloordiv__" => left.__ifloordiv__(right),
                "__imod__" => left.__imod__(right),
                "__ipow__" => parameters.TryGetValue("modulo", out JsonElement mod)
                    ? left.__ipow__(right, mod.GetInt32()) : left.__ipow__(right),
                "__iand__" => left.__iand__(right),
                "__ior__" => left.__ior__(right),
                "__ixor__" => left.__ixor__(right),
                "__ilshift__" => left.__ilshift__(right),
                "__irshift__" => left.__irshift__(right),
                "__matmul__" => left.__matmul__(right),
                "__rmatmul__" => left.__rmatmul__(right),
                "__imatmul__" => left.__imatmul__(right),
                _ => throw new InvalidOperationException("Unknown array operator in the corpus.")
            };

        private static string EncodeOperatorArray(NDArray array, bool forceArray = false, bool ignoreNaNSign = false)
        {
            string type = array switch
            {
                NDMatrix => "matrix",
                NDCharArray => "chararray",
                NDMemmap => "memmap",
                NDRecArray => "recarray",
                _ when array.IsNumPyScalar && !forceArray => array.dtype.name,
                _ => "ndarray"
            };
            string shape = string.Join(",", array.Shape.dimensions);
            byte[] data = array.tobytes();
            if (ignoreNaNSign && array.typecode == NPTypeCode.Double)
            {
                foreach (ref long bits in MemoryMarshal.Cast<byte, long>(data.AsSpan()))
                    if (double.IsNaN(BitConverter.Int64BitsToDouble(bits)))
                        bits &= long.MaxValue;
            }
            string bytes = Convert.ToHexString(data).ToLowerInvariant();
            string dtype = array is NDRecArray && array.dtype.RecordLayout is not null
                ? array.dtype.itemsize == 0 ? "record" : FormattableString.Invariant($"record{array.dtype.itemsize * 8}")
                : array.dtype.name;
            return $"{type}:{dtype}:{shape}:{bytes}";
        }
    }
}
