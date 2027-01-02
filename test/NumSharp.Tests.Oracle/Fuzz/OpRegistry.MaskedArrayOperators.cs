using System;
using System.Collections.Generic;
using System.Text.Json;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyMaskedArrayOperator(IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands)
        {
            using NDScope scope = NDScope.Open();
            using IDisposable errors = np.errstate(all: "ignore");
            NDArray initialMask = ReadArrayOperatorMask(parameters, "left_mask", operands[0]);
            string spec = parameters.TryGetValue("masked_dtype", out JsonElement requested) ? requested.GetString() : null;
            bool strict = spec == "strict:T";
            DType dtype = strict ? np.dtypes.StringDType(coerce: false) : spec is null ? null : np.dtype(spec);
            NDArray data = CoerceMaskedOperatorData(operands[0], dtype, strict);
            NDMaskedArray left = new(data, initialMask, fill_value: null) { _sharedmask = true };
            if (parameters.ContainsKey("hard"))
                left.harden_mask();
            NDArray rightMask = operands.Length == 2 ? ReadArrayOperatorMask(parameters, "right_mask", operands[1]) : null;
            bool same = parameters.ContainsKey("same");
            bool ignoreNaNSign = parameters.ContainsKey("ignore_nan_sign");
            NDArray otherData = operands.Length != 2 ? null : CoerceMaskedOperatorData(operands[1], dtype, strict);
            object right = same ? left : rightMask is not null ? new NDMaskedArray(otherData, rightMask, fill_value: null)
                : otherData is not null ? otherData : ReadNumericProtocolLiteral(parameters["literal"]);
            bool freeze = parameters.ContainsKey("readonly");
            if (freeze)
                left.setflags(write: false);
            try
            {
                object result = parameters["slot"].GetString() switch
                {
                    "__iadd__" => left.__iadd__(right),
                    "__isub__" => left.__isub__(right),
                    "__imul__" => left.__imul__(right),
                    "__itruediv__" => left.__itruediv__(right),
                    "__ifloordiv__" => left.__ifloordiv__(right),
                    "__imod__" => left.__imod__(right),
                    "__ipow__" => left.__ipow__(right),
                    "__iand__" => left.__iand__(right),
                    "__ior__" => left.__ior__(right),
                    "__ixor__" => left.__ixor__(right),
                    "__ilshift__" => left.__ilshift__(right),
                    "__irshift__" => left.__irshift__(right),
                    "__imatmul__" => left.__imatmul__(right),
                    "__matmul__" => left.__matmul__(right),
                    "__rmatmul__" => left.__rmatmul__(right),
                    "__abs__" => left.__abs__(),
                    "__pos__" => left.__pos__(),
                    "__floordiv__" => left.__floordiv__(right),
                    "__rfloordiv__" => left.__rfloordiv__(right),
                    "__divmod__" => left.__divmod__(right),
                    "__rdivmod__" => left.__rdivmod__(right),
                    "__eq__" => left.__eq__(right),
                    "__ne__" => left.__ne__(right),
                    "__pow__" => left.__pow__(right),
                    "__rpow__" => left.__rpow__(right),
                    "__lshift__" => left.__lshift__(right),
                    "__rlshift__" => left.__rlshift__(right),
                    "__rshift__" => left.__rshift__(right),
                    "__rrshift__" => left.__rrshift__(right),
                    "__add__" => left + right,
                    "__radd__" => right + left,
                    "__sub__" => left - right,
                    "__rsub__" => right - left,
                    "__mul__" => left * right,
                    "__rmul__" => right * left,
                    "__truediv__" => left / right,
                    "__rtruediv__" => right / left,
                    "__mod__" => left % right,
                    "__rmod__" => right % left,
                    "__and__" => left & right,
                    "__rand__" => right & left,
                    "__or__" => left | right,
                    "__ror__" => right | left,
                    "__xor__" => left ^ right,
                    "__rxor__" => right ^ left,
                    "__invert__" => ~left,
                    "__neg__" => -left,
                    "__lt__" => left < right,
                    "__le__" => left <= right,
                    "__gt__" => left > right,
                    "__ge__" => left >= right,
                    _ => throw new InvalidOperationException("Unknown masked-array operator in the corpus.")
                };
                string value = $"{(ReferenceEquals(left, result) ? "self" : "new")}\n{EncodeMaskedOperatorResult(result, ignoreNaNSign)}\n{EncodeMaskedOperatorResult(left, ignoreNaNSign)}";
                if (same)
                {
                    string sharing = result is ValueTuple<NDMaskedArray, NDMaskedArray> pair
                        ? $"{MaskAliasing(pair.Item1, left)},{MaskAliasing(pair.Item2, left)}"
                        : MaskAliasing((NDMaskedArray)result, left).ToString(System.Globalization.CultureInfo.InvariantCulture);
                    value += "\n" + sharing;
                }
                return value;
            }
            catch (Exception e) when (parameters.ContainsKey("observe_failure") && e is (ValueError or TypeError))
            {
                string type = e is UFuncTypeError ? nameof(UFuncTypeError) : e.GetType().Name;
                return $"{type}:{e.Message}\n{EncodeMaskedOperatorResult(left, ignoreNaNSign)}";
            }
            finally
            {
                // The in-place methods detach a new mask or fill from the ambient scope.
                if (!ReferenceEquals(left._mask, initialMask) && !ReferenceEquals(left._mask, rightMask))
                    left._mask?.Dispose();
                if (freeze && left._data is { } flaggedData && !ReferenceEquals(flaggedData, data))
                    flaggedData.Dispose();
                left._fill_value?.Dispose();
            }
        }

        private static NDArray CoerceMaskedOperatorData(NDArray value, DType dtype, bool strict)
        {
            if (dtype is null)
                return value;
            using NDArray text = strict ? value.astype(np.dtype("U")) : null;
            return (text ?? value).astype(dtype);
        }

        private static int MaskAliasing(NDMaskedArray result, NDMaskedArray source)
            => result._mask is not null && source._mask is not null && np.shares_memory(result._mask, source._mask) ? 1 : 0;

        private static NDArray ReadArrayOperatorMask(IReadOnlyDictionary<string, JsonElement> parameters, string key, NDArray source)
        {
            if (!parameters.TryGetValue(key, out JsonElement elements))
                return null;
            bool[] mask = new bool[elements.GetArrayLength()];
            int offset = 0;
            foreach (JsonElement item in elements.EnumerateArray())
                mask[offset++] = item.GetBoolean();
            return np.array(mask).reshape(source.Shape.dimensions);
        }

        private static string EncodeMaskedOperatorResult(object result, bool ignoreNaNSign)
        {
            if (result is null)
                return "NotImplemented";
            if (result is ValueTuple<NDMaskedArray, NDMaskedArray> pair)
                return $"{EncodeMaskedOperatorResult(pair.Item1, ignoreNaNSign)}\n{EncodeMaskedOperatorResult(pair.Item2, ignoreNaNSign)}";
            if (result is NDArray scalar)
                return EncodeOperatorArray(scalar, ignoreNaNSign: ignoreNaNSign);
            NDMaskedArray array = (NDMaskedArray)result;
            string name = array is NDMaskedConstant ? nameof(NDMaskedConstant)[2..] : nameof(NDMaskedArray)[2..];
            string mask = array._mask is null ? "nomask" : EncodeOperatorArray(array._mask, forceArray: true);
            string data = EncodeOperatorArray(array._data, forceArray: true, ignoreNaNSign: ignoreNaNSign);
            return $"{name}:{(array.sharedmask ? 1 : 0)}:{(array.hardmask ? 1 : 0)}:{data}:{mask}";
        }
    }
}
