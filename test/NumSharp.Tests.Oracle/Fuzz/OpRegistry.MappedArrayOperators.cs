using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyMappedArrayOperator(IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands)
        {
            const int offset = 4;
            string path = Path.GetTempFileName();
            try
            {
                NDArray source = operands[0];
                using (FileStream initial = File.OpenWrite(path))
                {
                    initial.Write("TEST"u8);
                    initial.Write(source.tobytes());
                }
                using NDMemmap mapped = np.memmap(path, source.dtype, parameters["mode"].GetString(), offset, source.Shape);
                using NDArray reversed = parameters.ContainsKey("strided") ? mapped["...,::-1"] : null;
                NDArray left = reversed ?? mapped;
                object right = operands.Length == 2 ? operands[1] : ReadNumericProtocolLiteral(parameters["literal"]);
                using IDisposable errors = np.errstate(all: "ignore");
                string outcome;
                try
                {
                    object result = ApplyExistingArraySlot(parameters, left, right);
                    outcome = $"{(ReferenceEquals(result, left) ? "self" : "new")}\n{EncodeAndDisposeOperatorResult(result, left)}";
                }
                catch (Exception e) when (e is ValueError or TypeError)
                {
                    string type = e is UFuncTypeError ? nameof(UFuncTypeError) : e.GetType().Name;
                    outcome = $"{type}:{e.Message}";
                }
                mapped.flush();
                using FileStream opened = new(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                byte[] bytes = new byte[opened.Length];
                opened.ReadExactly(bytes);
                return $"{outcome}\n{EncodeOperatorArray(left)}\n{Convert.ToHexString(bytes).ToLowerInvariant()}";
            }
            finally
            {
                File.Delete(path);
            }
        }

        private static object ApplyExistingArraySlot(IReadOnlyDictionary<string, JsonElement> parameters, NDArray left, object right)
        {
            string slot = parameters["slot"].GetString();
            return slot switch
            {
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
                "__lshift__" => left << right,
                "__rlshift__" => ReflectedArrayShift(left, right, leftShift: true),
                "__rshift__" => left >> right,
                "__rrshift__" => ReflectedArrayShift(left, right, leftShift: false),
                "__invert__" => ~left,
                "__neg__" => -left,
                "__pos__" => +left,
                "__eq__" => left == right,
                "__ne__" => left != right,
                "__lt__" => left < right,
                "__le__" => left <= right,
                "__gt__" => left > right,
                "__ge__" => left >= right,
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

        private static NDArray ReflectedArrayShift(NDArray target, object other, bool leftShift)
        {
            using NDScope scope = NDScope.Open();
            NDArray value = NDArray.FromPythonOperand(other);
            return scope.Returns(leftShift ? value << target : value >> target);
        }

        private static string EncodeAndDisposeOperatorResult(object result, NDArray receiver)
        {
            if (result is null)
                return "NotImplemented";
            if (result is ValueTuple<NDArray, NDArray> pair)
                return $"{EncodeAndDisposeOperatorResult(pair.Item1, receiver)}\n{EncodeAndDisposeOperatorResult(pair.Item2, receiver)}";
            NDArray array = (NDArray)result;
            using NDArray owned = ReferenceEquals(array, receiver) ? null : array;
            return EncodeOperatorArray(array);
        }
    }
}
