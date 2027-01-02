using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ResolveUfuncDTypesFromCorpus(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            object[] inputs = parameters["dtypes"].EnumerateArray().Select(ResolutionDType).ToArray();
            JsonElement specification = parameters["signature"];
            object signature = specification.ValueKind == JsonValueKind.String ? specification.GetString()
                : specification.ValueKind == JsonValueKind.Array ? ResolutionSignature(specification) : null;
            string casting = parameters["casting"].GetString();
            bool reduction = parameters["reduction"].GetBoolean();
            if (op == "ufunc.divmod.resolve_dtypes")
            {
                (DType a, DType b, DType quotient, DType remainder) = np.ufunc.divmod.resolve_dtypes(
                    (inputs[0], inputs[1], inputs[2], inputs[3]), signature, casting, reduction);
                return string.Join("\n", a.ToString(true), b.ToString(true), quotient.ToString(true), remainder.ToString(true));
            }

            (object Left, object Right, object Output) dtypes = (inputs[0], inputs[1], inputs[2]);
            (DType left, DType right, DType output) = op switch
            {
                "ufunc.add.resolve_dtypes" => np.ufunc.add.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.subtract.resolve_dtypes" => np.ufunc.subtract.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.multiply.resolve_dtypes" => np.ufunc.multiply.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.true_divide.resolve_dtypes" => np.ufunc.true_divide.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.floor_divide.resolve_dtypes" => np.ufunc.floor_divide.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.power.resolve_dtypes" => np.ufunc.power.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.float_power.resolve_dtypes" => np.ufunc.float_power.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.remainder.resolve_dtypes" => np.ufunc.remainder.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.fmod.resolve_dtypes" => np.ufunc.fmod.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.maximum.resolve_dtypes" => np.ufunc.maximum.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.minimum.resolve_dtypes" => np.ufunc.minimum.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.fmax.resolve_dtypes" => np.ufunc.fmax.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.fmin.resolve_dtypes" => np.ufunc.fmin.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.equal.resolve_dtypes" => np.ufunc.equal.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.not_equal.resolve_dtypes" => np.ufunc.not_equal.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.less.resolve_dtypes" => np.ufunc.less.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.less_equal.resolve_dtypes" => np.ufunc.less_equal.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.greater.resolve_dtypes" => np.ufunc.greater.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.greater_equal.resolve_dtypes" => np.ufunc.greater_equal.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.logical_and.resolve_dtypes" => np.ufunc.logical_and.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.logical_or.resolve_dtypes" => np.ufunc.logical_or.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.logical_xor.resolve_dtypes" => np.ufunc.logical_xor.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.bitwise_and.resolve_dtypes" => np.ufunc.bitwise_and.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.bitwise_or.resolve_dtypes" => np.ufunc.bitwise_or.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.bitwise_xor.resolve_dtypes" => np.ufunc.bitwise_xor.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.left_shift.resolve_dtypes" => np.ufunc.left_shift.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.right_shift.resolve_dtypes" => np.ufunc.right_shift.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.gcd.resolve_dtypes" => np.ufunc.gcd.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.lcm.resolve_dtypes" => np.ufunc.lcm.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.hypot.resolve_dtypes" => np.ufunc.hypot.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.arctan2.resolve_dtypes" => np.ufunc.arctan2.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.logaddexp.resolve_dtypes" => np.ufunc.logaddexp.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.logaddexp2.resolve_dtypes" => np.ufunc.logaddexp2.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.nextafter.resolve_dtypes" => np.ufunc.nextafter.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.copysign.resolve_dtypes" => np.ufunc.copysign.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.heaviside.resolve_dtypes" => np.ufunc.heaviside.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.matmul.resolve_dtypes" => np.ufunc.matmul.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.matvec.resolve_dtypes" => np.ufunc.matvec.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.vecdot.resolve_dtypes" => np.ufunc.vecdot.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.vecmat.resolve_dtypes" => np.ufunc.vecmat.resolve_dtypes(dtypes, signature, casting, reduction),
                "ufunc.ldexp.resolve_dtypes" => np.ufunc.ldexp.resolve_dtypes(dtypes, signature, casting, reduction),
                _ => throw new NotSupportedException($"No dtype resolution handler for '{op}'.")
            };
            return string.Join("\n", left.ToString(true), right.ToString(true), output.ToString(true));
        }

        private static object ResolutionDType(JsonElement value) => value.GetString() switch
        {
            null => null,
            "#int" => NDScalarType.PyInt,
            "#float" => NDScalarType.PyFloat,
            "#complex" => NDScalarType.PyComplex,
            "T" => (object)np.dtypes.StringDType(),
            string text => (object)np.dtype(text)
        };

        private static object ResolutionSignature(JsonElement value)
        {
            DTypeMeta[] items = value.EnumerateArray().Select(item => (ResolutionDType(item) as DType)?.Meta).ToArray();
            if (items.Length == 4)
                return (items[0], items[1], items[2], items[3]);
            return (items[0], items[1], items[2]);
        }
    }
}
