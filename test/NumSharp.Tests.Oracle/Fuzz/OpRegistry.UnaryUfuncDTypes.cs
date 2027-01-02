using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ResolveUnaryDTypesFromCorpus(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string name = op["ufunc.".Length..^".resolve_dtypes".Length];
            object[] operands = parameters["dtypes"].EnumerateArray().Select(ResolutionDType).ToArray();
            JsonElement specification = parameters["signature"];
            object signature = specification.ValueKind switch
            {
                JsonValueKind.String => specification.GetString(),
                JsonValueKind.Array => UnaryResolutionSignature(specification),
                _ => null,
            };
            string casting = parameters["casting"].GetString();
            bool reduction = parameters["reduction"].GetBoolean();
            if (operands.Length == 3)
            {
                (object, object, object) tuple = (operands[0], operands[1], operands[2]);
                (DType input, DType first, DType second) = name switch
                {
                    "modf" => np.ufunc.modf.resolve_dtypes(tuple, signature, casting, reduction),
                    "frexp" => np.ufunc.frexp.resolve_dtypes(tuple, signature, casting, reduction),
                    _ => throw new NotSupportedException(name),
                };
                return string.Join("\n", input.ToString(true), first.ToString(true), second.ToString(true));
            }

            (object Input, object Output) dtypes = (operands[0], operands[1]);
            (DType src, DType output) = name switch
            {
                "positive" => np.ufunc.positive.resolve_dtypes(dtypes, signature, casting, reduction),
                "sign" => np.ufunc.sign.resolve_dtypes(dtypes, signature, casting, reduction),
                "reciprocal" => np.ufunc.reciprocal.resolve_dtypes(dtypes, signature, casting, reduction),
                "invert" => np.ufunc.invert.resolve_dtypes(dtypes, signature, casting, reduction),
                "logical_not" => np.ufunc.logical_not.resolve_dtypes(dtypes, signature, casting, reduction),
                "sqrt" => np.ufunc.sqrt.resolve_dtypes(dtypes, signature, casting, reduction),
                "cbrt" => np.ufunc.cbrt.resolve_dtypes(dtypes, signature, casting, reduction),
                "exp" => np.ufunc.exp.resolve_dtypes(dtypes, signature, casting, reduction),
                "exp2" => np.ufunc.exp2.resolve_dtypes(dtypes, signature, casting, reduction),
                "expm1" => np.ufunc.expm1.resolve_dtypes(dtypes, signature, casting, reduction),
                "log" => np.ufunc.log.resolve_dtypes(dtypes, signature, casting, reduction),
                "log2" => np.ufunc.log2.resolve_dtypes(dtypes, signature, casting, reduction),
                "log10" => np.ufunc.log10.resolve_dtypes(dtypes, signature, casting, reduction),
                "log1p" => np.ufunc.log1p.resolve_dtypes(dtypes, signature, casting, reduction),
                "sin" => np.ufunc.sin.resolve_dtypes(dtypes, signature, casting, reduction),
                "cos" => np.ufunc.cos.resolve_dtypes(dtypes, signature, casting, reduction),
                "tan" => np.ufunc.tan.resolve_dtypes(dtypes, signature, casting, reduction),
                "arcsin" => np.ufunc.arcsin.resolve_dtypes(dtypes, signature, casting, reduction),
                "arccos" => np.ufunc.arccos.resolve_dtypes(dtypes, signature, casting, reduction),
                "arctan" => np.ufunc.arctan.resolve_dtypes(dtypes, signature, casting, reduction),
                "isfinite" => np.ufunc.isfinite.resolve_dtypes(dtypes, signature, casting, reduction),
                "isinf" => np.ufunc.isinf.resolve_dtypes(dtypes, signature, casting, reduction),
                "isnan" => np.ufunc.isnan.resolve_dtypes(dtypes, signature, casting, reduction),
                "signbit" => np.ufunc.signbit.resolve_dtypes(dtypes, signature, casting, reduction),
                "floor" => np.ufunc.floor.resolve_dtypes(dtypes, signature, casting, reduction),
                "ceil" => np.ufunc.ceil.resolve_dtypes(dtypes, signature, casting, reduction),
                "trunc" => np.ufunc.trunc.resolve_dtypes(dtypes, signature, casting, reduction),
                "rint" => np.ufunc.rint.resolve_dtypes(dtypes, signature, casting, reduction),
                "negative" => np.ufunc.negative.resolve_dtypes(dtypes, signature, casting, reduction),
                "absolute" => np.ufunc.absolute.resolve_dtypes(dtypes, signature, casting, reduction),
                "square" => np.ufunc.square.resolve_dtypes(dtypes, signature, casting, reduction),
                "arccosh" => np.ufunc.arccosh.resolve_dtypes(dtypes, signature, casting, reduction),
                "arcsinh" => np.ufunc.arcsinh.resolve_dtypes(dtypes, signature, casting, reduction),
                "arctanh" => np.ufunc.arctanh.resolve_dtypes(dtypes, signature, casting, reduction),
                "bitwise_count" => np.ufunc.bitwise_count.resolve_dtypes(dtypes, signature, casting, reduction),
                "conjugate" => np.ufunc.conjugate.resolve_dtypes(dtypes, signature, casting, reduction),
                "cosh" => np.ufunc.cosh.resolve_dtypes(dtypes, signature, casting, reduction),
                "deg2rad" => np.ufunc.deg2rad.resolve_dtypes(dtypes, signature, casting, reduction),
                "degrees" => np.ufunc.degrees.resolve_dtypes(dtypes, signature, casting, reduction),
                "fabs" => np.ufunc.fabs.resolve_dtypes(dtypes, signature, casting, reduction),
                "isnat" => np.ufunc.isnat.resolve_dtypes(dtypes, signature, casting, reduction),
                "rad2deg" => np.ufunc.rad2deg.resolve_dtypes(dtypes, signature, casting, reduction),
                "radians" => np.ufunc.radians.resolve_dtypes(dtypes, signature, casting, reduction),
                "sinh" => np.ufunc.sinh.resolve_dtypes(dtypes, signature, casting, reduction),
                "spacing" => np.ufunc.spacing.resolve_dtypes(dtypes, signature, casting, reduction),
                "tanh" => np.ufunc.tanh.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.str_len" => np.ufunc.strings.str_len.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isalnum" => np.ufunc.strings.isalnum.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isalpha" => np.ufunc.strings.isalpha.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isdecimal" => np.ufunc.strings.isdecimal.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isdigit" => np.ufunc.strings.isdigit.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.islower" => np.ufunc.strings.islower.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isnumeric" => np.ufunc.strings.isnumeric.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isspace" => np.ufunc.strings.isspace.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.istitle" => np.ufunc.strings.istitle.resolve_dtypes(dtypes, signature, casting, reduction),
                "strings.isupper" => np.ufunc.strings.isupper.resolve_dtypes(dtypes, signature, casting, reduction),
                _ => throw new NotSupportedException(name),
            };
            return string.Join("\n", src.ToString(true), output.ToString(true));
        }

        private static object UnaryResolutionSignature(JsonElement value)
        {
            DTypeMeta[] items = value.EnumerateArray().Select(item => (ResolutionDType(item) as DType)?.Meta).ToArray();
            return items.Length switch
            {
                1 => new ValueTuple<DTypeMeta>(items[0]),
                2 => (items[0], items[1]),
                3 => (items[0], items[1], items[2]),
                _ => throw new NotSupportedException(),
            };
        }
    }
}
