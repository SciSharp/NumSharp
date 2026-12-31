using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string UFuncObjectText(IReadOnlyDictionary<string, JsonElement> p, NDArray[] operands)
        {
            NDUFunc f = np.ufunc.Get(SurfStr(p, "operation"));
            string api = SurfStr(p, "api");
            switch (api)
            {
                case "ufunc.__doc__": return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(f.__doc__)));
                case "ufunc.__name__":
                    return ReferenceEquals(f, np.ufunc.Get(f.__name__)) ? f.__name__ : "alias did not reuse the canonical ufunc";
                case "ufunc.__repr__": return f.__repr__();
                case "ufunc.__signature__": return f.__signature__;
                case "ufunc.__str__":
                {
                    string value = f.__str__();
                    return f.ToString() == value ? value : "ToString and __str__ differed";
                }
                case "ufunc.identity":
                    return f.identity switch
                    {
                        null => "None",
                        double d when double.IsNegativeInfinity(d) => "-inf",
                        object value => Convert.ToString(value, CultureInfo.InvariantCulture),
                    };
                case "ufunc.nargs": return f.nargs.ToString(CultureInfo.InvariantCulture);
                case "ufunc.nin": return f.nin.ToString(CultureInfo.InvariantCulture);
                case "ufunc.nout": return f.nout.ToString(CultureInfo.InvariantCulture);
                case "ufunc.ntypes": return f.ntypes.ToString(CultureInfo.InvariantCulture);
                case "ufunc.signature": return f.signature ?? "None";
                case "ufunc.types": return string.Join(",", f.types);
                case "ufunc.__call__":
                {
                    string kind = p["case"].GetString();
                    if (kind == "masked-out")
                    {
                        object result = f.__call__(operands[0], operands[1], @out: operands[2], where: operands[3]);
                        return $"{ReferenceEquals(result, operands[2])}:{UFuncArrayText((NDArray)result)}";
                    }
                    if (kind == "single-keyword-output")
                        return UFuncResultText(f.__call__(operands[0], @out: operands[1]));
                    if (kind is "one-positional-output" or "both-positional-outputs" or "masked-positional-outputs")
                    {
                        NDArray where = kind == "masked-positional-outputs" ? operands[^1] : null;
                        (NDArray first, NDArray second) = kind == "one-positional-output"
                            ? ((NDArray, NDArray))f.__call__(operands[0], operands[1])
                            : f.nin == 1
                                ? ((NDArray, NDArray))f.__call__(operands[0], operands[1], operands[2], where: where)
                                : ((NDArray, NDArray))f.__call__(operands[0], operands[1], operands[2], operands[3], where: where);
                        try
                        {
                            bool preserved = ReferenceEquals(first, operands[f.nin]) &&
                                (kind == "one-positional-output" || ReferenceEquals(second, operands[f.nin + 1]));
                            return $"{preserved}:{UFuncArrayText(first)}/{UFuncArrayText(second)}";
                        }
                        finally
                        {
                            if (kind == "one-positional-output")
                                second.Dispose();
                        }
                    }
                    return UFuncResultText(f.__call__(operands[0], operands.Length == 1 ? null : operands[1]));
                }
                case "ufunc.reduce": return UFuncResultText(f.reduce(operands[0], axis: -1));
                case "ufunc.accumulate": return UFuncResultText(f.accumulate(operands[0], axis: -1));
                case "ufunc.reduceat": return UFuncResultText(f.reduceat(operands[0], operands[1], axis: -1));
                case "ufunc.outer": return UFuncResultText(f.outer(operands[0], operands[1]));
                case "ufunc.at":
                    if (operands.Length == 2)
                        f.at(operands[0], operands[1]);
                    else
                        f.at(operands[0], operands[1], operands[2]);
                    return UFuncArrayText(operands[0]);
                case "ufunc.resolve_dtypes":
                    return UFuncTypeText(f, p["case"]);
                default:
                    throw new NotSupportedException(api);
            }
        }

        private static string UFuncTypeText(NDUFunc f, JsonElement operands)
        {
            DType Read(int index) => operands[index].ValueKind == JsonValueKind.Null ? null : np.dtype(operands[index].GetString());

            switch (operands.GetArrayLength())
            {
                case 2:
                {
                    (DType first, DType second) = f.resolve_dtypes((Read(0), Read(1)));
                    return $"{first.name},{second.name}";
                }
                case 3:
                {
                    (DType first, DType second, DType third) = f.resolve_dtypes((Read(0), Read(1), Read(2)));
                    return $"{first.name},{second.name},{third.name}";
                }
                case 4:
                {
                    (DType first, DType second, DType third, DType fourth) = f.resolve_dtypes((Read(0), Read(1), Read(2), Read(3)));
                    return $"{first.name},{second.name},{third.name},{fourth.name}";
                }
                default:
                    throw new InvalidOperationException("Expected a dtype tuple of length two through four.");
            }
        }

        private static string UFuncResultText(object value)
        {
            if (value is ValueTuple<NDArray, NDArray> pair)
            {
                using NDArray first = pair.Item1;
                using NDArray second = pair.Item2;
                return $"{UFuncArrayText(first)}/{UFuncArrayText(second)}";
            }
            using NDArray result = (NDArray)value;
            return UFuncArrayText(result);
        }

        private static string UFuncArrayText(NDArray array)
            => $"{array.dtype.name}:{string.Join(",", array.shape)}:{Convert.ToHexString(array.tobytes())}";
    }
}
