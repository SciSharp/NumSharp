using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static NDMaskedArray ApplyMaskedUfuncExtension(string name, IReadOnlyDictionary<string, JsonElement> parameters,
            NDMaskedArray[] operands)
        {
            // Outer has no axis or dtype parameters.
            if (name.EndsWith(".outer", StringComparison.Ordinal))
            {
                return name switch
                {
                    "bitwise_and.outer" => np.ufunc.ma.bitwise_and.outer(operands[0], operands[1]),
                    "bitwise_or.outer" => np.ufunc.ma.bitwise_or.outer(operands[0], operands[1]),
                    "bitwise_xor.outer" => np.ufunc.ma.bitwise_xor.outer(operands[0], operands[1]),
                    "subtract.outer" => np.ufunc.ma.subtract.outer(operands[0], operands[1]),
                    "hypot.outer" => np.ufunc.ma.hypot.outer(operands[0], operands[1]),
                    "arctan2.outer" => np.ufunc.ma.arctan2.outer(operands[0], operands[1]),
                    "equal.outer" => np.ufunc.ma.equal.outer(operands[0], operands[1]),
                    "not_equal.outer" => np.ufunc.ma.not_equal.outer(operands[0], operands[1]),
                    "less.outer" => np.ufunc.ma.less.outer(operands[0], operands[1]),
                    "less_equal.outer" => np.ufunc.ma.less_equal.outer(operands[0], operands[1]),
                    "greater.outer" => np.ufunc.ma.greater.outer(operands[0], operands[1]),
                    "greater_equal.outer" => np.ufunc.ma.greater_equal.outer(operands[0], operands[1]),
                    _ => throw new InvalidOperationException(name),
                };
            }

            NDAxis? axis = parameters.TryGetValue("axis", out JsonElement requested) ? requested.ValueKind switch
            {
                JsonValueKind.Null => (NDAxis?)null,
                JsonValueKind.Array => new NDAxis(ParseIntArray(requested)),
                _ => new NDAxis(requested.GetInt32()),
            } : (NDAxis?)0;
            DType dtype = SurfDType(parameters, "dtype");
            return name switch
            {
                "bitwise_and.reduce" => np.ufunc.ma.bitwise_and.reduce(operands[0], axis, dtype),
                "bitwise_and.accumulate" => np.ufunc.ma.bitwise_and.accumulate(operands[0], axis),
                "bitwise_or.reduce" => np.ufunc.ma.bitwise_or.reduce(operands[0], axis, dtype),
                "bitwise_or.accumulate" => np.ufunc.ma.bitwise_or.accumulate(operands[0], axis),
                "bitwise_xor.reduce" => np.ufunc.ma.bitwise_xor.reduce(operands[0], axis, dtype),
                "bitwise_xor.accumulate" => np.ufunc.ma.bitwise_xor.accumulate(operands[0], axis),
                "subtract.reduce" => np.ufunc.ma.subtract.reduce(operands[0], axis, dtype),
                "subtract.accumulate" => np.ufunc.ma.subtract.accumulate(operands[0], axis),
                "hypot.reduce" => np.ufunc.ma.hypot.reduce(operands[0], axis, dtype),
                "hypot.accumulate" => np.ufunc.ma.hypot.accumulate(operands[0], axis),
                "arctan2.reduce" => np.ufunc.ma.arctan2.reduce(operands[0], axis, dtype),
                "arctan2.accumulate" => np.ufunc.ma.arctan2.accumulate(operands[0], axis),
                "equal.accumulate" => np.ufunc.ma.equal.accumulate(operands[0], axis),
                "not_equal.accumulate" => np.ufunc.ma.not_equal.accumulate(operands[0], axis),
                "less.accumulate" => np.ufunc.ma.less.accumulate(operands[0], axis),
                "less_equal.accumulate" => np.ufunc.ma.less_equal.accumulate(operands[0], axis),
                "greater.accumulate" => np.ufunc.ma.greater.accumulate(operands[0], axis),
                "greater_equal.accumulate" => np.ufunc.ma.greater_equal.accumulate(operands[0], axis),
                _ => throw new InvalidOperationException(name),
            };
        }
    }
}
