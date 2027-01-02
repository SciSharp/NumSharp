using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static NDMaskedArray ApplyMaskedUfuncUnary(string name, IReadOnlyDictionary<string, JsonElement> p,
            NDMaskedArray target)
        {
            NDAxis? axis = p.TryGetValue("axis", out JsonElement requested) ? requested.ValueKind switch
            {
                JsonValueKind.Null => (NDAxis?)null,
                JsonValueKind.Array => new NDAxis(ParseIntArray(requested)),
                _ => new NDAxis(requested.GetInt32()),
            } : name is "maximum.reduce" or "minimum.reduce" ? null : (NDAxis?)0;
            DType dtype = SurfDType(p, "dtype");
            return name switch
            {
                "add.accumulate" => np.ufunc.ma.add.accumulate(target, axis),
                "multiply.reduce" => np.ufunc.ma.multiply.reduce(target, axis, dtype),
                "maximum.reduce" => np.ufunc.ma.maximum.reduce(target, axis),
                "minimum.reduce" => np.ufunc.ma.minimum.reduce(target, axis),
                "logical_and.reduce" => np.ufunc.ma.logical_and.reduce(target, axis, dtype),
                "logical_or.reduce" => np.ufunc.ma.logical_or.reduce(target, axis, dtype),
                "logical_xor.reduce" => np.ufunc.ma.logical_xor.reduce(target, axis, dtype),
                "logical_and.accumulate" => np.ufunc.ma.logical_and.accumulate(target, axis),
                "logical_or.accumulate" => np.ufunc.ma.logical_or.accumulate(target, axis),
                "logical_xor.accumulate" => np.ufunc.ma.logical_xor.accumulate(target, axis),
                _ => throw new InvalidOperationException(name),
            };
        }
    }
}
