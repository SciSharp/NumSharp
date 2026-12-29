using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static NDArray ApplyComparisonReduction(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            NDAxis? axis = SurfaceUfuncAxis(p);
            DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
            using NDArray textInput = p.TryGetValue("in_descr", out JsonElement inputDescriptor)
                ? ops[0].view(np.dtype(inputDescriptor.GetString())) : null;
            using NDArray textOutput = p.TryGetValue("out_descr", out JsonElement outputDescriptor)
                ? ops[1].view(np.dtype(outputDescriptor.GetString())) : null;
            NDArray input = textInput ?? ops[0];
            NDArray output = textOutput ?? (p.ContainsKey("out") ? ops[1] : null);
            NDArray mask = p.ContainsKey("mask") ? ops[^1] : null;
            object initial = !p.TryGetValue("initial", out JsonElement seed) ? Missing.Value
                : seed.ValueKind == JsonValueKind.Null ? null : seed.GetInt64();
            NDArray result = op switch
            {
                "ufunc.equal.reduce" => np.ufunc.equal.reduce(input, axis, dtype, output, ParseKeepdims(p), initial, mask),
                "ufunc.not_equal.reduce" => np.ufunc.not_equal.reduce(input, axis, dtype, output, ParseKeepdims(p), initial, mask),
                "ufunc.less.reduce" => np.ufunc.less.reduce(input, axis, dtype, output, ParseKeepdims(p), initial, mask),
                "ufunc.less_equal.reduce" => np.ufunc.less_equal.reduce(input, axis, dtype, output, ParseKeepdims(p), initial, mask),
                "ufunc.greater.reduce" => np.ufunc.greater.reduce(input, axis, dtype, output, ParseKeepdims(p), initial, mask),
                "ufunc.greater_equal.reduce" => np.ufunc.greater_equal.reduce(input, axis, dtype, output, ParseKeepdims(p), initial, mask),
                "ufunc.equal.accumulate" => np.ufunc.equal.accumulate(input, axis, dtype, output),
                "ufunc.not_equal.accumulate" => np.ufunc.not_equal.accumulate(input, axis, dtype, output),
                "ufunc.less.accumulate" => np.ufunc.less.accumulate(input, axis, dtype, output),
                "ufunc.less_equal.accumulate" => np.ufunc.less_equal.accumulate(input, axis, dtype, output),
                "ufunc.greater.accumulate" => np.ufunc.greater.accumulate(input, axis, dtype, output),
                "ufunc.greater_equal.accumulate" => np.ufunc.greater_equal.accumulate(input, axis, dtype, output),
                "ufunc.equal.reduceat" => np.ufunc.equal.reduceat(input, ParseIntArray(p["indices"]), axis, dtype, output),
                "ufunc.not_equal.reduceat" => np.ufunc.not_equal.reduceat(input, ParseIntArray(p["indices"]), axis, dtype, output),
                "ufunc.less.reduceat" => np.ufunc.less.reduceat(input, ParseIntArray(p["indices"]), axis, dtype, output),
                "ufunc.less_equal.reduceat" => np.ufunc.less_equal.reduceat(input, ParseIntArray(p["indices"]), axis, dtype, output),
                "ufunc.greater.reduceat" => np.ufunc.greater.reduceat(input, ParseIntArray(p["indices"]), axis, dtype, output),
                "ufunc.greater_equal.reduceat" => np.ufunc.greater_equal.reduceat(input, ParseIntArray(p["indices"]), axis, dtype, output),
                _ => throw new NotSupportedException(op)
            };
            if (textOutput is null)
                return result;
            if (!ReferenceEquals(result, textOutput))
                throw new InvalidOperationException("Comparison fold must return its destination.");
            return ops[1];
        }
    }
}
