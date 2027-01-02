using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static NDArray ApplyOrderedFold(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] operands)
        {
            NDAxis? axis = SurfaceUfuncAxis(p);
            DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
            NDArray output = p.ContainsKey("out") ? operands[1] : null;
            NDArray mask = p.ContainsKey("mask") ? operands[^1] : null;
            object initial = !p.TryGetValue("initial", out JsonElement init) ? Missing.Value
                : init.ValueKind == JsonValueKind.Null ? null : init.GetInt64();
            bool keepdims = ParseKeepdims(p);
            int[] indices = p.TryGetValue("indices", out JsonElement index) ? ParseIntArray(index) : null;
            using IDisposable errors = p.ContainsKey("err") ? np.errstate(all: SurfStr(p, "err")) : null;
            return op switch
            {
                "ufunc.ldexp.reduce" => np.ufunc.ldexp.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.subtract.reduce" => np.ufunc.subtract.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.true_divide.reduce" => np.ufunc.true_divide.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.floor_divide.reduce" => np.ufunc.floor_divide.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.power.reduce" => np.ufunc.power.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.float_power.reduce" => np.ufunc.float_power.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.remainder.reduce" => np.ufunc.remainder.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.fmod.reduce" => np.ufunc.fmod.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.left_shift.reduce" => np.ufunc.left_shift.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.right_shift.reduce" => np.ufunc.right_shift.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.gcd.reduce" => np.ufunc.gcd.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.lcm.reduce" => np.ufunc.lcm.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.hypot.reduce" => np.ufunc.hypot.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.arctan2.reduce" => np.ufunc.arctan2.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.logaddexp.reduce" => np.ufunc.logaddexp.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.logaddexp2.reduce" => np.ufunc.logaddexp2.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.nextafter.reduce" => np.ufunc.nextafter.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.copysign.reduce" => np.ufunc.copysign.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.heaviside.reduce" => np.ufunc.heaviside.reduce(operands[0], axis, dtype, output, keepdims, initial, mask),
                "ufunc.subtract.accumulate" => np.ufunc.subtract.accumulate(operands[0], axis, dtype, output),
                "ufunc.true_divide.accumulate" => np.ufunc.true_divide.accumulate(operands[0], axis, dtype, output),
                "ufunc.floor_divide.accumulate" => np.ufunc.floor_divide.accumulate(operands[0], axis, dtype, output),
                "ufunc.power.accumulate" => np.ufunc.power.accumulate(operands[0], axis, dtype, output),
                "ufunc.float_power.accumulate" => np.ufunc.float_power.accumulate(operands[0], axis, dtype, output),
                "ufunc.remainder.accumulate" => np.ufunc.remainder.accumulate(operands[0], axis, dtype, output),
                "ufunc.fmod.accumulate" => np.ufunc.fmod.accumulate(operands[0], axis, dtype, output),
                "ufunc.left_shift.accumulate" => np.ufunc.left_shift.accumulate(operands[0], axis, dtype, output),
                "ufunc.right_shift.accumulate" => np.ufunc.right_shift.accumulate(operands[0], axis, dtype, output),
                "ufunc.gcd.accumulate" => np.ufunc.gcd.accumulate(operands[0], axis, dtype, output),
                "ufunc.lcm.accumulate" => np.ufunc.lcm.accumulate(operands[0], axis, dtype, output),
                "ufunc.hypot.accumulate" => np.ufunc.hypot.accumulate(operands[0], axis, dtype, output),
                "ufunc.arctan2.accumulate" => np.ufunc.arctan2.accumulate(operands[0], axis, dtype, output),
                "ufunc.logaddexp.accumulate" => np.ufunc.logaddexp.accumulate(operands[0], axis, dtype, output),
                "ufunc.logaddexp2.accumulate" => np.ufunc.logaddexp2.accumulate(operands[0], axis, dtype, output),
                "ufunc.nextafter.accumulate" => np.ufunc.nextafter.accumulate(operands[0], axis, dtype, output),
                "ufunc.copysign.accumulate" => np.ufunc.copysign.accumulate(operands[0], axis, dtype, output),
                "ufunc.heaviside.accumulate" => np.ufunc.heaviside.accumulate(operands[0], axis, dtype, output),
                "ufunc.subtract.reduceat" => np.ufunc.subtract.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.true_divide.reduceat" => np.ufunc.true_divide.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.floor_divide.reduceat" => np.ufunc.floor_divide.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.power.reduceat" => np.ufunc.power.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.float_power.reduceat" => np.ufunc.float_power.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.remainder.reduceat" => np.ufunc.remainder.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.fmod.reduceat" => np.ufunc.fmod.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.left_shift.reduceat" => np.ufunc.left_shift.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.right_shift.reduceat" => np.ufunc.right_shift.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.gcd.reduceat" => np.ufunc.gcd.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.lcm.reduceat" => np.ufunc.lcm.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.hypot.reduceat" => np.ufunc.hypot.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.arctan2.reduceat" => np.ufunc.arctan2.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.logaddexp.reduceat" => np.ufunc.logaddexp.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.logaddexp2.reduceat" => np.ufunc.logaddexp2.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.nextafter.reduceat" => np.ufunc.nextafter.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.copysign.reduceat" => np.ufunc.copysign.reduceat(operands[0], indices, axis, dtype, output),
                "ufunc.heaviside.reduceat" => np.ufunc.heaviside.reduceat(operands[0], indices, axis, dtype, output),
                _ => throw new NotSupportedException($"No oracle dispatcher for {op}.")
            };
        }
    }
}
