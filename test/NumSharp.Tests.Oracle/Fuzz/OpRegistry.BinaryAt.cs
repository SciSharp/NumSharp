using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static bool TryApplyIndexedBinarySurface(string op, IReadOnlyDictionary<string, JsonElement> parameters,
            NDArray[] operands, out NDArray result)
        {
            Action<NDArray, object, object> apply = op switch
            {
                "ufunc.floor_divide.at" => np.ufunc.floor_divide.at,
                "ufunc.power.at" => np.ufunc.power.at,
                "ufunc.float_power.at" => np.ufunc.float_power.at,
                "ufunc.fmod.at" => np.ufunc.fmod.at,
                "ufunc.ldexp.at" => np.ufunc.ldexp.at,
                "ufunc.equal.at" => np.ufunc.equal.at,
                "ufunc.not_equal.at" => np.ufunc.not_equal.at,
                "ufunc.less.at" => np.ufunc.less.at,
                "ufunc.less_equal.at" => np.ufunc.less_equal.at,
                "ufunc.greater.at" => np.ufunc.greater.at,
                "ufunc.greater_equal.at" => np.ufunc.greater_equal.at,
                "ufunc.left_shift.at" => np.ufunc.left_shift.at,
                "ufunc.right_shift.at" => np.ufunc.right_shift.at,
                "ufunc.gcd.at" => np.ufunc.gcd.at,
                "ufunc.lcm.at" => np.ufunc.lcm.at,
                "ufunc.hypot.at" => np.ufunc.hypot.at,
                "ufunc.arctan2.at" => np.ufunc.arctan2.at,
                "ufunc.logaddexp.at" => np.ufunc.logaddexp.at,
                "ufunc.logaddexp2.at" => np.ufunc.logaddexp2.at,
                "ufunc.nextafter.at" => np.ufunc.nextafter.at,
                "ufunc.copysign.at" => np.ufunc.copysign.at,
                "ufunc.heaviside.at" => np.ufunc.heaviside.at,
                _ => null
            };
            if (apply is null)
            {
                result = null;
                return false;
            }
            result = operands[0];
            NDArray value = parameters.ContainsKey("overlap") ? result : operands[1];
            object indices = SurfaceAtIndex(parameters["indices"], operands);
            using IDisposable errorPolicy = parameters.ContainsKey("raise") ? np.errstate(all: "raise") : null;
            apply(result, indices, value);
            return true;
        }
    }
}
