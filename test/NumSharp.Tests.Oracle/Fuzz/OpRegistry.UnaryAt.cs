using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static NDArray ApplyUnaryAtSurface(string op, IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands)
        {
            Action<NDArray, object> call = op switch
            {
                "ufunc.positive.at" => np.ufunc.positive.at,
                "ufunc.sign.at" => np.ufunc.sign.at,
                "ufunc.reciprocal.at" => np.ufunc.reciprocal.at,
                "ufunc.invert.at" => np.ufunc.invert.at,
                "ufunc.logical_not.at" => np.ufunc.logical_not.at,
                "ufunc.sqrt.at" => np.ufunc.sqrt.at,
                "ufunc.cbrt.at" => np.ufunc.cbrt.at,
                "ufunc.exp.at" => np.ufunc.exp.at,
                "ufunc.exp2.at" => np.ufunc.exp2.at,
                "ufunc.expm1.at" => np.ufunc.expm1.at,
                "ufunc.log.at" => np.ufunc.log.at,
                "ufunc.log2.at" => np.ufunc.log2.at,
                "ufunc.log10.at" => np.ufunc.log10.at,
                "ufunc.log1p.at" => np.ufunc.log1p.at,
                "ufunc.sin.at" => np.ufunc.sin.at,
                "ufunc.cos.at" => np.ufunc.cos.at,
                "ufunc.tan.at" => np.ufunc.tan.at,
                "ufunc.arcsin.at" => np.ufunc.arcsin.at,
                "ufunc.arccos.at" => np.ufunc.arccos.at,
                "ufunc.arctan.at" => np.ufunc.arctan.at,
                "ufunc.isfinite.at" => np.ufunc.isfinite.at,
                "ufunc.isinf.at" => np.ufunc.isinf.at,
                "ufunc.isnan.at" => np.ufunc.isnan.at,
                "ufunc.signbit.at" => np.ufunc.signbit.at,
                "ufunc.floor.at" => np.ufunc.floor.at,
                "ufunc.ceil.at" => np.ufunc.ceil.at,
                "ufunc.trunc.at" => np.ufunc.trunc.at,
                "ufunc.rint.at" => np.ufunc.rint.at,
                "ufunc.arccosh.at" => np.ufunc.arccosh.at,
                "ufunc.arcsinh.at" => np.ufunc.arcsinh.at,
                "ufunc.arctanh.at" => np.ufunc.arctanh.at,
                "ufunc.bitwise_count.at" => np.ufunc.bitwise_count.at,
                "ufunc.conjugate.at" => np.ufunc.conjugate.at,
                "ufunc.cosh.at" => np.ufunc.cosh.at,
                "ufunc.deg2rad.at" => np.ufunc.deg2rad.at,
                "ufunc.degrees.at" => np.ufunc.degrees.at,
                "ufunc.fabs.at" => np.ufunc.fabs.at,
                "ufunc.isnat.at" => np.ufunc.isnat.at,
                "ufunc.rad2deg.at" => np.ufunc.rad2deg.at,
                "ufunc.radians.at" => np.ufunc.radians.at,
                "ufunc.sinh.at" => np.ufunc.sinh.at,
                "ufunc.spacing.at" => np.ufunc.spacing.at,
                "ufunc.tanh.at" => np.ufunc.tanh.at,
                _ => throw new NotSupportedException($"op '{op}' is not registered in OpRegistry")
            };
            NDArray target = operands[0];
            object indices = SurfaceAtIndex(parameters["indices"], operands);
            if (parameters.TryGetValue("errstate", out JsonElement policy))
            {
                using IDisposable scope = np.errstate(all: policy.GetString());
                call(target, indices);
            }
            else
                call(target, indices);
            return target;
        }
    }

    public partial class FuzzCorpusTests
    {
        [Microsoft.VisualStudio.TestTools.UnitTesting.TestMethod]
        [Microsoft.VisualStudio.TestTools.UnitTesting.TestCategory("FuzzMatrix")]
        public void UnaryIndexedUfuncs() => RunHostLibmCorpus("unary_at.jsonl");

        [Microsoft.VisualStudio.TestTools.UnitTesting.TestMethod]
        [Microsoft.VisualStudio.TestTools.UnitTesting.TestCategory("FuzzMatrix")]
        public void PortableUnaryIndexedUfuncs()
        {
            if (OperatingSystem.IsWindows())
                Microsoft.VisualStudio.TestTools.UnitTesting.Assert.Inconclusive("The Windows test replays every indexed unary case.");
            RunCorpus("unary_at.jsonl", static c => c.Error?.Type == "IndexError" || c.Op is
                "ufunc.positive.at" or "ufunc.invert.at" or "ufunc.logical_not.at" or "ufunc.isfinite.at" or
                "ufunc.isinf.at" or "ufunc.isnan.at" or "ufunc.signbit.at" or "ufunc.bitwise_count.at" or
                "ufunc.conjugate.at" or "ufunc.deg2rad.at" or "ufunc.degrees.at" or "ufunc.fabs.at" or
                "ufunc.isnat.at" or "ufunc.rad2deg.at" or "ufunc.radians.at" or "ufunc.floor.at" or "ufunc.ceil.at" or
                "ufunc.trunc.at" or "ufunc.rint.at", minimumSelected: 1253);
        }
    }
}
