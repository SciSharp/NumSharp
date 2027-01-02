// NumPy's np.sinc (numpy/lib/_function_base_impl.py) as DefaultEngine's member: NumPy's four statements fused into
// one pass of this engine's Evaluate (np.evaluate's member). The facade is Math/np.sinc.cs.

using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <inheritdoc />
        public override NDArray Sinc(NDArray x)
        {
            // NumPy's sinc starts with pi * x, a Python float times text: multiply has no such loop. A StringDType x puts a
            // new-style DType into the key, so the dispatcher names the classes (pi is the weak _PyFloatDType); a fixed-width
            // x meets the legacy resolver, which names float64.
            if (Backends.Strings.NDStringUfuncs.IsVString(x))
                throw Backends.Strings.NDStringUfuncs.VStringNoLoop("multiply", new object[] { DTypeRegistry.PyFloat, x.dtype.Meta });
            if (Backends.Strings.NDStringUfuncs.IsString(x)) throw Backends.Strings.NDStringUfuncs.NoLoop("multiply", np.float64, x.dtype);
            // NumPy's implicit `asanyarray(None)` failure, given a clear identity here.
            if (x is null)
                throw new ArgumentNullException(nameof(x));

            // One fused pass (np.evaluate's member, its default options): the operand is read once, the result written
            // once. The node has NumPy's statements (NDExprSinc in NDExpr.Functions.cs).
            return Evaluate(NDExpr.Sinc(x));
        }
    }
}
