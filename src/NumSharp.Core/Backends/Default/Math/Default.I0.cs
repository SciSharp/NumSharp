// NumPy's np.i0 (numpy/lib/_function_base_impl.py) as DefaultEngine's member: the null check, the text parse and
// one fused pass over the node, which picks the per-precision cephes method np.i0.cs keeps (np.kaiser shares the double one).

using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <inheritdoc />
        public override NDArray I0(NDArray x)
        {
            if (x is null) throw new ArgumentNullException(nameof(x));
            // NumPy: `if x.dtype.kind != 'f': x = x.astype(float)` — a text array is parsed into float64 (each element by
            // float()), then I0 runs on the numbers.
            using var parsed = Backends.Strings.NDStringUfuncs.IsText(x) ? x.astype(np.float64) : null;
            if (parsed is not null)
                x = parsed;

            // The node has a method for each float dtype, because the series is bit-exact only when it is run in the operand's own
            // (NDExprI0 in NDExpr.Functions.cs), and NumPy's refusal of complex numbers.
            return Evaluate(NDExpr.I0(x)).MarkExplicitZeroDimArray();
        }
    }
}
