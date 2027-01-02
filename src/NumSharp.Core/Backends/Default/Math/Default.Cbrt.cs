using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise cube root using IL-generated kernels.
        /// Computes the cube root of each element.
        /// </summary>
        public override NDArray Cbrt(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "cbrt", nd, null, @out, where);
            // NumPy validation order: the where bool check is argument
            // parsing -- it precedes loop resolution (the dtype= no-loop
            // raise inside ResolveUnaryFloatReturnType).
            ValidateWhereMask(where);

            // An explicit complex signature is unavailable for every input,
            // including an empty operand. Match the float-only fabs loop.
            if (typeCode == NPTypeCode.Complex)
                throw new IncorrectTypeException(
                    "No loop matching the specified signature and casting was found for ufunc cbrt");

            // cbrt has no complex loop, so a complex input with no explicit dtype reaches no loop:
            // NumPy raises the generic ufunc TypeError (NOT the kernel's NotSupportedException) and
            // validates the LOOP, not the data — so a zero-size complex operand is rejected too
            // (probed 2.4.2). Same guard shape as np.fabs; resolves the oracle K4/K5 excuses.
            if (typeCode is null && nd.GetTypeCode == NPTypeCode.Complex)
                throw new TypeError(
                    "ufunc 'cbrt' not supported for the input types, and the inputs " +
                    "could not be safely coerced to any supported types according to the casting rule ''safe''");

            return ExecuteUnaryOp(nd, UnaryOp.Cbrt, ResolveUnaryFloatReturnType(nd, typeCode, "cbrt"), @out, where);
        }
    }
}
