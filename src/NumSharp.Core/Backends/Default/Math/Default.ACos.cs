using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise inverse cosine (arccos) using IL-generated kernels.
        /// </summary>
        public override NDArray ACos(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "arccos", nd, null, @out, where);
            // NumPy validation order: the where bool check is argument
            // parsing -- it precedes loop resolution (the dtype= no-loop
            // raise inside ResolveUnaryFloatReturnType).
            ValidateWhereMask(where);
            return ExecuteTrackedUnary(nd, UnaryOp.ACos, ResolveUnaryFloatReturnType(nd, typeCode, "arccos"), @out, where);
        }
    }
}
