using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise log(1 + x) using IL-generated kernels.
        /// </summary>
        public override NDArray Log1p(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "log1p", nd, null, @out, where);
            // NumPy validation order: the where bool check is argument
            // parsing -- it precedes loop resolution (the dtype= no-loop
            // raise inside ResolveUnaryFloatReturnType).
            ValidateWhereMask(where);
            return ExecuteTrackedUnary(nd, UnaryOp.Log1p, ResolveUnaryFloatReturnType(nd, typeCode, "log1p"), @out, where);
        }
    }
}
