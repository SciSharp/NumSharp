using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise inverse sine (arcsin) using IL-generated kernels.
        /// </summary>
        public override NDArray ASin(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "arcsin", nd, null, @out, where);
            // NumPy validation order: the where bool check is argument
            // parsing -- it precedes loop resolution (the dtype= no-loop
            // raise inside ResolveUnaryFloatReturnType).
            ValidateWhereMask(where);
            return ExecuteTrackedUnary(nd, UnaryOp.ASin, ResolveUnaryFloatReturnType(nd, typeCode, "arcsin"), @out, where);
        }
    }
}
