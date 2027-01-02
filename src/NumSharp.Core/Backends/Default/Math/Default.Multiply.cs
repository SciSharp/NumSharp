using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise multiplication using IL-generated kernels.
        /// Supports all 144 type combinations with automatic type promotion.
        /// </summary>
        public override NDArray Multiply(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            if (HasTemporalOperand(lhs, rhs))
                return ExecuteTemporalMultiply(lhs, rhs, dtype, @out, where);

            if (TryPlainBinary(lhs, rhs, BinaryOp.Multiply, dtype, @out, where) is { } plain)
                return plain;

            NPTypeCode? typeCode = UfuncLoopCode(dtype, "multiply", lhs, rhs, @out, where);
            return ExecuteBinaryOp(lhs, rhs, BinaryOp.Multiply, @out, where, typeCode);
        }
    }
}
