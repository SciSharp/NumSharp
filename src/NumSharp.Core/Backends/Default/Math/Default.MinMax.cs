using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // Element-wise min/max ufuncs, routed through the same IL-generated binary kernel
        // pipeline as Add/Subtract/etc. (broadcasting, NEP50 promotion, out=, where=, all
        // execution paths). maximum/minimum PROPAGATE NaN (NumPy: a NaN operand wins);
        // fmax/fmin IGNORE NaN (the non-NaN operand wins). The op-specific NaN semantics live
        // in DirectILKernelGenerator's EmitScalarOperation / EmitVectorOperation.

        /// <summary>Element-wise maximum, NaN-propagating (np.maximum).</summary>
        public override NDArray Maximum(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
            => ExecuteExtremum(lhs, rhs, BinaryOp.Maximum, dtype, @out, where);

        /// <summary>Element-wise minimum, NaN-propagating (np.minimum).</summary>
        public override NDArray Minimum(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
            => ExecuteExtremum(lhs, rhs, BinaryOp.Minimum, dtype, @out, where);

        /// <summary>Element-wise maximum, NaN-ignoring (np.fmax).</summary>
        public override NDArray FMax(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
            => ExecuteExtremum(lhs, rhs, BinaryOp.FMax, dtype, @out, where);

        /// <summary>Element-wise minimum, NaN-ignoring (np.fmin).</summary>
        public override NDArray FMin(NDArray lhs, NDArray rhs, DType dtype = null, NDArray @out = null, NDArray where = null)
            => ExecuteExtremum(lhs, rhs, BinaryOp.FMin, dtype, @out, where);

        private NDArray ExecuteExtremum(NDArray lhs, NDArray rhs, BinaryOp op, DType dtype, NDArray @out, NDArray where)
        {
            if (HasTemporalOperand(lhs, rhs))
                return ExecuteTemporalExtremum(lhs, rhs, op, dtype, @out, where);
            NDArray result = ExecuteBinaryOp(lhs, rhs, op, @out, where,
                UfuncLoopCode(dtype, UfuncName(op), lhs, rhs, @out, where));
            if (@out is null && (lhs.dtype.Meta is LegacyBuiltinDTypeMeta { OwnsTypeCode: false } ||
                                 rhs.dtype.Meta is LegacyBuiltinDTypeMeta { OwnsTypeCode: false }))
                return NDArray.PreserveUfuncResultDescriptor(result, @out, lhs, rhs, dtype ?? DTypePromotion.PromoteTypes(lhs.dtype, rhs.dtype));
            return result;
        }
    }
}
