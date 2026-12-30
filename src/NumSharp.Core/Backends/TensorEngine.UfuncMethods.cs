using System;
using System.Reflection;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public abstract partial class TensorEngine
    {
        internal virtual NDArray ReduceUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
            object initial, NDArray @where, BinaryOp operation)
        {
            if (initial == Missing.Value)
                initial = null;
            return operation switch
            {
                BinaryOp.Add => ReduceAdd(array, axis, keepdims, dtype, @out, initial, @where),
                BinaryOp.Multiply => ReduceProduct(array, axis, keepdims, dtype, @out, initial, @where),
                BinaryOp.Maximum => ReduceAMax(array, axis, keepdims, dtype, @out, initial, @where),
                BinaryOp.Minimum => ReduceAMin(array, axis, keepdims, dtype, @out, initial, @where),
                _ => throw new ArgumentOutOfRangeException(nameof(operation))
            };
        }

        internal virtual NDArray AccumulateUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool multiply)
        {
            ReductionArguments.ValidateParsedArguments(@out, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "accumulate");
            return multiply ? ReduceCumMul(array, ax, dtype, @out) : ReduceCumAdd(array, ax, dtype, @out);
        }

        internal virtual NDArray ReduceAt(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation)
            => throw new NotSupportedException("This tensor engine does not implement ufunc indexed reductions.");

        internal virtual NDArray ReduceOrderedUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
            object initial, NDArray @where, string name)
            => throw new NotSupportedException("This tensor engine does not implement this ufunc reduction.");

        internal virtual NDArray AccumulateOrderedUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray @out, string name)
            => throw new NotSupportedException("This tensor engine does not implement this ufunc accumulation.");

        internal virtual NDArray ReduceAtOrderedUfunc(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out,
            string name)
            => throw new NotSupportedException("This tensor engine does not implement this ufunc indexed reduction.");

        internal virtual NDArray ReduceBits(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
            bool initialGiven, object initial, NDArray @where, BinaryOp operation, bool logical)
            => throw new NotSupportedException("This tensor engine does not implement logical and bitwise reductions.");

        internal virtual NDArray AccumulateBits(NDArray array, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation,
            bool logical)
            => throw new NotSupportedException("This tensor engine does not implement logical and bitwise accumulations.");

        internal virtual NDArray ReduceAtBits(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out,
            BinaryOp operation, bool logical)
            => throw new NotSupportedException("This tensor engine does not implement logical and bitwise indexed reductions.");

        internal virtual NDArray AccumulateExtremum(NDArray array, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation)
            => throw new NotSupportedException("This tensor engine does not implement ufunc accumulations.");

        internal virtual void UpdateAt(NDArray a, object indices, object b, BinaryOp operation, bool logical)
            => throw new NotSupportedException("This tensor engine does not implement this indexed binary operation.");

        internal virtual void UpdateAt(NDArray a, object indices, UnaryOp operation, string name = null)
            => throw new NotSupportedException("This tensor engine does not implement this indexed unary operation.");

        internal virtual void UpdateTextAt(NDArray a, object indices, string name)
            => throw new NotSupportedException("This tensor engine does not implement this indexed text operation.");

        internal virtual void UpdateAt(NDArray a, object indices, object b, ComparisonOp operation)
            => throw new NotSupportedException("This tensor engine does not implement this indexed comparison.");

        internal virtual void UpdateAt(NDArray a, object indices, object b, bool maximum)
            => throw new NotSupportedException("This tensor engine does not implement in-place ufunc indexing.");
    }
}
