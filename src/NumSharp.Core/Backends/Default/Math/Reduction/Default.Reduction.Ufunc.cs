using System;
using System.Reflection;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Utilities;
using static NumSharp.Backends.NumPyMinMaxReduce;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        internal override NDArray ReduceUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
            object initial, NDArray @where, BinaryOp operation)
        {
            UfuncLoopCode(dtype);
            if (@where is { WasPythonBool: true } && IsTrueScalarMask(@where))
                @where = null;
            if (HasTemporalReductionOperand(array, dtype, @out))
            {
                if (operation != BinaryOp.Multiply)
                    return ReduceTemporal(array, axis, dtype, @out, keepdims, initial, @where, operation);
                if (IsTemporal(array.dtype))
                    throw new UFuncBinaryResolutionError("multiply", array.dtype, array.dtype);
            }
            RejectUnsupportedReductionOperands(array, dtype, @out, "reduce");

            NDArray result;
            if (operation is BinaryOp.Add or BinaryOp.Multiply)
            {
                bool startFromFirst = initial is null;
                if (startFromFirst || NeedsBufferedArithmeticOut(array, dtype, @out))
                    result = AddMulNumPy(array, axis, keepdims, dtype, @out, initial == Missing.Value ? null : initial, @where,
                        multiply: operation == BinaryOp.Multiply, startFromFirst);
                else
                    result = base.ReduceUfunc(array, axis, dtype, @out, keepdims, initial, @where, operation);
            }
            else if (operation is BinaryOp.FMax or BinaryOp.FMin || dtype is not null || IsTrueScalarMask(@where))
            {
                result = MaxMinNumPy(array, axis, @out, keepdims, initial == Missing.Value ? null : initial, @where,
                    ExtremumReductionOperation(operation), dtype, treatTrueScalarAsNoMask: false);
            }
            else
            {
                result = base.ReduceUfunc(array, axis, dtype, @out, keepdims, initial, @where, operation);
            }
            return PreserveReductionDescriptor(result, array, dtype, @out);
        }

        private static MinMaxOp ExtremumReductionOperation(BinaryOp operation)
            => operation switch
            {
                BinaryOp.Maximum => MinMaxOp.Max,
                BinaryOp.Minimum => MinMaxOp.Min,
                BinaryOp.FMax => MinMaxOp.FMax,
                BinaryOp.FMin => MinMaxOp.FMin,
                _ => throw new ArgumentOutOfRangeException(nameof(operation))
            };

        private static bool NeedsBufferedArithmeticOut(NDArray array, DType dtype, NDArray @out)
        {
            if (@out is null || NDStringUfuncs.IsText(array) || NDStringUfuncs.IsText(@out) || NDStringUfuncs.IsTextRequest(dtype))
                return false;
            // At each buffer fill NumPy reloads the running result through the out's dtype.
            return (dtype ?? DTypePromotion.PromoteTypes(@out.dtype, array.dtype)).GetTypeCode() != @out.typecode;
        }

        private static NDArray PreserveReductionDescriptor(NDArray result, NDArray input, DType dtype, NDArray @out)
        {
            if (@out is null && !ReferenceEquals(result.Storage, input.Storage))
                result.Storage.AdoptLaneSharingDescr(dtype ?? input.dtype);
            return result;
        }

        private static void ValidateReductionWithoutIdentity(Shape shape, bool[] flags, NDArray @where, string operation)
        {
            if (@where is not null)
                throw new ValueError($"reduction operation '{operation}' does not have an identity, so to use a where mask one has to specify 'initial'");
            for (int dim = 0; dim < flags.Length; dim++)
                if (flags[dim] && shape.dimensions[dim] == 0)
                    throw new ValueError($"zero-size array to reduction operation {operation} which has no identity");
        }

        private unsafe long InitializeReduction(NDArray result, NDArray input, bool[] flags, bool keepdims,
            NPTypeCode loop, byte* seed, bool observeLdexpCast = false)
        {
            if (seed != null)
            {
                using NDArray initial = NewArray(loop, Shape.Scalar, false);
                Buffer.MemoryCopy(seed, initial.Address, loop.SizeOf(), loop.SizeOf());
                UnmanagedStorage.Copyto(result, initial, NPY_CASTING.NPY_UNSAFE_CASTING);
                if (observeLdexpCast)
                    ReportLdexpCast(initial, result);
                return 0;
            }
            if (result.size == 0)
                return 0;

            // PyArray_CopyInitialReduceValues casts the first values from the original input dtype into out.
            Slice[] first = new Slice[flags.Length];
            for (int dim = 0; dim < first.Length; dim++)
                first[dim] = flags[dim] ? (keepdims ? new Slice(0, 1) : Slice.Index(0)) : Slice.All;
            using NDArray view = first.Length == 0 ? input.view() : input[first];
            UnmanagedStorage.Copyto(result, view, NPY_CASTING.NPY_UNSAFE_CASTING);
            if (observeLdexpCast)
                ReportLdexpCast(view, result);
            return result.size;
        }

        internal override NDArray AccumulateUfunc(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool multiply)
        {
            UfuncLoopCode(dtype);
            if (!multiply && HasTemporalReductionOperand(array, dtype, @out))
                return AccumulateTemporal(array, axis, dtype, @out, BinaryOp.Add);
            RejectUnsupportedReductionOperands(array, dtype, @out, "accumulate");
            NDArray result = base.AccumulateUfunc(array, axis, dtype, @out, multiply);
            return PreserveReductionDescriptor(result, array, dtype, @out);
        }

        private static void RejectUnsupportedReductionOperands(NDArray input, DType dtype, NDArray @out, string method)
        {
            if (IsTemporal(input.dtype) || IsTemporal(dtype) || IsTemporal(@out?.dtype))
                throw new NotSupportedException($"ufunc.{method} does not support datetime64 or timedelta64 operands or dtype.");
        }

        private static bool IsTemporal(DType dtype)
            => dtype?.GetTypeCode() is NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64;

        private static bool HasComplex64ReductionOperand(NDArray input, DType dtype, NDArray @out)
            => input?.typecode == NPTypeCode.Complex64 || dtype?.GetTypeCode() == NPTypeCode.Complex64
                || @out?.typecode == NPTypeCode.Complex64;

        [NDAnchored]
        private unsafe NDArray TryComplex64ArithmeticLine(NDArray input, int? axis, DType dtype, bool keepdims, bool multiply)
        {
            if (input.dtype != DType.Complex64 || dtype is not null && dtype != DType.Complex64 ||
                input.size == 0 || !input.Storage.IsDataAligned)
                return null;

            // A vector, or all axes of a dense array, is one unbuffered NumPy loop call.
            Shape shape = input.Shape;
            bool vector = input.ndim == 1;
            if (!vector && (axis.HasValue || !shape.IsContiguous && !shape.IsFContiguous))
                return null;
            ReductionArguments.CheckReduceAxis(input.ndim, axis);

            Complex64 seed = multiply ? new Complex64(1f, 0f) : default;
            NumPyReduceIterator.Loop<Complex64, Complex64> loop = multiply ? NumPyComplex64Loops.Multiply() : NumPyComplex64Loops.Add();
            Complex64 result = loop.Reduce(seed, (Complex64*)input.Address + shape.offset,
                vector ? shape.strides[0] : 1, input.size);
            NDArray output = NewFlatReductionResult(NPTypeCode.Complex64, input.ndim, keepdims);
            *(Complex64*)output.Address = result;
            return output.PyArray_Return();
        }
    }
}
