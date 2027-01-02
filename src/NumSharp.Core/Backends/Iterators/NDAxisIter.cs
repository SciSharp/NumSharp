using System;
using System.Buffers;
using System.Numerics;

namespace NumSharp.Backends.Iteration
{
    public unsafe interface INDAxisSameTypeKernel<T>
        where T : unmanaged
    {
        static abstract unsafe void Execute(T* src, T* dst, long srcStride, long dstStride, long length);
    }

    public readonly struct CumSumAxisKernel<T> : INDAxisSameTypeKernel<T>
        where T : unmanaged, IAdditionOperators<T, T, T>, IAdditiveIdentity<T, T>
    {
        public static unsafe void Execute(T* src, T* dst, long srcStride, long dstStride, long length)
        {
            var sum = T.AdditiveIdentity;
            for (long i = 0; i < length; i++)
            {
                sum += src[i * srcStride];
                dst[i * dstStride] = sum;
            }
        }
    }

    public readonly struct CumProdAxisKernel<T> : INDAxisSameTypeKernel<T>
        where T : unmanaged, IMultiplyOperators<T, T, T>, IMultiplicativeIdentity<T, T>
    {
        /// <summary>
        /// Writes the running products of one line along the accumulated axis (np.cumprod's per-line step).
        /// </summary>
        /// <param name="src">The line's first input element.</param>
        /// <param name="dst">The line's first output element.</param>
        /// <param name="srcStride">The input stride along the axis, in elements.</param>
        /// <param name="dstStride">The output stride along the axis, in elements.</param>
        /// <param name="length">The axis length.</param>
        /// <remarks>
        /// complex128 multiplies with NumPy's accumulate form, the contracted <c>loop_scalar</c>
        /// (<see cref="NumSharp.Backends.Kernels.ILKernelGenerator.PolyLoopScalarComplexMultiply"/>): NumPy's accumulate
        /// hands each line to <c>CDOUBLE_multiply</c> with the output one element ahead of the running value it reads, an
        /// overlap that rules out <c>simd_cmul</c> on every axis (parity QA-10).
        /// </remarks>
        public static unsafe void Execute(T* src, T* dst, long srcStride, long dstStride, long length)
        {
            // complex128: NumPy's accumulate multiply (see remarks). The JIT drops the branch for every other T.
            if (typeof(T) == typeof(Complex))
            {
                Complex* cSrc = (Complex*)src;
                Complex* cDst = (Complex*)dst;
                if (length == 0) return;
                Complex running = cSrc[0];
                cDst[0] = running;
                for (long i = 1; i < length; i++)
                {
                    running = NumSharp.Backends.Kernels.ILKernelGenerator.PolyLoopScalarComplexMultiply(running, cSrc[i * srcStride]);
                    cDst[i * dstStride] = running;
                }
                return;
            }

            var product = T.MultiplicativeIdentity;
            for (long i = 0; i < length; i++)
            {
                product *= src[i * srcStride];
                dst[i * dstStride] = product;
            }
        }
    }

    public interface INDAxisDoubleReductionKernel
    {
        static abstract unsafe double Execute(double* src, long srcStride, long length, int ddof);
    }

    public readonly struct VarAxisDoubleKernel : INDAxisDoubleReductionKernel
    {
        public static unsafe double Execute(double* src, long srcStride, long length, int ddof)
        {
            double sum = 0;
            for (long i = 0; i < length; i++)
                sum += src[i * srcStride];

            double mean = sum / length;
            double sq = 0;
            for (long i = 0; i < length; i++)
            {
                double value = src[i * srcStride] - mean;
                sq += value * value;
            }

            return sq / (length - ddof);
        }
    }

    public readonly struct StdAxisDoubleKernel : INDAxisDoubleReductionKernel
    {
        public static unsafe double Execute(double* src, long srcStride, long length, int ddof)
            => Math.Sqrt(VarAxisDoubleKernel.Execute(src, srcStride, length, ddof));
    }

    public static unsafe class NDAxisIter
    {
        public static void ExecuteSameType<T, TKernel>(UnmanagedStorage src, UnmanagedStorage dst, int axis)
            where T : unmanaged
            where TKernel : struct, INDAxisSameTypeKernel<T>
            => ExecuteSameType<T, TKernel>(src, dst, axis, deferOverflow: false);

        internal static void ExecuteSameType<T, TKernel>(UnmanagedStorage src, UnmanagedStorage dst, int axis, bool deferOverflow)
            where T : unmanaged
            where TKernel : struct, INDAxisSameTypeKernel<T>
        {
            int axisNd = Math.Max(1, checked((int)src.Shape.NDim));
            int scratchLength = checked(3 * axisNd);
            long[] rented = null;
            Span<long> scratch = axisNd <= 64
                ? stackalloc long[scratchLength]
                : (rented = ArrayPool<long>.Shared.Rent(scratchLength)).AsSpan(0, scratchLength);
            try
            {
                fixed (long* p = scratch)
                    ExecuteSameType<T, TKernel>(src, dst, axis, p, p + axisNd, p + 2 * axisNd, deferOverflow);
            }
            finally
            {
                if (rented is not null)
                    ArrayPool<long>.Shared.Return(rented);
            }
        }

        private static void ExecuteSameType<T, TKernel>(UnmanagedStorage src, UnmanagedStorage dst, int axis,
            long* osBuf, long* ssBuf, long* dsBuf, bool deferOverflow)
            where T : unmanaged
            where TKernel : struct, INDAxisSameTypeKernel<T>
        {
            NDAxisState state = CreateState(src, dst, axis, osBuf, ssBuf, dsBuf);
            if (state.AxisLength == 0 || state.OuterSize == 0)
                return;

            var srcBase = (T*)state.Data0;
            var dstBase = (T*)state.Data1;

            if (state.OuterNDim == 0)
            {
                TKernel.Execute(srcBase, dstBase, state.SourceAxisStride, state.DestinationAxisStride, state.AxisLength);
                return;
            }

            var outerShape = state.GetOuterShapePointer();
            var srcOuterStrides = state.GetSourceOuterStridesPointer();
            var dstOuterStrides = state.GetDestinationOuterStridesPointer();
            OverflowError failure = null;
            for (long outerIndex = 0; outerIndex < state.OuterSize; outerIndex++)
            {
                long srcOffset = 0;
                long dstOffset = 0;
                long idx = outerIndex;

                for (int axisIndex = state.OuterNDim - 1; axisIndex >= 0; axisIndex--)
                {
                    long dim = outerShape[axisIndex];
                    long coord = idx % dim;
                    idx /= dim;

                    srcOffset += coord * srcOuterStrides[axisIndex];
                    dstOffset += coord * dstOuterStrides[axisIndex];
                }

                if (deferOverflow)
                    ExecuteSameTypeDeferringOverflow<T, TKernel>(srcBase + srcOffset, dstBase + dstOffset,
                        state.SourceAxisStride, state.DestinationAxisStride, state.AxisLength, ref failure);
                else
                    TKernel.Execute(srcBase + srcOffset, dstBase + dstOffset,
                        state.SourceAxisStride, state.DestinationAxisStride, state.AxisLength);
            }
            if (failure is not null)
                throw failure;
        }

        private static void ExecuteSameTypeDeferringOverflow<T, TKernel>(T* source, T* destination, long sourceStride,
            long destinationStride, long length, ref OverflowError failure)
            where T : unmanaged
            where TKernel : struct, INDAxisSameTypeKernel<T>
        {
            try
            {
                TKernel.Execute(source, destination, sourceStride, destinationStride, length);
            }
            catch (OverflowError error)
            {
                // A legacy ufunc can stop one scan line and report its
                // exception after visiting the other lines.
                failure ??= error;
            }
        }

        public static void ReduceDouble<TKernel>(UnmanagedStorage src, UnmanagedStorage dst, int axis, int ddof)
            where TKernel : struct, INDAxisDoubleReductionKernel
        {
            int axisNd = Math.Max(1, checked((int)src.Shape.NDim));
            long* osBuf = stackalloc long[axisNd];
            long* ssBuf = stackalloc long[axisNd];
            var state = CreateReductionState(src, dst, axis, osBuf, ssBuf);
            if (state.AxisLength == 0 || state.OuterSize == 0)
                return;

            var srcBase = (double*)state.Data0;

            switch (dst.TypeCode)
            {
                case NPTypeCode.Single:
                {
                    var dstPtr = (float*)state.Data1;
                    ExecuteReductionLoopSingle<TKernel>(ref state, srcBase, dstPtr, ddof);
                    break;
                }
                case NPTypeCode.Double:
                {
                    var dstPtr = (double*)state.Data1;
                    ExecuteReductionLoopDouble<TKernel>(ref state, srcBase, dstPtr, ddof);
                    break;
                }
                case NPTypeCode.Decimal:
                {
                    var dstPtr = (decimal*)state.Data1;
                    ExecuteReductionLoopDecimal<TKernel>(ref state, srcBase, dstPtr, ddof);
                    break;
                }
                default:
                    throw new NotSupportedException($"Axis reduction output type {dst.TypeCode} is not supported for double reductions.");
            }
        }

        /// <summary>
        ///     The all / any reduction of <paramref name="src"/> along <paramref name="axis"/> into the bool array
        ///     <paramref name="dst"/>: one output per position of the other axes, each the kernel's fold of that row.
        /// </summary>
        /// <typeparam name="T">The source element type.</typeparam>
        /// <typeparam name="TKernel">The fold (<see cref="NDAllKernel{T}"/> or <see cref="NDAnyKernel{T}"/>).</typeparam>
        /// <param name="src">The reduced array (any layout).</param>
        /// <param name="dst">The result: the source's dims with <paramref name="axis"/> dropped (or kept with extent 1),
        ///     any dense layout — each output is written through <paramref name="dst"/>'s own strides, so a result laid out
        ///     in the input's memory order (NumPy's reduce allocation, plan api-parameter-parity X10) is filled in place.</param>
        /// <param name="axis">The reduced axis, already normalized.</param>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="axis"/> is not an axis of <paramref name="src"/>.</exception>
        public static void ReduceBool<T, TKernel>(UnmanagedStorage src, UnmanagedStorage dst, int axis)
            where T : unmanaged
            where TKernel : struct, INDBooleanReductionKernel<T>
        {
            int axisNd = Math.Max(1, checked((int)src.Shape.NDim));
            long* osBuf = stackalloc long[axisNd];
            long* ssBuf = stackalloc long[axisNd];
            long* dsBuf = stackalloc long[axisNd];
            var state = CreateReductionState(src, dst, axis, osBuf, ssBuf);
            if (state.OuterSize == 0)
                return;
            FillReductionDestinationStrides(src, dst, axis, dsBuf);

            var dstBase = (bool*)state.Data1;

            if (state.AxisLength == 0)
            {
                FillBool(dstBase, state.OuterSize, TKernel.Identity);
                return;
            }

            var srcBase = (T*)state.Data0;

            // Fast path: when the reduction-axis stride is 1 (e.g., reducing the inner axis
            // of a C-contig array), each row is a contiguous buffer and the existing 1-D
            // SIMD helpers apply. TKernel.Identity is a static-abstract bool — the JIT
            // constant-folds the branch, so this dispatches at zero runtime cost.
            bool useSimd = state.SourceAxisStride == 1;

            if (state.OuterNDim == 0)
            {
                dstBase[0] = useSimd
                    ? ReduceBoolContigRow<T, TKernel>(srcBase, state.AxisLength)
                    : ExecuteBoolKernel<T, TKernel>(srcBase, state.SourceAxisStride, state.AxisLength);
                return;
            }

            var outerShape = state.GetOuterShapePointer();
            var srcOuterStrides = state.GetSourceOuterStridesPointer();

            for (long outerIndex = 0; outerIndex < state.OuterSize; outerIndex++)
            {
                long srcOffset = 0;
                long dstOffset = 0;
                long idx = outerIndex;

                for (int axisIndex = state.OuterNDim - 1; axisIndex >= 0; axisIndex--)
                {
                    long dim = outerShape[axisIndex];
                    long coord = idx % dim;
                    idx /= dim;
                    srcOffset += coord * srcOuterStrides[axisIndex];
                    // The output position of the same coordinates (a C-contiguous result makes this outerIndex itself).
                    dstOffset += coord * dsBuf[axisIndex];
                }

                T* rowSrc = srcBase + srcOffset;
                dstBase[dstOffset] = useSimd
                    ? ReduceBoolContigRow<T, TKernel>(rowSrc, state.AxisLength)
                    : ExecuteBoolKernel<T, TKernel>(rowSrc, state.SourceAxisStride, state.AxisLength);
            }
        }

        /// <summary>
        ///     The destination strides of a reduction's outer axes, in the order <see cref="CreateReductionState"/> lists
        ///     them: every source axis but <paramref name="axis"/> whose extent is above 1, mapped to the same axis of
        ///     <paramref name="dst"/> (the source's index, or one less past <paramref name="axis"/> when the result drops it).
        /// </summary>
        /// <param name="src">The reduced array.</param>
        /// <param name="dst">The result: <paramref name="src"/>'s rank (the reduced axis kept with extent 1) or one less.</param>
        /// <param name="axis">The reduced axis, already normalized.</param>
        /// <param name="dstOuterStrides">Receives the strides (element units); room for the source's rank.</param>
        /// <exception cref="NotSupportedException"><paramref name="dst"/>'s rank is neither the source's nor one less.</exception>
        private static void FillReductionDestinationStrides(UnmanagedStorage src, UnmanagedStorage dst, int axis, long* dstOuterStrides)
        {
            int ndim = checked((int)src.Shape.NDim);
            bool keptAxis = dst.Shape.NDim == ndim;
            if (!keptAxis && dst.Shape.NDim != ndim - 1)
                throw new NotSupportedException("A reduction result has the source's rank, or one less.");
            int outerAxis = 0;
            for (int i = 0; i < ndim; i++)
            {
                // The same skips as CreateReductionState: the reduced axis, and extent-1 axes (read at index 0 only). An
                // extent-0 axis empties the reduction before any output is written, so its slot is never read.
                if (i == axis || src.Shape.dimensions[i] <= 1)
                    continue;
                dstOuterStrides[outerAxis++] = dst.Shape.strides[keptAxis || i < axis ? i : i - 1];
            }
        }

        // Dispatch a contiguous row through the SIMD All/Any helpers. The TKernel.Identity
        // branch is constant-folded by the JIT.
        private static bool ReduceBoolContigRow<T, TKernel>(T* src, long length)
            where T : unmanaged
            where TKernel : struct, INDBooleanReductionKernel<T>
        {
            if (TKernel.Identity)
                return NumSharp.Backends.Kernels.DirectILKernelGenerator.AllSimdHelper<T>(src, length);
            return NumSharp.Backends.Kernels.DirectILKernelGenerator.AnySimdHelper<T>(src, length);
        }

        private static NDAxisState CreateState(UnmanagedStorage src, UnmanagedStorage dst, int axis,
            long* outerShape, long* srcOuterStrides, long* dstOuterStrides)
        {
            if (src.Shape.NDim != dst.Shape.NDim)
                throw new NotSupportedException("NDAxisIter currently requires source and destination to have matching ranks.");

            int ndim = checked((int)src.Shape.NDim);
            // NO ndim cap: the outer scratch is caller-provided (stackalloc sized by ndim), so any rank works.
            if ((uint)axis >= (uint)ndim)
                throw new ArgumentOutOfRangeException(nameof(axis));

            var state = new NDAxisState
            {
                Axis = axis,
                AxisLength = src.Shape.dimensions[axis],
                SourceAxisStride = src.Shape.strides[axis],
                DestinationAxisStride = dst.Shape.strides[axis],
                Data0 = (IntPtr)((byte*)src.Address + (src.Shape.offset * src.InternalArray.ItemLength)),
                Data1 = (IntPtr)((byte*)dst.Address + (dst.Shape.offset * dst.InternalArray.ItemLength)),
                OuterShapePtr = outerShape,
                SourceOuterStridesPtr = srcOuterStrides,
                DestinationOuterStridesPtr = dstOuterStrides,
            };

            int outerAxis = 0;
            long outerSize = 1;
            for (int i = 0; i < ndim; i++)
            {
                if (i == axis)
                    continue;

                long dim = src.Shape.dimensions[i];
                if (dim == 0)
                {
                    state.OuterNDim = 0;
                    state.OuterSize = 0;
                    return state;
                }

                if (dim == 1)
                    continue;

                outerShape[outerAxis] = dim;
                srcOuterStrides[outerAxis] = src.Shape.strides[i];
                dstOuterStrides[outerAxis] = dst.Shape.strides[i];
                outerSize *= dim;
                outerAxis++;
            }

            state.OuterNDim = outerAxis;
            state.OuterSize = outerSize;

            if (state.OuterNDim == 0 && state.AxisLength > 0)
                state.OuterSize = 1;

            return state;
        }

        private static NDAxisState CreateReductionState(UnmanagedStorage src, UnmanagedStorage dst, int axis,
            long* outerShape, long* srcOuterStrides)
        {
            int ndim = checked((int)src.Shape.NDim);
            // NO ndim cap: the outer scratch is caller-provided (stackalloc sized by ndim), so any rank works.
            if ((uint)axis >= (uint)ndim)
                throw new ArgumentOutOfRangeException(nameof(axis));

            var state = new NDAxisState
            {
                Axis = axis,
                AxisLength = src.Shape.dimensions[axis],
                SourceAxisStride = src.Shape.strides[axis],
                Data0 = (IntPtr)((byte*)src.Address + (src.Shape.offset * src.InternalArray.ItemLength)),
                Data1 = (IntPtr)((byte*)dst.Address + (dst.Shape.offset * dst.InternalArray.ItemLength)),
                OuterShapePtr = outerShape,
                SourceOuterStridesPtr = srcOuterStrides,
            };

            int outerAxis = 0;
            long outerSize = 1;
            for (int i = 0; i < ndim; i++)
            {
                if (i == axis)
                    continue;

                long dim = src.Shape.dimensions[i];
                if (dim == 0)
                {
                    state.OuterNDim = 0;
                    state.OuterSize = 0;
                    return state;
                }

                if (dim == 1)
                    continue;

                outerShape[outerAxis] = dim;
                srcOuterStrides[outerAxis] = src.Shape.strides[i];
                outerSize *= dim;
                outerAxis++;
            }

            state.OuterNDim = outerAxis;
            state.OuterSize = outerSize;

            if (state.OuterNDim == 0 && state.AxisLength > 0)
                state.OuterSize = 1;

            if (dst.Shape.IsContiguous && dst.Shape.size != state.OuterSize)
                throw new InvalidOperationException("Axis reduction output size does not match the iterator outer size.");

            return state;
        }

        private static void ExecuteReductionLoopSingle<TKernel>(
            ref NDAxisState state,
            double* srcBase,
            float* dstBase,
            int ddof)
            where TKernel : struct, INDAxisDoubleReductionKernel
        {
            if (state.OuterNDim == 0)
            {
                dstBase[0] = (float)TKernel.Execute(srcBase, state.SourceAxisStride, state.AxisLength, ddof);
                return;
            }

            var outerShape = state.GetOuterShapePointer();
            var srcOuterStrides = state.GetSourceOuterStridesPointer();

            for (long outerIndex = 0; outerIndex < state.OuterSize; outerIndex++)
            {
                long srcOffset = 0;
                long idx = outerIndex;

                for (int axisIndex = state.OuterNDim - 1; axisIndex >= 0; axisIndex--)
                {
                    long dim = outerShape[axisIndex];
                    long coord = idx % dim;
                    idx /= dim;
                    srcOffset += coord * srcOuterStrides[axisIndex];
                }

                dstBase[outerIndex] = (float)TKernel.Execute(srcBase + srcOffset, state.SourceAxisStride, state.AxisLength, ddof);
            }
        }

        private static void ExecuteReductionLoopDouble<TKernel>(
            ref NDAxisState state,
            double* srcBase,
            double* dstBase,
            int ddof)
            where TKernel : struct, INDAxisDoubleReductionKernel
        {
            if (state.OuterNDim == 0)
            {
                dstBase[0] = TKernel.Execute(srcBase, state.SourceAxisStride, state.AxisLength, ddof);
                return;
            }

            var outerShape = state.GetOuterShapePointer();
            var srcOuterStrides = state.GetSourceOuterStridesPointer();

            for (long outerIndex = 0; outerIndex < state.OuterSize; outerIndex++)
            {
                long srcOffset = 0;
                long idx = outerIndex;

                for (int axisIndex = state.OuterNDim - 1; axisIndex >= 0; axisIndex--)
                {
                    long dim = outerShape[axisIndex];
                    long coord = idx % dim;
                    idx /= dim;
                    srcOffset += coord * srcOuterStrides[axisIndex];
                }

                dstBase[outerIndex] = TKernel.Execute(srcBase + srcOffset, state.SourceAxisStride, state.AxisLength, ddof);
            }
        }

        private static void ExecuteReductionLoopDecimal<TKernel>(
            ref NDAxisState state,
            double* srcBase,
            decimal* dstBase,
            int ddof)
            where TKernel : struct, INDAxisDoubleReductionKernel
        {
            if (state.OuterNDim == 0)
            {
                dstBase[0] = (decimal)TKernel.Execute(srcBase, state.SourceAxisStride, state.AxisLength, ddof);
                return;
            }

            var outerShape = state.GetOuterShapePointer();
            var srcOuterStrides = state.GetSourceOuterStridesPointer();

            for (long outerIndex = 0; outerIndex < state.OuterSize; outerIndex++)
            {
                long srcOffset = 0;
                long idx = outerIndex;

                for (int axisIndex = state.OuterNDim - 1; axisIndex >= 0; axisIndex--)
                {
                    long dim = outerShape[axisIndex];
                    long coord = idx % dim;
                    idx /= dim;
                    srcOffset += coord * srcOuterStrides[axisIndex];
                }

                dstBase[outerIndex] = (decimal)TKernel.Execute(srcBase + srcOffset, state.SourceAxisStride, state.AxisLength, ddof);
            }
        }

        private static bool ExecuteBoolKernel<T, TKernel>(T* src, long srcStride, long length)
            where T : unmanaged
            where TKernel : struct, INDBooleanReductionKernel<T>
        {
            bool accumulator = TKernel.Identity;
            for (long i = 0; i < length; i++)
            {
                accumulator = TKernel.Accumulate(accumulator, src[i * srcStride]);
                if (TKernel.ShouldExit(accumulator))
                    break;
            }

            return accumulator;
        }

        private static void FillBool(bool* dst, long length, bool value)
        {
            for (long i = 0; i < length; i++)
                dst[i] = value;
        }

        // =========================================================================
        // Numeric Axis Reduction (sum, prod, min, max along axis)
        // =========================================================================

        /// <summary>
        /// Execute a numeric reduction along an axis using the provided kernel.
        /// Used as fallback for non-contiguous, sliced, or broadcast arrays.
        /// </summary>
        public static void ReduceNumeric<T, TKernel>(UnmanagedStorage src, UnmanagedStorage dst, int axis)
            where T : unmanaged
            where TKernel : struct, INDAxisNumericReductionKernel<T>
        {
            int axisNd = Math.Max(1, checked((int)src.Shape.NDim));
            long* osBuf = stackalloc long[axisNd];
            long* ssBuf = stackalloc long[axisNd];
            var state = CreateReductionState(src, dst, axis, osBuf, ssBuf);
            if (state.OuterSize == 0)
                return;

            var dstBase = (T*)state.Data1;

            if (state.AxisLength == 0)
            {
                // For empty axis, we need to set identity value based on operation
                // This is handled by caller before invoking this method
                return;
            }

            var srcBase = (T*)state.Data0;

            if (state.OuterNDim == 0)
            {
                dstBase[0] = TKernel.Execute(srcBase, state.SourceAxisStride, state.AxisLength);
                return;
            }

            var outerShape = state.GetOuterShapePointer();
            var srcOuterStrides = state.GetSourceOuterStridesPointer();

            for (long outerIndex = 0; outerIndex < state.OuterSize; outerIndex++)
            {
                long srcOffset = 0;
                long idx = outerIndex;

                for (int axisIndex = state.OuterNDim - 1; axisIndex >= 0; axisIndex--)
                {
                    long dim = outerShape[axisIndex];
                    long coord = idx % dim;
                    idx /= dim;
                    srcOffset += coord * srcOuterStrides[axisIndex];
                }

                dstBase[outerIndex] = TKernel.Execute(
                    srcBase + srcOffset,
                    state.SourceAxisStride,
                    state.AxisLength);
            }
        }
    }
}
