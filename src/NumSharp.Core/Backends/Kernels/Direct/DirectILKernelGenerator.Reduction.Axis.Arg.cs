using System;
using System.Collections.Concurrent;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// DirectILKernelGenerator.Reduction.Axis.Arg.cs - ArgMax/ArgMin Axis Reductions
// =============================================================================
//
// RESPONSIBILITY:
//   - CreateAxisArgReductionKernel - ArgMax/ArgMin dispatcher
//   - CreateAxisArgReductionKernelTyped<T> - typed kernel
//   - AxisArgReductionHelper<T> - SIMD helper
//   - ArgReduceAxis variants (float NaN, double NaN, bool, numeric)
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        #region ArgMax/ArgMin Axis Reduction
        private static AxisReductionKernel CreateAxisArgReductionKernel(AxisReductionKernelKey key)
        {
            // Dispatch based on input type - output is always long (Int64)
            return key.InputType switch
            {
                NPTypeCode.Boolean => CreateAxisArgReductionKernelTyped<bool>(key),
                NPTypeCode.Byte => CreateAxisArgReductionKernelTyped<byte>(key),
                NPTypeCode.SByte => CreateAxisArgReductionKernelTyped<sbyte>(key),
                NPTypeCode.Int16 => CreateAxisArgReductionKernelTyped<short>(key),
                NPTypeCode.UInt16 => CreateAxisArgReductionKernelTyped<ushort>(key),
                NPTypeCode.Int32 => CreateAxisArgReductionKernelTyped<int>(key),
                NPTypeCode.UInt32 => CreateAxisArgReductionKernelTyped<uint>(key),
                NPTypeCode.Int64 => CreateAxisArgReductionKernelTyped<long>(key),
                NPTypeCode.UInt64 => CreateAxisArgReductionKernelTyped<ulong>(key),
                NPTypeCode.Char => CreateAxisArgReductionKernelTyped<char>(key),
                NPTypeCode.Half => CreateAxisArgReductionKernelTyped<Half>(key),
                NPTypeCode.Single => CreateAxisArgReductionKernelTyped<float>(key),
                NPTypeCode.Double => CreateAxisArgReductionKernelTyped<double>(key),
                NPTypeCode.Decimal => CreateAxisArgReductionKernelTyped<decimal>(key),
                NPTypeCode.Complex => CreateAxisArgReductionKernelTyped<System.Numerics.Complex>(key),
                _ => throw new NotSupportedException($"ArgMax/ArgMin not supported for type {key.InputType}")
            };
        }

        /// <summary>
        /// Create a typed axis ArgMax/ArgMin kernel.
        /// </summary>
        private static unsafe AxisReductionKernel CreateAxisArgReductionKernelTyped<T>(AxisReductionKernelKey key)
            where T : unmanaged
        {
            return (void* input, void* output, long* inputStrides, long* inputShape,
                    long* outputStrides, int axis, long axisSize, int ndim, long outputSize) =>
            {
                AxisArgReductionHelper<T>(
                    (T*)input, (long*)output,
                    inputStrides, inputShape, outputStrides,
                    axis, axisSize, ndim, outputSize,
                    key.Op);
            };
        }

        /// <summary>
        /// Helper for axis ArgMax/ArgMin reduction.
        /// Tracks both value (for comparison) and index (for output).
        /// </summary>
        internal static unsafe void AxisArgReductionHelper<T>(
            T* input, long* output,
            long* inputStrides, long* inputShape, long* outputStrides,
            int axis, long axisSize, int ndim, long outputSize,
            ReductionOp op)
            where T : unmanaged
        {
            long axisStride = inputStrides[axis];

            // Compute output dimension strides for coordinate calculation
            int outputNdim = ndim - 1;
            Span<long> outputDimStrides = stackalloc long[outputNdim > 0 ? outputNdim : 1];
            if (outputNdim > 0)
            {
                outputDimStrides[outputNdim - 1] = 1;
                for (int d = outputNdim - 2; d >= 0; d--)
                {
                    int inputDim = d >= axis ? d + 1 : d;
                    int nextInputDim = (d + 1) >= axis ? d + 2 : d + 1;
                    outputDimStrides[d] = outputDimStrides[d + 1] * inputShape[nextInputDim];
                }
            }

            for (long outIdx = 0; outIdx < outputSize; outIdx++)
            {
                // Convert linear output index to coordinates and compute offsets
                long remaining = outIdx;
                long inputBaseOffset = 0;
                long outputOffset = 0;

                for (int d = 0; d < outputNdim; d++)
                {
                    int inputDim = d >= axis ? d + 1 : d;
                    long coord = remaining / outputDimStrides[d];
                    remaining = remaining % outputDimStrides[d];
                    inputBaseOffset += coord * inputStrides[inputDim];
                    outputOffset += coord * outputStrides[d];
                }

                // Find argmax or argmin along axis
                T* axisStart = input + inputBaseOffset;
                long resultIndex = ArgReduceAxis(axisStart, axisSize, axisStride, op);

                output[outputOffset] = resultIndex;
            }
        }

        /// <summary>
        /// Find the index of the max or min value along an axis.
        /// </summary>
        private static unsafe long ArgReduceAxis<T>(T* data, long size, long stride, ReductionOp op)
            where T : unmanaged
        {
            if (size == 0)
                return 0;

            if (size == 1)
                return 0;

            // Handle floating-point types with NaN awareness
            if (typeof(T) == typeof(float))
            {
                return ArgReduceAxisFloatNaN((float*)data, size, stride, op);
            }
            if (typeof(T) == typeof(double))
            {
                return ArgReduceAxisDoubleNaN((double*)data, size, stride, op);
            }
            if (typeof(T) == typeof(Half))
            {
                return ArgReduceAxisHalfNaN((Half*)data, size, stride, op);
            }
            if (typeof(T) == typeof(System.Numerics.Complex))
            {
                return ArgReduceAxisComplex((System.Numerics.Complex*)data, size, stride, op);
            }
            if (typeof(T) == typeof(decimal) && stride == 1 &&
                TryDecimalArg((decimal*)data, size, op == ReductionOp.ArgMax, out long index))
                return index;
            // Handle boolean specially
            if (typeof(T) == typeof(bool))
            {
                return ArgReduceAxisBool((bool*)data, size, stride, op);
            }

            // Generic numeric types
            return ArgReduceAxisNumeric(data, size, stride, op);
        }

        /// <summary>
        /// ArgMax/ArgMin for float with NaN awareness.
        /// NumPy behavior: first NaN always wins.
        /// </summary>
        private static unsafe long ArgReduceAxisFloatNaN(float* data, long size, long stride, ReductionOp op)
        {
            float extreme = data[0];
            long extremeIdx = 0;

            for (long i = 1; i < size; i++)
            {
                float val = data[i * stride];

                // NumPy: first NaN always wins
                if (float.IsNaN(val) && !float.IsNaN(extreme))
                {
                    extreme = val;
                    extremeIdx = i;
                }
                else if (!float.IsNaN(extreme))
                {
                    if (op == ReductionOp.ArgMax)
                    {
                        if (val > extreme)
                        {
                            extreme = val;
                            extremeIdx = i;
                        }
                    }
                    else // ArgMin
                    {
                        if (val < extreme)
                        {
                            extreme = val;
                            extremeIdx = i;
                        }
                    }
                }
            }

            return extremeIdx;
        }

        /// <summary>
        /// ArgMax/ArgMin for double with NaN awareness.
        /// NumPy behavior: first NaN always wins.
        /// </summary>
        private static unsafe long ArgReduceAxisDoubleNaN(double* data, long size, long stride, ReductionOp op)
        {
            double extreme = data[0];
            long extremeIdx = 0;

            for (long i = 1; i < size; i++)
            {
                double val = data[i * stride];

                // NumPy: first NaN always wins
                if (double.IsNaN(val) && !double.IsNaN(extreme))
                {
                    extreme = val;
                    extremeIdx = i;
                }
                else if (!double.IsNaN(extreme))
                {
                    if (op == ReductionOp.ArgMax)
                    {
                        if (val > extreme)
                        {
                            extreme = val;
                            extremeIdx = i;
                        }
                    }
                    else // ArgMin
                    {
                        if (val < extreme)
                        {
                            extreme = val;
                            extremeIdx = i;
                        }
                    }
                }
            }

            return extremeIdx;
        }

        /// <summary>
        /// ArgMax/ArgMin for boolean.
        /// For ArgMax: True > False, find first True
        /// For ArgMin: False < True, find first False
        /// </summary>
        private static unsafe long ArgReduceAxisBool(bool* data, long size, long stride, ReductionOp op)
        {
            bool extreme = data[0];
            long extremeIdx = 0;

            for (long i = 1; i < size; i++)
            {
                bool val = data[i * stride];

                if (op == ReductionOp.ArgMax)
                {
                    // True > False: if val is True and extreme is False, update
                    if (val && !extreme)
                    {
                        extreme = val;
                        extremeIdx = i;
                    }
                }
                else // ArgMin
                {
                    // False < True: if val is False and extreme is True, update
                    if (!val && extreme)
                    {
                        extreme = val;
                        extremeIdx = i;
                    }
                }
            }

            return extremeIdx;
        }

        /// <summary>
        /// ArgMax/ArgMin for generic numeric types (non-NaN, non-boolean).
        /// </summary>
        private static unsafe long ArgReduceAxisNumeric<T>(T* data, long size, long stride, ReductionOp op)
            where T : unmanaged
        {
            // Use IComparer to compare values
            T extreme = data[0];
            long extremeIdx = 0;

            for (long i = 1; i < size; i++)
            {
                T val = data[i * stride];

                if (op == ReductionOp.ArgMax)
                {
                    if (CompareGreater(val, extreme))
                    {
                        extreme = val;
                        extremeIdx = i;
                    }
                }
                else // ArgMin
                {
                    if (CompareLess(val, extreme))
                    {
                        extreme = val;
                        extremeIdx = i;
                    }
                }
            }

            return extremeIdx;
        }

        /// <summary>
        /// Compare if a > b for numeric types.
        /// </summary>
        // Per-element compare in the argmax/argmin scan — inline (generic typeof(T) folds to one
        // comparison per T) and full tier-1 codegen.
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool CompareGreater<T>(T a, T b) where T : unmanaged
        {
            if (typeof(T) == typeof(byte)) return (byte)(object)a > (byte)(object)b;
            if (typeof(T) == typeof(sbyte)) return (sbyte)(object)a > (sbyte)(object)b;
            if (typeof(T) == typeof(short)) return (short)(object)a > (short)(object)b;
            if (typeof(T) == typeof(ushort)) return (ushort)(object)a > (ushort)(object)b;
            if (typeof(T) == typeof(int)) return (int)(object)a > (int)(object)b;
            if (typeof(T) == typeof(uint)) return (uint)(object)a > (uint)(object)b;
            if (typeof(T) == typeof(long)) return (long)(object)a > (long)(object)b;
            if (typeof(T) == typeof(ulong)) return (ulong)(object)a > (ulong)(object)b;
            if (typeof(T) == typeof(char)) return (char)(object)a > (char)(object)b;
            if (typeof(T) == typeof(decimal)) return (decimal)(object)a > (decimal)(object)b;
            // Float/double/Half/Complex handled separately
            throw new NotSupportedException($"CompareGreater not supported for type {typeof(T)}");
        }

        /// <summary>
        /// Compare if a < b for numeric types.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static bool CompareLess<T>(T a, T b) where T : unmanaged
        {
            if (typeof(T) == typeof(byte)) return (byte)(object)a < (byte)(object)b;
            if (typeof(T) == typeof(sbyte)) return (sbyte)(object)a < (sbyte)(object)b;
            if (typeof(T) == typeof(short)) return (short)(object)a < (short)(object)b;
            if (typeof(T) == typeof(ushort)) return (ushort)(object)a < (ushort)(object)b;
            if (typeof(T) == typeof(int)) return (int)(object)a < (int)(object)b;
            if (typeof(T) == typeof(uint)) return (uint)(object)a < (uint)(object)b;
            if (typeof(T) == typeof(long)) return (long)(object)a < (long)(object)b;
            if (typeof(T) == typeof(ulong)) return (ulong)(object)a < (ulong)(object)b;
            if (typeof(T) == typeof(char)) return (char)(object)a < (char)(object)b;
            if (typeof(T) == typeof(decimal)) return (decimal)(object)a < (decimal)(object)b;
            // Float/double/Half/Complex handled separately
            throw new NotSupportedException($"CompareLess not supported for type {typeof(T)}");
        }

        /// <summary>
        /// ArgMax/ArgMin for Half with NaN awareness.
        /// NumPy behavior: first NaN always wins. IL OpCodes.Bgt/Blt don't work on Half;
        /// compare via (double) cast.
        /// </summary>
        private static unsafe long ArgReduceAxisHalfNaN(Half* data, long size, long stride, ReductionOp op)
        {
            double extreme = (double)data[0];
            long extremeIdx = 0;

            for (long i = 1; i < size; i++)
            {
                double val = (double)data[i * stride];

                if (double.IsNaN(val) && !double.IsNaN(extreme))
                {
                    extreme = val;
                    extremeIdx = i;
                }
                else if (!double.IsNaN(extreme))
                {
                    if (op == ReductionOp.ArgMax)
                    {
                        if (val > extreme) { extreme = val; extremeIdx = i; }
                    }
                    else
                    {
                        if (val < extreme) { extreme = val; extremeIdx = i; }
                    }
                }
            }

            return extremeIdx;
        }

        // Decimal.GetBits and in-memory layout have different word orders. Only
        // use the vector path after confirming the runtime's actual representation.
        private static class DecimalArgLayout
        {
            internal static readonly bool Supported = Check();
            private static unsafe bool Check()
            {
                decimal probe = new decimal(1, 2, 3, true, 7);
                return Vector128.Load((uint*)&probe) == Vector128.Create(0x80070000u, 3u, 1u, 2u);
            }
        }

        // Equal signs, scales and upper 64 bits reduce comparison to unsigned
        // low words (reversed for negatives). Verify that condition on every
        // pair while reducing. A mismatch leaves the exact decimal loop in charge.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe bool TryDecimalArg(decimal* data, long n, bool max, out long index)
        {
            index = 0;
            if (!Avx2.IsSupported || n < 64 || !DecimalArgLayout.Supported) return false;
            var prefix = Vector256.Create(Vector128.Load((uint*)data), Vector128.Load((uint*)data));
            var mask = Vector256.Create(uint.MaxValue, uint.MaxValue, 0u, uint.MaxValue,
                                        uint.MaxValue, uint.MaxValue, 0u, uint.MaxValue);
            bool greater = max ^ ((prefix.GetElement(0) >> 31) != 0);
            var best = prefix;
            for (long i = 0; i < n; i += 2)
            {
                var v = Vector256.Load((uint*)(data + Math.Min(i, n - 2)));
                if (!Avx.TestZ(v ^ prefix, mask)) return false;
                best = greater ? Avx2.Max(best, v) : Avx2.Min(best, v);
            }
            uint x = best.GetElement(2), y = best.GetElement(6);
            uint target = greater ? Math.Max(x, y) : Math.Min(x, y);
            for (; index < n; index++)
                if (((uint*)(data + index))[2] == target) return true;
            return false;
        }

        /// <summary>
        /// ArgMax/ArgMin for Complex using lexicographic compare (real, then imag).
        /// NumPy propagates NaN: a Complex value with NaN in either component wins at its first occurrence.
        /// </summary>
        internal static unsafe long ArgReduceAxisComplex(System.Numerics.Complex* data, long size, long stride, ReductionOp op)
        {
            if (size == 0) return -1;
            var extreme = data[0];
            long extremeIdx = 0;
            if (double.IsNaN(extreme.Real) || double.IsNaN(extreme.Imaginary))
                return 0;

            // Unpack four complex numbers. Strictly losing real parts are safe
            // only with ordered imaginary parts. Four complete ties are safe
            // too, since both arg reductions retain the first equal value.
            bool vectorize = Avx.IsSupported && stride == 1 && size >= 64;
            int dense = 0;
            for (long i = 1; i < size; i++)
            {
                if (vectorize && i <= size - 4)
                {
                    var a = Vector256.Load((double*)(data + i));
                    var b = Vector256.Load((double*)(data + i + 2));
                    var re = Avx.UnpackLow(a, b);
                    var im = Avx.UnpackHigh(a, b);
                    var best = Vector256.Create(extreme.Real);
                    var loses = op == ReductionOp.ArgMax
                        ? Vector256.LessThan(re, best) : Vector256.GreaterThan(re, best);
                    if (Avx.MoveMask(loses & Vector256.Equals(im, im)) == 15 ||
                        Avx.MoveMask(Vector256.Equals(re, best) &
                                     Vector256.Equals(im, Vector256.Create(extreme.Imaginary))) == 15)
                    {
                        i += 3;
                        dense = 0;
                        continue;
                    }
                    // Partial ties or sorted data can require almost every scalar comparison.
                    if (++dense == 16) vectorize = false;
                }
                var val = data[i * stride];
                if (double.IsNaN(val.Real) || double.IsNaN(val.Imaginary))
                    return i;

                if (op == ReductionOp.ArgMax)
                {
                    if (val.Real > extreme.Real || (val.Real == extreme.Real && val.Imaginary > extreme.Imaginary))
                    {
                        extreme = val;
                        extremeIdx = i;
                    }
                }
                else
                {
                    if (val.Real < extreme.Real || (val.Real == extreme.Real && val.Imaginary < extreme.Imaginary))
                    {
                        extreme = val;
                        extremeIdx = i;
                    }
                }
            }

            return extremeIdx;
        }

        #endregion
    }
}
