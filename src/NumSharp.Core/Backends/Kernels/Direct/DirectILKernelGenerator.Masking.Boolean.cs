using System;
using System.Collections.Concurrent;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics;

// =============================================================================
// DirectILKernelGenerator.Masking.Boolean.cs - Boolean Masking SIMD Helpers
// =============================================================================
//
// RESPONSIBILITY:
//   - CountTrueSimdHelper - count true values in bool array
//   - CopyMaskedElementsHelper<T> - copy elements where mask is true
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        #region Boolean Masking SIMD Helpers

        /// <summary>
        /// SIMD helper to count true values in a boolean array.
        /// </summary>
        [System.Runtime.CompilerServices.MethodImpl(OptimizeAndInline)]
        internal static unsafe long CountTrueSimdHelper(bool* mask, long size)
        {
            if (size == 0)
                return 0;

            long count = 0;

            if (Vector256.IsHardwareAccelerated && Vector256<byte>.IsSupported && size >= Vector256<byte>.Count)
            {
                int vectorCount = Vector256<byte>.Count;
                long vectorEnd = size - vectorCount;
                var zero = Vector256<byte>.Zero;
                long i = 0;

                for (; i <= vectorEnd; i += vectorCount)
                {
                    var vec = Vector256.Load((byte*)(mask + i));
                    var cmp = Vector256.Equals(vec, zero);
                    uint bits = Vector256.ExtractMostSignificantBits(cmp);

                    // Count non-zero (true) values: invert mask, popcount
                    uint nonZeroBits = ~bits;
                    count += System.Numerics.BitOperations.PopCount(nonZeroBits);
                }

                // A gapped Boolean reduction can end every row with a partial vector.
                // Load the last full vector in bounds and ignore the lanes already counted.
                if (i < size)
                {
                    var last = Vector256.Load((byte*)mask + vectorEnd);
                    uint bits = Vector256.ExtractMostSignificantBits(Vector256.Equals(last, zero));
                    count += System.Numerics.BitOperations.PopCount(~bits >> (int)(i - vectorEnd));
                }
            }
            else if (Vector128.IsHardwareAccelerated && Vector128<byte>.IsSupported && size >= Vector128<byte>.Count)
            {
                int vectorCount = Vector128<byte>.Count;
                long vectorEnd = size - vectorCount;
                var zero = Vector128<byte>.Zero;
                long i = 0;

                for (; i <= vectorEnd; i += vectorCount)
                {
                    var vec = Vector128.Load((byte*)(mask + i));
                    var cmp = Vector128.Equals(vec, zero);
                    uint bits = Vector128.ExtractMostSignificantBits(cmp);

                    uint nonZeroBits = ~bits & 0xFFFFu;
                    count += System.Numerics.BitOperations.PopCount(nonZeroBits);
                }

                if (i < size)
                {
                    var last = Vector128.Load((byte*)mask + vectorEnd);
                    uint bits = Vector128.ExtractMostSignificantBits(Vector128.Equals(last, zero));
                    count += System.Numerics.BitOperations.PopCount((~bits & 0xFFFFu) >> (int)(i - vectorEnd));
                }
            }
            else
            {
                // Scalar fallback
                for (long i = 0; i < size; i++)
                    count += ((byte*)mask)[i] != 0 ? 1 : 0;
            }

            return count;
        }

        /// <summary>
        /// SIMD helper to copy elements where mask is true.
        /// Copies from src to dst where mask[i] is true.
        /// </summary>
        /// <returns>Number of elements copied</returns>
        [System.Runtime.CompilerServices.MethodImpl(OptimizeAndInline)]
        internal static unsafe long CopyMaskedElementsHelper<T>(T* src, bool* mask, T* dst, long size)
            where T : unmanaged
        {
            long dstIdx = 0;

            // For masking, we can't easily vectorize the gather/scatter
            // But we can vectorize the mask scanning to find true indices faster
            if (Vector256.IsHardwareAccelerated && Vector256<byte>.IsSupported && size >= Vector256<byte>.Count)
            {
                int vectorCount = Vector256<byte>.Count;
                long vectorEnd = size - vectorCount;
                var zero = Vector256<byte>.Zero;
                long i = 0;

                for (; i <= vectorEnd; i += vectorCount)
                {
                    var maskVec = Vector256.Load((byte*)(mask + i));
                    var cmp = Vector256.Equals(maskVec, zero);
                    uint bits = Vector256.ExtractMostSignificantBits(cmp);
                    uint nonZeroBits = ~bits;

                    // Copy elements where mask is true
                    while (nonZeroBits != 0)
                    {
                        int bitPos = System.Numerics.BitOperations.TrailingZeroCount(nonZeroBits);
                        dst[dstIdx++] = src[i + bitPos];
                        nonZeroBits &= nonZeroBits - 1;
                    }
                }

                // Scalar tail
                for (; i < size; i++)
                {
                    if (mask[i])
                        dst[dstIdx++] = src[i];
                }
            }
            else if (Vector128.IsHardwareAccelerated && Vector128<byte>.IsSupported && size >= Vector128<byte>.Count)
            {
                int vectorCount = Vector128<byte>.Count;
                long vectorEnd = size - vectorCount;
                var zero = Vector128<byte>.Zero;
                long i = 0;

                for (; i <= vectorEnd; i += vectorCount)
                {
                    var maskVec = Vector128.Load((byte*)(mask + i));
                    var cmp = Vector128.Equals(maskVec, zero);
                    uint bits = Vector128.ExtractMostSignificantBits(cmp);
                    uint nonZeroBits = ~bits & 0xFFFFu;

                    while (nonZeroBits != 0)
                    {
                        int bitPos = System.Numerics.BitOperations.TrailingZeroCount(nonZeroBits);
                        dst[dstIdx++] = src[i + bitPos];
                        nonZeroBits &= nonZeroBits - 1;
                    }
                }

                for (; i < size; i++)
                {
                    if (mask[i])
                        dst[dstIdx++] = src[i];
                }
            }
            else
            {
                // Scalar fallback
                for (long i = 0; i < size; i++)
                {
                    if (mask[i])
                        dst[dstIdx++] = src[i];
                }
            }

            return dstIdx;
        }

        #endregion
    }
}
