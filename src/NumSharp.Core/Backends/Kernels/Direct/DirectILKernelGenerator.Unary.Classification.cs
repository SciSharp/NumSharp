using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        /// <summary>
        /// Dense isnan, isinf and isfinite. Only the two addresses and count are used.
        /// The general strided route keeps its own kernels and buffering policy.
        /// </summary>
        internal static unsafe UnaryKernel GetDenseClassificationKernel(UnaryOp op, NPTypeCode type)
        {
            if (type is not (NPTypeCode.Half or NPTypeCode.Complex))
                return GetPredicateContiguousKernel(op, type);
            if (!Avx2.IsSupported)
                return null;

            return _predicateContigKernels.GetOrAdd((op, type), static key => key.Input == NPTypeCode.Half
                ? (src, dst, _, _, _, n) => ClassifyHalf((ushort*)src, (byte*)dst, n, key.Op)
                : (src, dst, _, _, _, n) => ClassifyComplex((long*)src, (byte*)dst, n, key.Op));
        }

        // Clear the sign bit. IEEE magnitudes below infinity are finite, those above
        // it are NaNs, including signalling NaNs. Signed comparisons now suffice.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<T> ClassificationMask<T>(Vector256<T> bits, Vector256<T> magnitudeMask,
            Vector256<T> infinity, UnaryOp op) where T : unmanaged
        {
            var magnitude = bits & magnitudeMask;
            return op == UnaryOp.IsNan ? Vector256.GreaterThan(magnitude, infinity)
                : op == UnaryOp.IsInf ? Vector256.Equals(magnitude, infinity)
                : Vector256.LessThan(magnitude, infinity);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool ClassifyMagnitude(long magnitude, long infinity, UnaryOp op)
            => op == UnaryOp.IsNan ? magnitude > infinity
                : op == UnaryOp.IsInf ? magnitude == infinity : magnitude < infinity;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void ClassifyHalf(ushort* src, byte* dst, long n, UnaryOp op)
        {
            const short Infinity = 0x7c00;
            var abs = Vector256.Create(short.MaxValue);
            var inf = Vector256.Create(Infinity);
            long i = 0;
            for (; i <= n - 32; i += 32)
            {
                var a = ClassificationMask(Avx.LoadVector256((short*)src + i), abs, inf, op);
                var b = ClassificationMask(Avx.LoadVector256((short*)src + i + 16), abs, inf, op);
                StoreHalfCompareMasks(dst + i, a, b);
            }
            for (; i < n; i++)
                dst[i] = ClassifyMagnitude(src[i] & short.MaxValue, Infinity, op) ? (byte)1 : (byte)0;
        }

        private const long DoubleInfinityBits = 0x7ff0000000000000L;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe uint ClassifyFourComplex(long* parts, UnaryOp op)
        {
            var abs = Vector256.Create(long.MaxValue);
            var inf = Vector256.Create(DoubleInfinityBits);
            var lo = ClassificationMask(Avx.LoadVector256(parts), abs, inf, op);
            var hi = ClassificationMask(Avx.LoadVector256(parts + 4), abs, inf, op);
            uint bits = lo.ExtractMostSignificantBits() | (hi.ExtractMostSignificantBits() << 4);
            // NumPy CDOUBLE: both components must be finite. NaN and infinity
            // each test either component, so a single number can satisfy both.
            return CompressEvenBits(op == UnaryOp.IsFinite ? bits & (bits >> 1) : bits | (bits >> 1));
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void ClassifyComplex(long* parts, byte* dst, long n, UnaryOp op)
        {
            long i = 0;
            for (; i <= n - 8; i += 8)
            {
                long* p = parts + 2 * i;
                uint bits = ClassifyFourComplex(p, op) | (ClassifyFourComplex(p + 8, op) << 4);
                *(ulong*)(dst + i) = SpreadBitsToBytes(bits);
            }
            for (; i < n; i++)
            {
                bool re = ClassifyMagnitude(parts[2 * i] & long.MaxValue, DoubleInfinityBits, op);
                bool im = ClassifyMagnitude(parts[2 * i + 1] & long.MaxValue, DoubleInfinityBits, op);
                bool match = op == UnaryOp.IsFinite ? re && im : re || im;
                dst[i] = match ? (byte)1 : (byte)0;
            }
        }
    }
}
