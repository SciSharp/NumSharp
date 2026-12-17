using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
    /// <summary>Fresh, contiguous exp and sin loops after NumPy's dtype resolution.</summary>
    internal static unsafe class DenseUnaryLookup
    {
        // Small integer domains use the very same functions as the scalar IL. In
        // particular, NDFloatMath implements NumPy's float32 polynomials.
        private static readonly Lazy<Half[]> ByteExp = new(() => BuildBytes(false));
        private static readonly Lazy<Half[]> ByteSin = new(() => BuildBytes(true));
        private static readonly Lazy<float[]> ShortExp = new(() => BuildShorts(true, false));
        private static readonly Lazy<float[]> ShortSin = new(() => BuildShorts(true, true));
        private static readonly Lazy<float[]> UShortExp = new(() => BuildShorts(false, false));
        private static readonly Lazy<float[]> UShortSin = new(() => BuildShorts(false, true));
        private static readonly Lazy<double[]> IntExp = new(() => BuildWide(false));
        private static readonly Lazy<double[]> IntSin = new(() => BuildWide(true));

        private static Half[] BuildBytes(bool sin)
        {
            var table = new Half[384];
            for (int i = -128; i <= 255; i++)
                table[i + 128] = sin ? Half.Sin((Half)i) : Half.Exp((Half)i);
            return table;
        }

        private static float[] BuildShorts(bool signed, bool sin)
        {
            var table = new float[65536];
            if (!sin)
            {
                // NumPy's float32 exp is +0 at and below -104 and +inf from 89.
                // Leave the underflow entries zero and compute just the finite band.
                table.AsSpan(89, (signed ? 32768 : 65536) - 89).Fill(float.PositiveInfinity);
                for (int x = signed ? -103 : 0; x <= 88; x++)
                    table[unchecked((ushort)x)] = NDFloatMath.Exp(x);
                return table;
            }
            for (int i = 0; i < table.Length; i++)
            {
                float x = signed ? unchecked((short)i) : i;
                table[i] = NDFloatMath.Sin(x);
            }
            return table;
        }

        private const int Radius = 1024;

        private static double[] BuildWide(bool sin)
        {
            var table = new double[2 * Radius];
            for (int i = 0; i < table.Length; i++)
                table[i] = sin ? Math.Sin(i - Radius) : Math.Exp(i - Radius);
            return table;
        }

        internal static bool TryApply(UnaryOp op, NPTypeCode input, NPTypeCode output,
            byte* src, byte* dst, long n, UnaryKernel kernel)
        {
            if (n < 4096) return false;
            bool sin = op == UnaryOp.Sin;
            if (output == NPTypeCode.Half && input is NPTypeCode.Boolean or NPTypeCode.Byte or NPTypeCode.SByte)
            {
                var lookup = sin ? ByteSin : ByteExp;
                if (n < 65536 && !lookup.IsValueCreated) return false;
                fixed (Half* table = lookup.Value)
                {
                    Half* values = table + 128;
                    if (input == NPTypeCode.Boolean)
                        for (long i = 0; i < n; i++) ((Half*)dst)[i] = values[src[i] != 0 ? 1 : 0];
                    else if (input == NPTypeCode.SByte)
                        for (long i = 0; i < n; i++) ((Half*)dst)[i] = values[((sbyte*)src)[i]];
                    else
                        for (long i = 0; i < n; i++) ((Half*)dst)[i] = values[src[i]];
                }
                return true;
            }
            if (output == NPTypeCode.Single && input is NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Char)
            {
                var table = input == NPTypeCode.Int16
                    ? (sin ? ShortSin : ShortExp)
                    : (sin ? UShortSin : UShortExp);
                if (n < 262144 && !table.IsValueCreated) return false;
                fixed (float* values = table.Value)
                    for (long i = 0; i < n; i++) ((float*)dst)[i] = values[((ushort*)src)[i]];
                return true;
            }
            if (output == NPTypeCode.Double &&
                input is NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64 or NPTypeCode.UInt64)
            {
                // The first table and generic loop cost more than a small input's
                // scalar math. Once the table exists, smaller calls can reuse it.
                if (n < 524288 && !(sin ? IntSin : IntExp).IsValueCreated) return false;
                switch (input)
                {
                    case NPTypeCode.Int32: return Wide((int*)src, (double*)dst, n, sin);
                    case NPTypeCode.UInt32: return Wide((uint*)src, (double*)dst, n, sin);
                    case NPTypeCode.Int64: return Wide((long*)src, (double*)dst, n, sin);
                    case NPTypeCode.UInt64: return Wide((ulong*)src, (double*)dst, n, sin);
                }
            }

            // Larger domains have no practical exhaustive table. Look for an actual
            // run of equal object representations, without equating +0 and -0 or NaNs.
            if (output != input || n > int.MaxValue) return false;
            return input switch
            {
                NPTypeCode.Single => Runs((uint*)src, (uint*)dst, (int)n, kernel),
                NPTypeCode.Double => Runs((ulong*)src, (ulong*)dst, (int)n, kernel),
                NPTypeCode.Decimal or NPTypeCode.Complex => Runs((Vector128<byte>*)src, (Vector128<byte>*)dst, (int)n, kernel),
                _ => false
            };
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool Wide<T>(T* src, double* dst, long n, bool sin) where T : unmanaged, IBinaryInteger<T>
        {
            if (sin)
            {
                if (unchecked((ulong)(long.CreateSaturating(*src) + Radius)) >= 2 * Radius) return false;
                // A miss leaves the ordinary loop in charge of the entire fresh output.
                fixed (double* values = IntSin.Value)
                    for (long i = 0; i < n; i++)
                    {
                        ulong at = unchecked((ulong)(long.CreateSaturating(src[i]) + Radius));
                        if (at >= 2 * Radius) return false;
                        dst[i] = values[at];
                    }
            }
            else
            {
                // exp(-1024) is already zero and exp(1023) is already infinity.
                // Saturating conversion also puts the upper half of uint64 on the correct side.
                fixed (double* values = IntExp.Value)
                    for (long i = 0; i < n; i++)
                    {
                        long x = Math.Clamp(long.CreateSaturating(src[i]), -Radius, Radius - 1);
                        dst[i] = values[x + Radius];
                    }
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool Runs<T>(T* src, T* dst, int n, UnaryKernel kernel) where T : unmanaged, IEquatable<T>
        {
            if (!src[0].Equals(src[1]) || !src[0].Equals(src[15])) return false;
            long stride = 1, one = 1;
            for (int i = 0; i < n;)
            {
                int offset = new ReadOnlySpan<T>(src + i, n - i).IndexOfAnyExcept(src[i]);
                int end = offset < 0 ? n : i + offset;
                if (end - i < 16)
                {
                    // Mixed data: stop testing, and keep all subsequent work on the
                    // original contiguous kernel. Its length describes just the suffix.
                    long left = n - i;
                    kernel(src + i, dst + i, &stride, &left, 1, left);
                    return true;
                }
                kernel(src + i, dst + i, &stride, &one, 1, 1);
                new Span<T>(dst + i + 1, end - i - 1).Fill(dst[i]);
                i = end;
            }
            return true;
        }
    }
}
