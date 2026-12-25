using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    public static partial class NDFloatMath
    {
        // The interval index selects one of 32 floats or 16 doubles. A pair
        // of ZMM registers holds one coefficient for all intervals, so a
        // two-source permute replaces the per-input transpose. Each
        // coefficient column is built from the original NumPy tables at startup
        // (TanhColumnsF32 and TanhColumnsF64, behind the tables).

        /// <summary>Lays a table of rows out by columns, on a cache line.</summary>
        /// <typeparam name="T">The numbers' type.</typeparam>
        /// <param name="rows">The table, one interval's coefficients after another's.</param>
        /// <param name="count">The intervals.</param>
        /// <param name="width">The coefficients of one.</param>
        /// <returns>The columns' address, in memory that is never given back.</returns>
        private static unsafe T* TanhColumns<T>(T[] rows, int count, int width) where T : unmanaged
        {
            var columns = (T*)NativeMemory.AlignedAlloc((nuint)(count * width * sizeof(T)), 64);
            for (int i = 0; i < count; i++)
                for (int j = 0; j < width; j++)
                    columns[j * count + i] = rows[i * width + j];
            return columns;
        }

        /// <summary>One coefficient for each of sixteen lanes.</summary>
        /// <param name="p">Its column.</param>
        /// <param name="i">Per lane, the interval; bits above the fifth are not looked at.</param>
        /// <returns>The coefficients.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector512<float> Pick(float* p, Vector512<int> i)
            => Avx512F.PermuteVar16x32x2(Vector512.LoadAligned(p), i, Vector512.LoadAligned(p + 16));

        /// <summary>One coefficient for each of eight lanes, with permutes of 256 bits that reach 16 intervals each.</summary>
        /// <param name="p">Its column.</param>
        /// <param name="i">Per lane, the interval.</param>
        /// <param name="isUpper">Per lane, whether the interval is one of the last 16.</param>
        /// <returns>The coefficients.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<float> Pick(float* p, Vector256<int> i, Vector256<float> isUpper)
            => Vector256.ConditionalSelect(isUpper,
                Avx512F.VL.PermuteVar8x32x2(Vector256.LoadAligned(p + 16), i, Vector256.LoadAligned(p + 24)),
                Avx512F.VL.PermuteVar8x32x2(Vector256.LoadAligned(p), i, Vector256.LoadAligned(p + 8)));

        /// <summary>One coefficient for each of eight lanes.</summary>
        /// <param name="p">Its column.</param>
        /// <param name="i">Per lane, the interval; bits above the fourth are not looked at.</param>
        /// <returns>The coefficients.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector512<double> Pick(double* p, Vector512<long> i)
            => Avx512F.PermuteVar8x64x2(Vector512.LoadAligned(p), i, Vector512.LoadAligned(p + 8));

        /// <summary>The float32 tanh of a run, sixteen lanes at a time, with the bits of <see cref="Tanh(float)"/>.</summary>
        /// <param name="src">The first operand.</param>
        /// <param name="dst">The first result; the operand's address, or memory apart from it.</param>
        /// <param name="n">The number of elements.</param>
        /// <remarks>Needs AVX-512. The sixteen registers that hold the table keep it for the whole run: nothing tells the compiler that a
        /// result does not go into the table, so it would load all of it again for every sixteen elements.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe void TanhWide(float* src, float* dst, long n)
        {
            long i = 0;
            if (n >= 16)
            {
                float* p = TanhColumnsF32;
                Vector512<float> a = Vector512.LoadAligned(p), a2 = Vector512.LoadAligned(p + 16), b = Vector512.LoadAligned(p + 1 * 32), b2 = Vector512.LoadAligned(p + 1 * 32 + 16),
                    c = Vector512.LoadAligned(p + 2 * 32), c2 = Vector512.LoadAligned(p + 2 * 32 + 16), d = Vector512.LoadAligned(p + 3 * 32), d2 = Vector512.LoadAligned(p + 3 * 32 + 16),
                    e = Vector512.LoadAligned(p + 4 * 32), e2 = Vector512.LoadAligned(p + 4 * 32 + 16), f = Vector512.LoadAligned(p + 5 * 32), f2 = Vector512.LoadAligned(p + 5 * 32 + 16),
                    g = Vector512.LoadAligned(p + 6 * 32), g2 = Vector512.LoadAligned(p + 6 * 32 + 16), h = Vector512.LoadAligned(p + 7 * 32), h2 = Vector512.LoadAligned(p + 7 * 32 + 16);
                for (; i <= n - 16; i += 16)
                {
                    var x = Vector512.Load(src + i);
                    var bits = x.AsInt32() & Vector512.Create((int)TanhNdNanMaskF32);
                    var key = Vector512.Min(Vector512.Max(bits - Vector512.Create(TanhIndexBiasF32),
                        Vector512<int>.Zero), Vector512.Create(TanhIndexClampF32)) >> 21;
                    var y = Vector512.Abs(x) - Avx512F.PermuteVar16x32x2(h, key, h2);
                    var r = Avx512F.PermuteVar16x32x2(a, key, a2);
                    r = Avx512F.FusedMultiplyAdd(r, y, Avx512F.PermuteVar16x32x2(b, key, b2));
                    r = Avx512F.FusedMultiplyAdd(r, y, Avx512F.PermuteVar16x32x2(c, key, c2));
                    r = Avx512F.FusedMultiplyAdd(r, y, Avx512F.PermuteVar16x32x2(d, key, d2));
                    r = Avx512F.FusedMultiplyAdd(r, y, Avx512F.PermuteVar16x32x2(e, key, e2));
                    r = Avx512F.FusedMultiplyAdd(r, y, Avx512F.PermuteVar16x32x2(f, key, f2));
                    r = Avx512F.FusedMultiplyAdd(r, y, Avx512F.PermuteVar16x32x2(g, key, g2));
                    if (Vector512.GreaterThanAny(bits, Vector512.Create(TanhSaturatedF32)))
                    {
                        var saturated = Vector512.GreaterThan(bits, Vector512.Create(TanhSaturatedF32));
                        r = Vector512.ConditionalSelect(saturated.AsSingle(), Vector512.Create(1.0f), r);
                        r |= x & Vector512.Create(-0.0f);
                        r = Vector512.ConditionalSelect(Vector512.Equals(x, x), r,
                            Vector512.Create(BitConverter.UInt32BitsToSingle(CanonicalNaNBits)));
                        r.Store(dst + i);
                    }
                    else
                        (r | (x & Vector512.Create(-0.0f))).Store(dst + i);
                }
            }
            for (; i < n; i++) dst[i] = Tanh(src[i]);
        }

        /// <summary>The float64 tanh of a run, eight lanes at a time, with the bits of <see cref="Tanh(double)"/>.</summary>
        /// <param name="src">The first operand.</param>
        /// <param name="dst">The first result; the operand's address, or memory apart from it.</param>
        /// <param name="n">The number of elements.</param>
        /// <remarks>Needs AVX-512. Its table is 36 registers long, more than there are.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe void TanhWide(double* src, double* dst, long n)
        {
            long i = 0;
            double* p = TanhColumnsF64;
            {
                for (; i <= n - 8; i += 8)
                {
                    var x = Vector512.Load(src + i);
                    var bits = x.AsInt64() & Vector512.Create((long)TanhNdNanMaskF64);
                    var key = Vector512.Min(Vector512.Max(bits - Vector512.Create(TanhIndexBiasF64),
                        Vector512<long>.Zero), Vector512.Create((long)TanhIndexClampF64 << 32)) >> 51;
                    var y = Vector512.Abs(x) - Pick(p, key);
                    var r = Pick(p + 17 * 16, key);
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 16 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 15 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 14 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 13 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 12 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 11 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 10 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 9 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 8 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 7 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 6 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 5 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 4 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 3 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 2 * 16, key));
                    r = Avx512F.FusedMultiplyAdd(r, y, Pick(p + 1 * 16, key));
                    if (Vector512.GreaterThanAny(bits, Vector512.Create(TanhSaturatedF64)))
                    {
                        var saturated = Vector512.GreaterThan(bits, Vector512.Create(TanhSaturatedF64));
                        r = Vector512.ConditionalSelect(saturated.AsDouble(), Vector512.Create(1.0), r);
                        r |= x & Vector512.Create(-0.0);
                        r = Vector512.ConditionalSelect(Vector512.Equals(x, x), r,
                            Vector512.Create(BitConverter.UInt64BitsToDouble(CanonicalNaNBitsF64)));
                        r.Store(dst + i);
                    }
                    else
                        (r | (x & Vector512.Create(-0.0))).Store(dst + i);
                }
            }
            for (; i < n; i++) dst[i] = Tanh(src[i]);
        }

        // NumPy's simd_tanh_f64 (loops_hyperbolic.dispatch.cpp.src), with the
        // same interval, recentering, coefficients and FMA order as Tanh(double).
        // Each lane needs 18 adjacent doubles. Load the rows and transpose four
        // coefficients at a time instead of issuing 18 gathers per vector.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe void TanhDense(double* src, double* dst, long n)
        {
            long i = 0;
            fixed (double* lut = TanhLutF64)
            {
                for (; i <= n - 4; i += 4)
                {
                    var x = Vector256.Load(src + i);
                    var magnitude = Vector256.Abs(x);
                    var bits = magnitude.AsInt64() & Vector256.Create((long)TanhNdNanMaskF64);
                    if (Vector256.GreaterThanAny(bits, Vector256.Create(TanhSaturatedF64)))
                    {
                        // Includes NaNs of either sign and infinities.
                        for (int j = 0; j < 4; j++) dst[i + j] = Tanh(src[i + j]);
                        continue;
                    }
                    var high = Avx2.PermuteVar8x32(bits.AsInt32(), Vector256.Create(1, 3, 5, 7, 0, 0, 0, 0)).GetLower();
                    var keys = high - Vector128.Create((int)(TanhIndexBiasF64 >> 32));
                    keys = Vector128.Min(Vector128.Max(keys, Vector128<int>.Zero), Vector128.Create(TanhIndexClampF64));
                    var offsets = Vector128.ShiftRightLogical(keys, 19) * 18;
                    double* a = lut + offsets.GetElement(0);
                    double* b = lut + offsets.GetElement(1);
                    double* c = lut + offsets.GetElement(2);
                    double* d = lut + offsets.GetElement(3);

                    var ac = Vector256.Create(Vector128.Load(a), Vector128.Load(c));
                    var bd = Vector256.Create(Vector128.Load(b), Vector128.Load(d));
                    var y = magnitude - Avx.UnpackLow(ac, bd);
                    Transpose(a + 14, b + 14, c + 14, d + 14, out var c14, out var c15, out var c16, out var r);
                    r = Fma.MultiplyAdd(r, y, c16);
                    r = Fma.MultiplyAdd(r, y, c15);
                    r = Fma.MultiplyAdd(r, y, c14);
                    r = Horner4(r, y, a + 10, b + 10, c + 10, d + 10);
                    r = Horner4(r, y, a + 6, b + 6, c + 6, d + 6);
                    r = Horner4(r, y, a + 2, b + 2, c + 2, d + 2);
                    r = Fma.MultiplyAdd(r, y, Avx.UnpackHigh(ac, bd));
                    (r | (x & Vector256.Create(-0.0))).Store(dst + i);
                }
            }
            for (; i < n; i++) dst[i] = Tanh(src[i]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<double> Horner4(Vector256<double> r, Vector256<double> y,
            double* a, double* b, double* c, double* d)
        {
            Transpose(a, b, c, d, out var c0, out var c1, out var c2, out var c3);
            r = Fma.MultiplyAdd(r, y, c3);
            r = Fma.MultiplyAdd(r, y, c2);
            r = Fma.MultiplyAdd(r, y, c1);
            return Fma.MultiplyAdd(r, y, c0);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe void Transpose(double* a, double* b, double* c, double* d,
            out Vector256<double> c0, out Vector256<double> c1, out Vector256<double> c2, out Vector256<double> c3)
        {
            var x = Vector256.Load(a);
            var y = Vector256.Load(b);
            var z = Vector256.Load(c);
            var w = Vector256.Load(d);
            var ac0 = Avx.Permute2x128(x, z, 0x20);
            var bd0 = Avx.Permute2x128(y, w, 0x20);
            var ac1 = Avx.Permute2x128(x, z, 0x31);
            var bd1 = Avx.Permute2x128(y, w, 0x31);
            c0 = Avx.UnpackLow(ac0, bd0);
            c1 = Avx.UnpackHigh(ac0, bd0);
            c2 = Avx.UnpackLow(ac1, bd1);
            c3 = Avx.UnpackHigh(ac1, bd1);
        }
    }
}
