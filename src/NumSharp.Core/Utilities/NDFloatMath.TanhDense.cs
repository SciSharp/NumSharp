using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    public static partial class NDFloatMath
    {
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
