using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

// Binary32 results with four binary64 intermediates. AVX1 has no gather,
// so reduce to a symmetric interval without table lookups.
internal static unsafe class FloatTranscendentals
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double x) => Vector256.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V MulAdd(V a, V b, V c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : Avx.Add(Avx.Multiply(a, b), c);

    // A normal binary32 midpoint has bit 28 set and the other 28
    // discarded bits clear. Rebase the low bits as an ordinary double
    // so AVX1 can compare all four distances without integer AVX2.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint Midpoints(V y, long margin)
    {
        var low = Avx.Or(Avx.And(y, Vector256.Create(0x1fffffffL).AsDouble()), D(1));
        var distance = Avx.AndNot(D(-0.0), Avx.Subtract(low, D(1 + 1.0 / 16777216)));
        return (uint)Avx.MoveMask(Avx.CompareLessThanOrEqual(distance, D(margin / 4503599627370496.0)));
    }

    // Approximate exp(x) as 2^k times exp(r), |r| <= log(2)/2.
    // Nine Chebyshev nodes (mpmath, 85 digits), maximum absolute error
    // below 8.1e-13 before scaling. No AVX2 lookup or FMA required.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V Exp(V a)
    {
        var shift = D(6755399441055744.0);
        var z = MulAdd(a, D(1.4426950408889634), shift);
        var k = Avx.Subtract(z, shift);
        var scale = ((z.AsInt64() + Vector256.Create(1023L)) << 52).AsDouble();
        var x = MulAdd(k, D(-0.6931471805599453), a);
        var x2 = Avx.Multiply(x, x);
        var x4 = Avx.Multiply(x2, x2);
        var p = MulAdd(x, D(0.9999999999797852), D(1));
        var q = MulAdd(x, D(0.16666666891045775), D(0.49999999999797934));
        var s = MulAdd(x, D(0.008333266097949614), D(0.041666666890957));
        var t = MulAdd(x, D(0.00019915866926782682), D(0.0013888821677630362));
        var low = MulAdd(x2, q, p);
        var high = MulAdd(x4, D(2.4876164022625967e-05), MulAdd(x2, t, s));
        return Avx.Multiply(scale, MulAdd(x4, high, low));
    }

    // Interpolate cbrt((x + 3) / 4) for -1 <= x <= 1 using 14
    // Chebyshev nodes (mpmath, 85 digits). Maximum estimated absolute
    // error 3.44e-13. Leave 65536 double ulps around each single midpoint
    // for the host cbrtf, also used for subnormals and exceptional inputs.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Cbrt(float* src, float* dst, long n, double* scale)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var bits = Vector128.Load((uint*)src + i);
            var e = (bits >> 23) & Vector128.Create(255u);
            uint retry = Vector128.GreaterThan(e - Vector128.Create(1u), Vector128.Create(253u))
                .ExtractMostSignificantBits();
            var m = ((bits & Vector128.Create(0x7fffffu)) | Vector128.Create(0x40000000u)).AsSingle();
            var x = Avx.ConvertToVector256Double(m - Vector128.Create(3f));
            var x2 = Avx.Multiply(x, x);
            var x4 = Avx.Multiply(x2, x2);
            var a = MulAdd(x, D(0.1009511440463035), D(0.9085602964158287));
            var b = MulAdd(x, D(0.0020771840266752073), D(-0.011216793759305356));
            var c = MulAdd(x, D(0.00011283480285627401), D(-0.00046159682787092897));
            var d = MulAdd(x, D(7.893103941963816e-06), D(-2.9251204195129116e-05));
            var f = MulAdd(x, D(6.245354906989829e-07), D(-2.198991092128709e-06));
            var g = MulAdd(x, D(4.997105492737233e-08), D(-1.7094839382959164e-07));
            var h = MulAdd(x, D(6.52154635615112e-09), D(-2.1692655388332932e-08));
            var lo = MulAdd(x4, MulAdd(x2, d, c), MulAdd(x2, b, a));
            var hi = MulAdd(x4, h, MulAdd(x2, g, f));
            var factors = Vector256.Create(scale[e.GetElement(0)], scale[e.GetElement(1)],
                                           scale[e.GetElement(2)], scale[e.GetElement(3)]);
            var y = Avx.Multiply(factors, MulAdd(Avx.Multiply(x4, x4), hi, lo));
            retry |= Midpoints(y, 65536);
            (Avx.ConvertToVector128Single(y) | (bits.AsSingle() & Vector128.Create(-0.0f))).Store(dst + i);
            for (; retry != 0; retry &= retry - 1)
            {
                int j = System.Numerics.BitOperations.TrailingZeroCount(retry);
                dst[i + j] = MathF.Cbrt(src[i + j]);
            }
        }
        for (; i < n; i++) dst[i] = MathF.Cbrt(src[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Log10(float* src, float* dst, long n)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var bits = Vector128.Load(src + i).AsInt32();
            // Divide by the nearest power of two. The residual is in
            // [sqrt(1/2), sqrt(2)), including for x close to one.
            var k = (bits - Vector128.Create(0x3f3504f3)) >> 23;
            var m = Avx.ConvertToVector256Double((bits - (k << 23)).AsSingle());
            var r = Avx.Divide(Avx.Subtract(m, D(1)), Avx.Add(m, D(1)));
            var h = Avx.Multiply(r, r);
            // log(m) = 2 * atanh(r), |r| < 0.172. Discarded terms
            // after r^19 are below 2e-17 in absolute value.
            var a = MulAdd(h, D(1.0 / 19), D(1.0 / 17));
            var b = MulAdd(h, D(1.0 / 15), D(1.0 / 13));
            var c = MulAdd(h, D(1.0 / 11), D(1.0 / 9));
            var d = MulAdd(h, D(1.0 / 7), D(1.0 / 5));
            var e = MulAdd(h, D(1.0 / 3), D(1));
            var h2 = Avx.Multiply(h, h);
            var p = MulAdd(Avx.Multiply(h2, h2), MulAdd(h2, a, b), MulAdd(h2, c, d));
            var log = Avx.Multiply(Avx.Add(r, r), MulAdd(h2, p, e));
            var y = Avx.Multiply(MulAdd(Avx.ConvertToVector256Double(k), D(0.6931471805599453), log),
                D(0.4342944819032518));
            Avx.ConvertToVector128Single(y).Store(dst + i);
            uint retry = Midpoints(y, 1024);
            retry |= Vector128.GreaterThan((bits - Vector128.Create(0x3f000000)).AsUInt32(),
                Vector128.Create(0x04000000u)).ExtractMostSignificantBits();
            for (; retry != 0; retry &= retry - 1)
            {
                int j = System.Numerics.BitOperations.TrailingZeroCount(retry);
                dst[i + j] = MathF.Log10(src[i + j]);
            }
        }
        for (; i < n; i++) dst[i] = MathF.Log10(src[i]);
    }
}
