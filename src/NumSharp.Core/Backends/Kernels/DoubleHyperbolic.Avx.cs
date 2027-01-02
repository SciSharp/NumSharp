using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using V = System.Runtime.Intrinsics.Vector256<double>;
using static System.Runtime.Intrinsics.X86.Avx;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class DoubleHyperbolic
{
    // The original exponential reduction uses the high word to select k = 1.
    private const double ReduceAt = 0.3465735912322998; // 0x3fd62e4300000000

    // The same grouped polynomial as Core, with separate rounding at each step.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V CoreAvx(V x)
    {
        var half = Multiply(x, D(0.5));
        var h = Multiply(half, x);
        var h2 = Multiply(h, h);
        var a = Add(Multiply(h, D(-3.33333333333331316428e-02)), D(1));
        var b = Add(Multiply(h, D(-7.93650757867487942473e-05)), D(1.58730158725481460165e-03));
        var c = Add(Multiply(h, D(-2.01099218183624371326e-07)), D(4.00821782732936239552e-06));
        var r = Add(Add(a, Multiply(h2, b)), Multiply(Multiply(h2, h2), c));
        var t = Subtract(D(3), Multiply(r, half));
        return Multiply(h, Divide(Subtract(r, t), Subtract(D(6), Multiply(x, t))));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V SinhAvx(V a)
    {
        var reduce = CompareGreaterThanOrEqual(a, D(ReduceAt));
        var hi = Subtract(a, And(reduce, D(6.93147180369123816490e-01)));
        var lo = And(reduce, D(1.90821492927058770002e-10));
        var x = Subtract(hi, lo);
        var c = Subtract(Subtract(hi, x), lo);
        var h = Multiply(x, Multiply(x, D(0.5)));
        var e = CoreAvx(x);
        var direct = Subtract(x, Subtract(Multiply(x, e), h));
        e = Subtract(Subtract(Multiply(x, Subtract(e, c)), c), h);
        var scaled = BlendVariable(Add(Multiply(D(2), Subtract(x, e)), D(1)),
            Multiply(D(2), Subtract(Add(x, D(0.5)), e)), CompareLessThan(x, D(-0.25)));
        var m = BlendVariable(direct, scaled, reduce);
        return Multiply(D(0.5), Subtract(Add(m, m), Divide(Multiply(m, m), Add(D(1), m))));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V ExpAvx(V a) => ExpAvx(a, V.Zero, false);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V ExpAvx(V a, V tailOfArgument, bool binary)
    {
        // NDFloatMath.ExpReduced without FMA or AVX2 gather. Callers
        // keep the scale and any significant correction normal.
        var shift = D(6755399441055744.0);
        var z = Add(Multiply(a, D(184.6649652337873)), shift);
        var kd = Subtract(z, shift);
        var idx = z.AsInt64() & Vector256.Create(127L);
        V h, tail;
        fixed (double* hi = NDFloatMath.Exp2High, lo = NDFloatMath.Exp2Low)
        {
            h = Vector256.Create(hi[idx.GetElement(0)], hi[idx.GetElement(1)], hi[idx.GetElement(2)], hi[idx.GetElement(3)]);
            tail = Vector256.Create(lo[idx.GetElement(0)], lo[idx.GetElement(1)], lo[idx.GetElement(2)], lo[idx.GetElement(3)]);
        }
        var r = Add(Multiply(kd, D(-0.005415212348111709)), a);
        r = Add(Multiply(kd, D(-1.2864023111638346e-14)), r);
        if (binary) r = Add(r, tailOfArgument);
        var r2 = Multiply(r, r);
        var p = Add(Multiply(r, D(0.16666666666665886)), D(0.49999999999996786));
        var q = Add(Multiply(r, D(0.008333335853059549)), D(0.0416666808410674));
        var t = Add(Multiply(r2, p), Add(r, tail));
        t = Add(Multiply(Multiply(r2, r2), q), t);
        var scale = (h.AsInt64() + ((z.AsInt64() & Vector256.Create(-128L)) << 45)).AsDouble();
        return Add(Multiply(t, scale), scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V CoshAvx(V a)
    {
        var lower = CompareLessThan(a, D(ReduceAt));
        var small = V.Zero;
        if (MoveMask(lower) != 0)
        {
            var t = Subtract(a, Subtract(Multiply(a, CoreAvx(a)), Multiply(a, Multiply(a, D(0.5)))));
            small = Add(D(1), Divide(Multiply(t, t), Multiply(D(2), Add(D(1), t))));
            if (MoveMask(lower) == 15) return small;
        }
        var exp = ExpAvx(a);
        return BlendVariable(Add(Multiply(D(0.5), exp), Divide(D(0.5), exp)), small, lower);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long PrefixAvx(double* src, double* dst, long n, bool cosh)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var x = LoadVector256(src + i);
            var a = AndNot(D(-0.0), x);
            if (MoveMask(CompareLessThan(a, D(1))) != 15) break;
            var tiny = CompareLessThan(a, D(3.725290298461914e-9));
            var z = AndNot(tiny, a);
            var y = cosh ? CoshAvx(z) : Or(SinhAvx(z), And(x, D(-0.0)));
            Store(dst + i, BlendVariable(y, cosh ? D(1) : x, tiny));
        }
        return i;
    }

    // The Windows CRT rounds both functions differently. Evaluate positive
    // magnitudes with the original functions, then restore the odd sign in
    // one vector operation. An unordered comparison keeps NaNs out of the loop.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long PrefixWindows(double* src, double* dst, long n, bool cosh)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var x = LoadVector256(src + i);
            var a = AndNot(D(-0.0), x);
            if (MoveMask(CompareLessThan(a, D(1))) != 15) break;
            var y = cosh
                ? Vector256.Create(Math.Cosh(a.GetElement(0)), Math.Cosh(a.GetElement(1)),
                                   Math.Cosh(a.GetElement(2)), Math.Cosh(a.GetElement(3)))
                : Vector256.Create(Math.Sinh(a.GetElement(0)), Math.Sinh(a.GetElement(1)),
                                   Math.Sinh(a.GetElement(2)), Math.Sinh(a.GetElement(3)));
            Store(dst + i, cosh ? y : Or(y, And(x, D(-0.0))));
        }
        return i;
    }
}
