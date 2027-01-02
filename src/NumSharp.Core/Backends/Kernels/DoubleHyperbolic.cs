using System;
using NumSharp.Utilities;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.CompilerServices;
using Double8 = System.Runtime.Intrinsics.Vector512<double>;
using Double4 = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Dense binary64 hyperbolic functions on |x| &lt; 1. Gate each reduction
/// on the host math library and available vector instructions.
/// </summary>
internal static unsafe partial class DoubleHyperbolic
{
    // The host library can use a different expm1 polynomial even on x64.
    // Compare diagnostic inputs where scalar, fused Horner and grouped FMA
    // evaluations disagree. Never initialize this check on unsupported CPUs.
    internal static bool Supported => Avx.IsSupported &&
        (RuntimeInformation.RuntimeIdentifier == "win-x64" ||
         RuntimeInformation.RuntimeIdentifier == "linux-x64" && (!Fma.IsSupported || Avx2.IsSupported)) &&
        Host.Matches;

    private static class Host
    {
        internal static readonly bool Matches;

        static Host() => Matches = Check();

        private static bool Check()
        {
            ReadOnlySpan<double> samples =
            [
                16351 / 1048576.0, 39012 / 1048576.0, 40594 / 1048576.0, 62264 / 1048576.0,
                189567 / 1048576.0, 235586 / 1048576.0, 237687 / 1048576.0, 268204 / 1048576.0,
                0.34657335281665974, 0.34657359123139037, 0.5, 0.854, 0.98, 0.9999999999999999
            ];
            foreach (double a in samples)
            {
                if (OperatingSystem.IsWindows())
                {
                    if (-Math.Sinh(a) != Math.Sinh(-a) || Math.Cosh(a) != Math.Cosh(-a)) return false;
                    continue;
                }
                double s = Fma.IsSupported ? Sinh(D(a)).GetElement(0) : SinhAvx(D(a)).GetElement(0);
                double c = Fma.IsSupported ? Cosh(D(a)).GetElement(0) : CoshAvx(D(a)).GetElement(0);
                if (s != Math.Sinh(a) || c != Math.Cosh(a)) return false;
            }
            return true;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double4 D(double x) => Vector256.Create(x);

    // The rational correction from NDLog1pExpm1Math.Expm1Sun with
    // explicitly grouped FMA operations. Rounding here affects the last bit.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double4 Core(Double4 x)
    {
        const double q1 = -3.33333333333331316428e-02, q2 = 1.58730158725481460165e-03;
        const double q3 = -7.93650757867487942473e-05, q4 = 4.00821782732936239552e-06;
        const double q5 = -2.01099218183624371326e-07;
        var half = x * D(0.5);
        var h = x * half;
        var h2 = h * h;
        var r = Fma.MultiplyAdd(h, D(q1), D(1));
        var s = Fma.MultiplyAdd(h, D(q3), D(q2));
        var t = Fma.MultiplyAdd(h, D(q5), D(q4));
        r = Fma.MultiplyAdd(h2 * h2, t, Fma.MultiplyAdd(h2, s, r));
        t = Fma.MultiplyAddNegated(r, half, D(3));
        return h * ((r - t) / Fma.MultiplyAddNegated(x, t, D(6)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double4 Sinh(Double4 a)
    {
        // At half ln(2) the high word selects either no reduction or k = 1.
        var reduce = Vector256.GreaterThan(a.AsInt64(), Vector256.Create(0x3fd62e42ffffffffL)).AsDouble();
        var hi = a - (reduce & D(6.93147180369123816490e-01));
        var lo = reduce & D(1.90821492927058770002e-10);
        var x = hi - lo;
        var c = (hi - x) - lo;
        var h = x * (x * D(0.5));
        var e = Core(x);
        var direct = x - Fma.MultiplySubtract(x, e, h);
        e = Fma.MultiplySubtract(x, e - c, c) - h;
        var scaled = Vector256.ConditionalSelect(Vector256.LessThan(x, D(-0.25)),
            D(2) * ((x + D(0.5)) - e), Fma.MultiplyAdd(D(2), x - e, D(1)));
        var m = Vector256.ConditionalSelect(reduce, scaled, direct);
        return D(0.5) * (D(2) * m - (m * m) / (D(1) + m));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double4 Cosh(Double4 a)
    {
        var lower = Vector256.LessThan(a.AsInt64(), Vector256.Create(0x3fd62e4300000000L)).AsDouble();
        uint mask = lower.ExtractMostSignificantBits();
        Double4 small = default;
        if (mask != 0)
        {
            var t = a - Fma.MultiplySubtract(a, Core(a), a * (a * D(0.5)));
            small = D(1) + t * t / (D(2) * (D(1) + t));
            if (mask == 15) return small;
        }
        // The upper region uses exp itself. Adding one to expm1 would
        // introduce a second rounding.
        var exp = NDFloatMath.ExpReduced(a);
        var big = D(0.5) * exp + D(0.5) / exp;
        return Vector256.ConditionalSelect(lower, small, big);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static long Prefix(double* src, double* dst, long n, bool cosh)
    {
        if (OperatingSystem.IsWindows()) return PrefixWindows(src, dst, n, cosh);
        if (!Fma.IsSupported) return PrefixAvx(src, dst, n, cosh);
        long start = Avx512F.IsSupported ? PrefixWide(src, dst, n, cosh) : 0;
        // A partial eight-lane group can still have four valid lanes.
        return start + PrefixFour(src + start, dst + start, n - start, cosh);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long PrefixFour(double* src, double* dst, long n, bool cosh)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var x = Vector256.Load(src + i);
            var a = Vector256.Abs(x);
            // Test bits so that NaNs, infinities and both endpoints of
            // the interval go back to the caller's original scalar kernel.
            if (Vector256.GreaterThanAny(a.AsInt64(), Vector256.Create(0x3fefffffffffffffL))) break;
            var tiny = Vector256.LessThan(a.AsInt64(), Vector256.Create(0x3e30000000000000L)).AsDouble();
            var z = Vector256.AndNot(a, tiny);
            var v = cosh ? Cosh(z) : (Sinh(z) | (x & D(-0.0)));
            Vector256.ConditionalSelect(tiny, cosh ? D(1) : x, v).Store(dst + i);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double8 W(double x) => Vector512.Create(x);

    // Same expression tree as the four-lane reduction above.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double8 Core(Double8 x)
    {
        const double q1 = -3.33333333333331316428e-02, q2 = 1.58730158725481460165e-03;
        const double q3 = -7.93650757867487942473e-05, q4 = 4.00821782732936239552e-06;
        const double q5 = -2.01099218183624371326e-07;
        var half = x * W(0.5);
        var h = x * half;
        var h2 = h * h;
        var r = Avx512F.FusedMultiplyAdd(h, W(q1), W(1));
        var s = Avx512F.FusedMultiplyAdd(h, W(q3), W(q2));
        var t = Avx512F.FusedMultiplyAdd(h, W(q5), W(q4));
        r = Avx512F.FusedMultiplyAdd(h2 * h2, t, Avx512F.FusedMultiplyAdd(h2, s, r));
        t = Avx512F.FusedMultiplyAddNegated(r, half, W(3));
        return h * ((r - t) / Avx512F.FusedMultiplyAddNegated(x, t, W(6)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double8 Sinh(Double8 a)
    {
        // At half ln(2) the high word selects either no reduction or k = 1.
        var reduce = Vector512.GreaterThan(a.AsInt64(), Vector512.Create(0x3fd62e42ffffffffL)).AsDouble();
        var hi = a - (reduce & W(6.93147180369123816490e-01));
        var lo = reduce & W(1.90821492927058770002e-10);
        var x = hi - lo;
        var c = (hi - x) - lo;
        var h = x * (x * W(0.5));
        var e = Core(x);
        var direct = x - Avx512F.FusedMultiplySubtract(x, e, h);
        e = Avx512F.FusedMultiplySubtract(x, e - c, c) - h;
        var scaled = Vector512.ConditionalSelect(Vector512.LessThan(x, W(-0.25)),
            W(2) * ((x + W(0.5)) - e), Avx512F.FusedMultiplyAdd(W(2), x - e, W(1)));
        var m = Vector512.ConditionalSelect(reduce, scaled, direct);
        return W(0.5) * (W(2) * m - (m * m) / (W(1) + m));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Double8 Cosh(Double8 a)
    {
        var lower = Vector512.LessThan(a.AsInt64(), Vector512.Create(0x3fd62e4300000000L)).AsDouble();
        ulong mask = lower.ExtractMostSignificantBits();
        Double8 small = default;
        if (mask != 0)
        {
            var t = a - Avx512F.FusedMultiplySubtract(a, Core(a), a * (a * W(0.5)));
            small = W(1) + t * t / (W(2) * (W(1) + t));
            if (mask == 255) return small;
        }
        // The upper region uses exp itself. Adding one to expm1 would
        // introduce a second rounding.
        var exp = NDFloatMath.ExpReduced(a);
        var big = W(0.5) * exp + W(0.5) / exp;
        return Vector512.ConditionalSelect(lower, small, big);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long PrefixWide(double* src, double* dst, long n, bool cosh)
    {
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var x = Vector512.Load(src + i);
            var a = Vector512.Abs(x);
            // Test bits so that NaNs, infinities and both endpoints of
            // the interval go back to the caller's original scalar kernel.
            if (Vector512.GreaterThanAny(a.AsInt64(), Vector512.Create(0x3fefffffffffffffL))) break;
            var tiny = Vector512.LessThan(a.AsInt64(), Vector512.Create(0x3e30000000000000L)).AsDouble();
            var z = Vector512.AndNot(a, tiny);
            var v = cosh ? Cosh(z) : (Sinh(z) | (x & W(-0.0)));
            Vector512.ConditionalSelect(tiny, cosh ? W(1) : x, v).Store(dst + i);
        }
        return i;
    }
}
