using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static NumSharp.Backends.Kernels.LogReductionData;
using static System.Runtime.Intrinsics.X86.Avx512F;
using V = System.Runtime.Intrinsics.Vector512<double>;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Vectorize the two scalar reductions for inverse hyperbolic functions.
/// Near zero the low part of 1+x participates in the final rounding.
/// Beyond two the reduction uses the ordinary logarithm instead.
/// Only used with an independent destination on a matching host.
/// </summary>
internal static unsafe partial class DoubleInverseHyperbolic
{
    private interface IOperation { static abstract UnaryOp Op { get; } }
    private readonly struct Sinh : IOperation { public static UnaryOp Op => UnaryOp.Asinh; }
    private readonly struct Cosh : IOperation { public static UnaryOp Op => UnaryOp.Acosh; }
    private readonly struct Tanh : IOperation { public static UnaryOp Op => UnaryOp.Atanh; }

    internal static bool Supports(UnaryOp op)
        => op is (UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh) &&
           (UseWide || UseFour) && Host.Matches;

    private static bool UseWide => Avx512DQ.IsSupported && Logarithms.Supported(UnaryOp.Log, NPTypeCode.Double);

    // The Linux reduction below models the unfused libm path. A runtime
    // switch can hide FMA from managed code while libc still uses it, so
    // check the actual rounding on the host before enabling it.
    private static bool UseFour => Avx.IsSupported &&
        (RuntimeInformation.RuntimeIdentifier == "win-x64" ||
         !Fma.IsSupported && RuntimeInformation.RuntimeIdentifier == "linux-x64");

    private static class Host
    {
        internal static readonly bool Matches = Check<Sinh>() && Check<Cosh>() && Check<Tanh>();

        private static bool Check<T>() where T : struct, IOperation
        {
            ReadOnlySpan<double> values =
            [
                0.001953125, 0.037, 0.104, 0.1123299, 0.177, 0.18, 0.224, 0.234567,
                0.331, 0.365, 0.47, 0.499, 0.517, 0.69, 0.75, 0.99,
                0.531, 0.845, 0.71, 0.555, 0.439, 0.619, 0.911, 0.989
            ];
            double* src = stackalloc double[values.Length];
            double* dst = stackalloc double[values.Length];
            for (int i = 0; i < values.Length; i++)
                src[i] = T.Op == UnaryOp.Atanh ? values[i] :
                    (T.Op == UnaryOp.Acosh ? 1 : 0) + values[i] * (i < 16 ? 1 : 8);
            if (UseWide)
                Run<T>(src, dst, values.Length);
            else if (RunFour<T>(src, dst, values.Length) != values.Length)
                return false;
            for (int i = 0; i < values.Length; i++)
                if (dst[i] != Scalar(src[i], T.Op)) return false;
            return true;
        }
    }

    internal static bool TryApply(double* src, double* dst, long n, UnaryOp op, bool first = true)
    {
        if (!UseWide)
        {
            long done = op switch
            {
                UnaryOp.Asinh => RunFour<Sinh>(src, dst, n),
                UnaryOp.Acosh => RunFour<Cosh>(src, dst, n),
                UnaryOp.Atanh => RunFour<Tanh>(src, dst, n),
                _ => 0
            };
            // Rejecting a later tile would restart the entire array. Finish
            // short tails and later scalar tiles on their current destination.
            if (done == 0 && first && n >= 4) return false;
            for (long i = done; i < n; i++) dst[i] = Scalar(src[i], op);
            return true;
        }
        if (n >= V.Count)
        {
            var x = Vector512.Load(src);
            var invalid = op switch
            {
                UnaryOp.Acosh => Vector512.LessThan(x, D(1)),
                UnaryOp.Atanh => Vector512.GreaterThanOrEqual(Vector512.Abs(x), D(1)),
                _ => Vector512.GreaterThan(Vector512.Abs(x), D(268435455))
            };
            // A cluster near zero or a pole would repair nearly every
            // lane. Extend the probe to the next three vectors when
            // available, including the end of a strided tile.
            if (op != UnaryOp.Acosh) invalid |= Vector512.LessThan(Vector512.Abs(x), D(1.9073486328125e-6));
            int rejected = BitOperations.PopCount(invalid.ExtractMostSignificantBits());
            if (rejected > 2) return false;
            if (n >= 32 && rejected != 0)
            {
                for (int i = 8; i < 32; i += 8)
                {
                    var a = Vector512.Load(src + i);
                    var abs = Vector512.Abs(a);
                    var miss = op == UnaryOp.Acosh ? Vector512.LessThan(a, D(1)) :
                        Vector512.LessThan(abs, D(1.9073486328125e-6)) |
                        Vector512.GreaterThanOrEqual(abs, D(op == UnaryOp.Atanh ? 1 : 268435456));
                    rejected += BitOperations.PopCount(miss.ExtractMostSignificantBits());
                }
                if (rejected > 8) return false;
            }
        }
        switch (op)
        {
            case UnaryOp.Asinh: Run<Sinh>(src, dst, n); break;
            case UnaryOp.Acosh: Run<Cosh>(src, dst, n); break;
            case UnaryOp.Atanh: Run<Tanh>(src, dst, n); break;
            default: return false;
        }
        return true;
    }

    private static double Scalar(double x, UnaryOp op) => op switch
    {
        UnaryOp.Asinh => Math.Asinh(x),
        UnaryOp.Acosh => Math.Acosh(x),
        _ => Math.Atanh(x)
    };

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair(double* src, double* dst, uint mask, UnaryOp op)
    {
        for (; mask != 0; mask &= mask - 1)
        {
            int j = BitOperations.TrailingZeroCount(mask);
            dst[j] = Scalar(src[j], op);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double x) => Vector512.Create(x);

    // The coefficients approximate (log(1+w) - 2s) / s, s = w/(2+w).
    // Preserve the scalar grouping, including the unfused final correction.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V LogOne(V x, out V small)
    {
        var u = D(1) + x;
        var plain = Vector512.LessThan(x, D(0.4142136573791504));
        var correction = Vector512.ConditionalSelect(Vector512.LessThan(x, D(1)), x - (u - D(1)), D(1) - (u - x));
        var shift = (u.AsInt64() - Vector512.Create(0x3fe6a09e00000000L)) >> 52;
        var w = Vector512.ConditionalSelect(plain, x, (u.AsInt64() - (shift << 52)).AsDouble() - D(1));
        var k = ~plain & Vector512.ConvertToDouble(shift);
        var c = ~plain & (correction / u);
        small = Vector512.LessThan(Vector512.Abs(w), D(1.9073486328125e-6));
        var h = D(0.5) * w * w;
        var s = w / (D(2) + w);
        var t = s * s;
        var t2 = t * t;
        var t4 = t2 * t2;
        var p2 = FusedMultiplyAdd(t, D(2.857142874366239149e-01), D(3.999999999940941908e-01));
        var p3 = FusedMultiplyAdd(t, D(1.818357216161805012e-01), D(2.222219843214978396e-01));
        var p4 = FusedMultiplyAdd(t, D(1.479819860511658591e-01), D(1.531383769920937332e-01));
        var p = FusedMultiplyAdd(t, D(6.666666666666735130e-01), t2 * p2);
        p = FusedMultiplyAdd(t2 * t4, p4, FusedMultiplyAdd(t4, p3, p));
        var hi = k * D(6.93147180369123816490e-01);
        var lo = k * D(1.90821492927058770002e-10) + c;
        return hi - ((h - (s * (h + p) + lo)) - w);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run<T>(double* src, double* dst, long n) where T : struct, IOperation
    {
        bool tanh = T.Op == UnaryOp.Atanh;
        bool cosh = T.Op == UnaryOp.Acosh;
        long i = 0;
        fixed (double* inv = NaturalInverse, center = NaturalCenter)
        {
            for (; i <= n - V.Count; i += V.Count)
            {
                var x = Vector512.Load(src + i);
                var a = cosh ? x : Vector512.Abs(x);
                var bad = Vector512.GreaterThanOrEqual(a.AsUInt64(),
                    Vector512.Create(tanh ? 0x3ff0000000000000UL : 0x41b0000000000000UL)).AsDouble();
                if (cosh)
                {
                    // Some libraries use the full significand at this branch.
                    bad |= Vector512.LessThan(x, D(1)) |
                        Vector512.Equals(x.AsInt64() >> 32, Vector512.Create(0x40000000L)).AsDouble();
                }
                a = Vector512.ConditionalSelect(bad, D(cosh ? 1.5 : 0.25), a);
                V y;
                if (tanh)
                {
                    var twice = a + a;
                    var lower = Vector512.LessThan(a, D(0.5));
                    var ratio = Vector512.ConditionalSelect(lower, twice * a, twice) / (D(1) - a);
                    y = D(0.5) * LogOne((lower & twice) + ratio, out var small);
                    bad |= small;
                }
                else
                {
                    // The scalar test compares the high word against 2.0.
                    var upper = Vector512.GreaterThan(a.AsInt64(), Vector512.Create(0x40000000ffffffffL)).AsDouble();
                    var square = a * a;
                    var g = a - D(1);
                    var delta = cosh ? Vector512.ConditionalSelect(upper, square - D(1), (g + g) + g * g) : square + D(1);
                    var root = Vector512.Sqrt(delta);
                    V low;
                    V high;
                    if (cosh)
                    {
                        low = g + root;
                        high = a + a - D(1) / (root + a);
                    }
                    else
                    {
                        var ratio = Vector512.ConditionalSelect(upper, D(1), square) /
                            (root + Vector512.ConditionalSelect(upper, a, D(1)));
                        low = a + ratio;
                        high = (a + a) + ratio;
                    }
                    if (upper == V.Zero)
                    {
                        y = LogOne(low, out var small);
                        bad |= small;
                    }
                    else
                    {
                        y = DoubleLogarithm.Natural8(high.AsInt64(), inv, center);
                        if (upper.AsInt64() != Vector512.Create(-1L))
                        {
                            var other = LogOne(low, out var small);
                            y = Vector512.ConditionalSelect(upper, y, other);
                            bad |= ~upper & small;
                        }
                    }
                }
                if (!cosh) y |= x & D(-0.0);
                y.Store(dst + i);
                if (bad != V.Zero) Repair(src + i, dst + i, (uint)bad.ExtractMostSignificantBits(), T.Op);
            }
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], T.Op);
    }
}
