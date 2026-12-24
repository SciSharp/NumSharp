using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

/// <summary>Four-lane binary64 exp, expm1 and log on a disjoint input and output.</summary>
internal static unsafe partial class DoubleExpLogFour
{
    private static bool Compatible => OperatingSystem.IsWindows()
        ? Avx2.IsSupported && Fma.IsSupported && RuntimeInformation.RuntimeIdentifier == "win-x64"
        : Avx.IsSupported && !Fma.IsSupported && RuntimeInformation.RuntimeIdentifier == "linux-x64";

    // exp(-656) leaves over 70 exponent bits above the normal minimum.
    // Even a half-ULP correction stays normal. Closer to underflow the
    // unfused multiply can lose bits before the final addition.
    internal const double ExpLimit = 656;

    internal static bool SupportsExp => Compatible && Host.Exp;
    internal static bool SupportsLog => Compatible && Host.Log;

    // Different CRTs can round the same polynomial differently. Retain the
    // established fallback unless this host agrees on the diagnostic inputs.
    private static class Host
    {
        internal static readonly bool Exp = Compatible && Check(false);
        internal static readonly bool Log = Compatible && Check(true);

        private static bool Check(bool log)
        {
            ReadOnlySpan<double> x = log
                ? [.6875, .945, 1.015625, 1.2189842053777464, 1.9971681986922252, 5.8542581055566005,
                    9.129769800291289, 29.73200742934458, 30.289585207258156, 50.289585207258156,
                    61.29352320371826, 73.76081883942747, 98.28809767276427, .125, 1024, 129.2123]
                : [4.521515012961586, 7.600753878988677, 208.396324399052, -205.39629675819097,
                    493.58203125000006, 119.05078125000004, -381.4257812500002, -155.70703125000009,
                    6.292837139355409, -1.4901161193847656e-8, -1.75, 10, -256, .125, 3.14159, .49999999999999994];
            double* y = stackalloc double[x.Length];
            fixed (double* p = x)
            {
                if (log) Run<NaturalLog>(p, y, x.Length);
                else Run<NaturalExp>(p, y, x.Length);
                for (int i = 0; i < x.Length; ++i)
                    if (y[i] != (log ? Math.Log(x[i]) : Math.Exp(x[i]))) return false;
            }
            return true;
        }
    }

    private readonly struct NaturalExp { }
    private readonly struct MinusOne { }
    private readonly struct NaturalLog { }

    internal static void Exp(double* src, double* dst, long n) => Run<NaturalExp>(src, dst, n);
    internal static void Expm1(double* src, double* dst, long n) => Run<MinusOne>(src, dst, n);
    internal static void Log(double* src, double* dst, long n) => Run<NaturalLog>(src, dst, n);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double x) => Vector256.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Abs(V x) => AndNot(D(-0.0), x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Select(V test, V yes, V no) => BlendVariable(no, yes, test);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Scalar<T>(double x) where T : struct =>
        typeof(T) == typeof(BinaryLog) ? Math.Log2(x) :
        typeof(T) == typeof(CommonLog) ? Math.Log10(x) :
        typeof(T) == typeof(OnePlus) ? NDLog1pExpm1Math.Log1p(x) :
        typeof(T) == typeof(BinaryExp) ? Math.Pow(2, x) :
        typeof(T) == typeof(NaturalLog) ? Math.Log(x) :
        typeof(T) == typeof(MinusOne) ? NDLog1pExpm1Math.Expm1(x) : Math.Exp(x);

    // Match the three in-band reductions of NDLog1pExpm1Math.Expm1Sun.
    // Keep the steps separately rounded, including on FMA hardware.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Band(V a)
    {
        var tiny = CompareLessThan(Abs(a), D(5.551115123125783e-17));
        var shift = CompareGreaterThanOrEqual(Abs(a), D(.3465735912322998046875));
        var sign = And(a, D(-0.0));
        var hi = Subtract(AndNot(tiny, a), And(shift, Or(D(6.93147180369123816490e-01), sign)));
        var lo = And(shift, Or(D(1.90821492927058770002e-10), sign));
        var x = Subtract(hi, lo);
        var c = Subtract(Subtract(hi, x), lo);
        var half = Multiply(x, D(.5));
        var h = Multiply(x, half);
        var p = Add(D(4.00821782732936239552e-06), Multiply(h, D(-2.01099218183624371326e-07)));
        p = Add(D(-7.93650757867487942473e-05), Multiply(h, p));
        p = Add(D(1.58730158725481460165e-03), Multiply(h, p));
        p = Add(D(-3.33333333333331316428e-02), Multiply(h, p));
        p = Add(D(1), Multiply(h, p));
        var t = Subtract(D(3), Multiply(p, half));
        var e = Multiply(h, Divide(Subtract(p, t), Subtract(D(6), Multiply(x, t))));
        var direct = Select(tiny, a, Subtract(x, Subtract(Multiply(x, e), h)));
        if (MoveMask(shift) == 0) return direct;
        e = Subtract(Subtract(Multiply(x, Subtract(e, c)), c), h);
        var positive = Multiply(D(-2), Subtract(e, Add(x, D(.5))));
        var negative = Subtract(Multiply(D(.5), Subtract(x, e)), D(.5));
        return Select(shift, Select(a, negative, positive), direct);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Calculate<T>(V x, out V valid) where T : struct
    {
        if (typeof(T) == typeof(BinaryExp)) return PowerOfTwo(x, out valid);
        if (typeof(T) == typeof(BinaryLog) || typeof(T) == typeof(CommonLog) || typeof(T) == typeof(OnePlus))
            return BasedLog<T>(x, out valid);
        if (typeof(T) == typeof(NaturalLog))
        {
            valid = And(CompareGreaterThanOrEqual(x, D(2.2250738585072014e-308)), CompareLessThan(x, D(double.PositiveInfinity)));
            var a = Select(valid, x, D(2));
            var distance = Abs(Subtract(a, D(1)));
            if (!OperatingSystem.IsWindows())
            {
                // The AVX table covers the general case. glibc uses a
                // separate approximation close to one.
                valid = And(valid, CompareGreaterThanOrEqual(distance, D(.066)));
                return LinuxLog(a);
            }
            var near = CompareLessThan(distance, D(.0625));
            int mask = MoveMask(near);
            if (mask == 0) return WindowsLog<NaturalLog>(a, out _);
            V local = WindowsNearOne(Select(near, a, D(1)));
            return mask == 15 ? local : Select(near, local, WindowsLog<NaturalLog>(a, out _));
        }

        var abs = Abs(x);
        valid = CompareLessThan(abs, D(ExpLimit));
        if (typeof(T) == typeof(MinusOne))
        {
            var band = NDLog1pExpm1Math.UseWindowsUcrt
                ? And(CompareGreaterThan(x, D(NDLog1pExpm1Math.Expm1BandLow)), CompareLessThan(x, D(NDLog1pExpm1Math.Expm1BandHigh)))
                : And(CompareGreaterThanOrEqual(x, D(NDLog1pExpm1Math.Expm1BandLow)), CompareLessThanOrEqual(x, D(NDLog1pExpm1Math.Expm1BandHigh)));
            if (MoveMask(band) == 15)
                return NDLog1pExpm1Math.UseWindowsUcrt ? NDLog1pExpm1Math.WindowsBand(x) : Band(x);
            valid = AndNot(band, valid);
        }
        // Keep subnormals and exceptional values out of the reduction.
        V reduced = AndNot(CompareLessThan(abs, D(5.551115123125783e-17)), And(valid, x));
        V exp = OperatingSystem.IsWindows() ? WindowsExp(reduced) : DoubleHyperbolic.ExpAvx(reduced);
        return typeof(T) == typeof(MinusOne) ? Subtract(exp, D(1)) : exp;
    }

    // Keep sparse exceptions out of the AVX loop. On AVX-only CPUs
    // alternating between vector code and scalar libm can dominate the
    // calculation. Defer repairs for up to one page of output at a time.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run<T>(double* src, double* dst, long n) where T : struct
    {
        const int block = 512;
        uint* masks = stackalloc uint[block / 32];
        long i = 0;
        while (i <= n - 4)
        {
            int count = (int)Math.Min(block, n - i) & ~3;
            uint pending = 0;
            for (int start = 0; start < count; start += 32)
            {
                uint retry = 0;
                int end = Math.Min(start + 32, count);
                for (int j = start; j < end; j += 4)
                {
                    var result = Calculate<T>(LoadVector256(src + i + j), out var valid);
                    Store(dst + i + j, result);
                    retry |= (uint)(15 ^ MoveMask(valid)) << (j - start);
                }
                masks[start / 32] = retry;
                pending |= retry;
            }
            if (pending != 0) Repair<T>(src + i, dst + i, count, masks);
            i += count;
        }
        for (; i < n; ++i) dst[i] = Scalar<T>(src[i]);
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void Repair<T>(double* src, double* dst, int n, uint* masks) where T : struct
    {
        for (int i = 0; i < n; i += 32)
        {
            for (uint retry = masks[i / 32]; retry != 0; retry &= retry - 1)
            {
                int at = i + BitOperations.TrailingZeroCount(retry);
                dst[at] = Scalar<T>(src[at]);
            }
        }
    }
}
