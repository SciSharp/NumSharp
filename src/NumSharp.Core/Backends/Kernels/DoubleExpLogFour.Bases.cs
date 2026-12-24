using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class DoubleExpLogFour
{
    private readonly struct BinaryExp { }
    private readonly struct BinaryLog { }
    private readonly struct CommonLog { }
    private readonly struct OnePlus { }

    internal static bool SupportsExp2 => Compatible && BaseHost.Exp2;

    internal static bool SupportsLogarithm(UnaryOp op) => Compatible && op switch
    {
        UnaryOp.Log => SupportsLog,
        UnaryOp.Log1p => SupportsLog,
        UnaryOp.Log2 => BaseHost.Log2,
        UnaryOp.Log10 => BaseHost.Log10,
        _ => false
    };

    // Probe each operation separately. In particular, a compatible log
    // does not imply a compatible log2 or power-of-two reduction.
    private static class BaseHost
    {
        internal static readonly bool Exp2 = Check<BinaryExp>();
        internal static readonly bool Log2 = Check<BinaryLog>();
        internal static readonly bool Log10 = Check<CommonLog>();

        private static bool Check<T>() where T : struct
        {
            ReadOnlySpan<double> inputs = typeof(T) == typeof(BinaryExp)
                ? [7.7455318755216584, 2.5223067042056035, 7.748070213826406, .8171283643772492,
                    1.837949092424451, 2.005, .433594, .96875, -1.75, -10.42, -124.125, 110.25,
                    -327.77, 155.8925, 409.5555555, -679.125]
                : [1.0844338103590692, 1.071301031890931, 7.985422273625351, 73.07584016587391,
                    84.51766619995128, 12.224956303474007, .6875, 1.2189842053777464, 1.9971681986922252,
                    5.8542581055566005, 9.129769800291289, 29.73200742934458, .1145, .349, .445, 129.2123];
            double* dst = stackalloc double[inputs.Length];
            fixed (double* src = inputs)
            {
                Run<T>(src, dst, inputs.Length);
                for (int i = 0; i < inputs.Length; ++i)
                    if (dst[i] != Scalar<T>(src[i])) return false;
            }
            return true;
        }
    }

    internal static void Exp2(double* src, double* dst, long n) => Run<BinaryExp>(src, dst, n);
    internal static void Log2(double* src, double* dst, long n) => Run<BinaryLog>(src, dst, n);
    internal static void Log10(double* src, double* dst, long n) => Run<CommonLog>(src, dst, n);
    internal static void Log1p(double* src, double* dst, long n) => Run<OnePlus>(src, dst, n);

    // The existing binary64 exp2 loop evaluates Pow(2, x). Reproduce its
    // product x*log(2) in two parts before the exponential reduction.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V PowerOfTwo(V x, out V valid)
    {
        if (OperatingSystem.IsWindows())
            return WindowsPowerOfTwo(x, out valid);

        var a = Abs(x);
        valid = CompareLessThan(a, D(736));
        x = AndNot(CompareLessThan(a, D(5.551115123125783e-17)), And(valid, x));
        V hi = And(x, Vector256.Create(-1L << 27).AsDouble());
        V lo = Subtract(x, hi);
        V e = Multiply(hi, D(.6931471675634384));
        V residual = Multiply(lo, D(.6931471675634384));
        return DoubleHyperbolic.ExpAvx(e, Add(residual, Multiply(x, D(1.2996506893889889e-08))), true);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsPowerOfTwo(V x, out V valid)
    {
        // Reuse the 1/128 reduction and split powers from Exp2Four.
        // The low seven bits index the table. The higher bits rescale
        // the rounded sum exactly, including for negative exponents.
        valid = CompareLessThan(Abs(x), D(1021));
        x = And(valid, x);
        var shift = D(6755399441055744d);
        var z = F(x, D(128), shift);
        var k = z - shift;
        var bits = z.AsInt64();
        var index = bits & Vector256.Create(127L);
        V head, tail;
        fixed (double* powers = NDFloatMath.Exp2High, tails = NDFloatMath.Exp2Low)
        {
            head = Gather(powers, index);
            tail = Gather(tails, index);
        }
        var r = F(k, D(-1.0 / 128), x);
        var step = NDFloatMath.Exp2Step(r, tail, head);
        var sum = head + step;
        var error = Abs((sum - head) - step);
        // Recheck results within 1/32 ULP of a midpoint. The rounded
        // difference (sum - head) is exact by Sterbenz's lemma.
        const double limit = 15.0 / (1L << 57);
        var bound = Select(CompareLessThanOrEqual(sum, D(1)), D(limit / 2), D(limit));
        valid = And(valid, CompareLessThan(error, bound));
        return (sum.AsInt64() + ((bits & Vector256.Create(-128L)) << 45)).AsDouble();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V BasedLog<T>(V x, out V valid) where T : struct
    {
        bool plus = typeof(T) == typeof(OnePlus);
        bool common = typeof(T) == typeof(CommonLog);
        V u = plus ? Add(D(1), x) : x;
        valid = And(CompareGreaterThanOrEqual(u, D(2.2250738585072014e-308)), CompareLessThan(u, D(double.PositiveInfinity)));
        V a = Select(valid, u, D(2));
        V y;
        if (OperatingSystem.IsWindows())
        {
            var near = CompareLessThan(Abs(Subtract(a, D(1))), D(.0625));
            y = WindowsLog<T>(a, out var reliable);
            if (typeof(T) == typeof(BinaryLog)) valid = And(valid, reliable);
            if (plus)
            {
                if (MoveMask(near) != 0)
                    y = Select(near, WindowsNearOne(Select(near, a, D(1))), y);
            }
            else valid = AndNot(near, valid);
        }
        else
        {
            V decade = V.Zero;
            if (common)
            {
                // log10 uses a mantissa on the same side of one as x.
                var bits = a.AsInt64();
                var lower = CompareLessThan(a, D(1));
                decade = Subtract(Or((bits >>> 52).AsDouble(), D(4503599627370496d)),
                         Select(lower, D(4503599627371518d), D(4503599627371519d)));
                a = Or(And(a, Vector256.Create(0x000fffffffffffffL).AsDouble()), Select(lower, D(.5), D(1)));
            }
            valid = And(valid, CompareGreaterThanOrEqual(Abs(Subtract(a, D(1))), D(.066)));
            y = typeof(T) == typeof(BinaryLog) ? LinuxLog<BinaryLog>(a) : LinuxLog(a);
            if (common)
                return Add(Add(Multiply(y, D(.4342944819032518)), Multiply(decade, D(3.694239077158931e-13))),
                           Multiply(decade, D(.30102999566361177)));
        }
        if (!plus) return y;
        // Use the scalar Log1p correction, preserving signed zero and tiny inputs.
        V tiny = CompareEqual(a, D(1));
        valid = Or(tiny, valid);
        var correction = Divide(Subtract(Subtract(a, Vector256.Create(1d)), And(valid, x)), a);
        return BlendVariable(Subtract(y, correction), x, tiny);
    }
}
