using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>Compute sinh and cosh in double precision, rounding once to float.</summary>
internal static unsafe class SingleHyperbolic
{
    internal static bool Supported => Avx2.IsSupported && Fma.IsSupported && Host.Matches;

    private static class Host
    {
        internal static readonly bool Matches;

        static Host()
        {
            if (RuntimeInformation.RuntimeIdentifier is not ("linux-x64" or "win-x64")) return;
            // Older scalar libraries round intermediate expm1 results to
            // float. Probe both sides of close single-precision roundings.
            ReadOnlySpan<float> probes =
            [
                0.76807785f, 0.27304873f, 0.48698664f, 0.21690823f,
                0.9442396f, 0.5408122f, 0.23191488f, 0.625f, 0.875f, 1f
            ];
            foreach (float x in probes)
                if (MathF.Sinh(x) != (float)Math.Sinh(x) || MathF.Cosh(x) != (float)Math.Cosh(x))
                    return;
            Matches = true;
        }
    }

    // For |x| <= 1 the omitted terms start at 1/18! (cosh) or
    // |x|^19/19! (sinh). Group the series in powers of x^4 for
    // independent FMAs. A normal float keeps 24 of the 53 bits.
    // Recheck the 32 double ulps on either side of a float midpoint
    // with the host scalar operation. Subnormal float inputs round
    // directly to x or 1. Multiplying by x preserves the sign of zero.
    private const long Halfway = 1L << 28;
    private const long Mask = (Halfway << 1) - 1;
    private const long Margin = 32;

    // Specialize the wide loop so its constants and the choice of
    // the even or odd final term are determined when the JIT runs.
    private readonly struct Even { }
    private readonly struct Odd { }

    internal static long Prefix(float* src, float* dst, long n, bool cosh)
    {
        if (!Avx512F.IsSupported) return Four(src, dst, n, cosh);
        return cosh ? Eight<Even>(src, dst, n) : Eight<Odd>(src, dst, n);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Eight<T>(float* src, float* dst, long n) where T : struct
    {
        bool cosh = typeof(T) == typeof(Even);
        var c1 = Vector512.Create(cosh ? 0.5 : 1.0 / 6);
        var c2 = Vector512.Create(cosh ? 1.0 / 24 : 1.0 / 120);
        var c3 = Vector512.Create(cosh ? 1.0 / 720 : 1.0 / 5040);
        var c4 = Vector512.Create(cosh ? 1.0 / 40320 : 1.0 / 362880);
        var c5 = Vector512.Create(cosh ? 1.0 / 3628800 : 1.0 / 39916800);
        var c6 = Vector512.Create(cosh ? 1.0 / 479001600 : 1.0 / 6227020800);
        var c7 = Vector512.Create(cosh ? 1.0 / 87178291200 : 1.0 / 1307674368000);
        var c8 = Vector512.Create(cosh ? 1.0 / 20922789888000 : 1.0 / 355687428096000);
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var input = Vector256.Load(src + i);
            var magnitude = Vector256.Abs(input).AsInt32();
            if (Vector256.GreaterThanAny(magnitude, Vector256.Create(0x3f800000))) break;
            if (Vector256.LessThanAll(magnitude, Vector256.Create(0x39800000))) // |x| < 2^-12
            {
                (cosh ? Vector256.Create(1f) : input).Store(dst + i);
                continue;
            }
            var x = Avx512F.ConvertToVector512Double(input);
            var t = x * x;
            var a = Avx512F.FusedMultiplyAdd(t, c8, c7);
            var b = Avx512F.FusedMultiplyAdd(t, c6, c5);
            var c = Avx512F.FusedMultiplyAdd(t, c4, c3);
            var d = Avx512F.FusedMultiplyAdd(t, c2, c1);
            var t2 = t * t;
            var p = Avx512F.FusedMultiplyAdd(t2 * t2, Avx512F.FusedMultiplyAdd(t2, a, b),
                Avx512F.FusedMultiplyAdd(t2, c, d));
            p = cosh ? Avx512F.FusedMultiplyAdd(t, p, Vector512.Create(1.0))
                     : Avx512F.FusedMultiplyAdd(t * x, p, x);
            var bits = (p.AsInt64() + Vector512.Create(Margin - Halfway)) & Vector512.Create(Mask);
            Avx512F.ConvertToVector256Single(p).Store(dst + i);
            uint uncertain = (uint)Vector512.LessThan(bits, Vector512.Create(2 * Margin + 1)).ExtractMostSignificantBits();
            if (uncertain != 0) Repair(src + i, dst + i, uncertain, cosh);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Four(float* src, float* dst, long n, bool cosh)
    {
        var c1 = Vector256.Create(cosh ? 0.5 : 1.0 / 6);
        var c2 = Vector256.Create(cosh ? 1.0 / 24 : 1.0 / 120);
        var c3 = Vector256.Create(cosh ? 1.0 / 720 : 1.0 / 5040);
        var c4 = Vector256.Create(cosh ? 1.0 / 40320 : 1.0 / 362880);
        var c5 = Vector256.Create(cosh ? 1.0 / 3628800 : 1.0 / 39916800);
        var c6 = Vector256.Create(cosh ? 1.0 / 479001600 : 1.0 / 6227020800);
        var c7 = Vector256.Create(cosh ? 1.0 / 87178291200 : 1.0 / 1307674368000);
        var c8 = Vector256.Create(cosh ? 1.0 / 20922789888000 : 1.0 / 355687428096000);
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var input = Vector128.Load(src + i);
            var magnitude = Vector128.Abs(input).AsInt32();
            if (Vector128.GreaterThanAny(magnitude, Vector128.Create(0x3f800000))) break;
            if (Vector128.LessThanAll(magnitude, Vector128.Create(0x39800000))) // |x| < 2^-12
            {
                (cosh ? Vector128.Create(1f) : input).Store(dst + i);
                continue;
            }
            var x = Avx.ConvertToVector256Double(input);
            var t = x * x;
            var a = Fma.MultiplyAdd(t, c8, c7);
            var b = Fma.MultiplyAdd(t, c6, c5);
            var c = Fma.MultiplyAdd(t, c4, c3);
            var d = Fma.MultiplyAdd(t, c2, c1);
            var t2 = t * t;
            var p = Fma.MultiplyAdd(t2 * t2, Fma.MultiplyAdd(t2, a, b),
                Fma.MultiplyAdd(t2, c, d));
            p = cosh ? Fma.MultiplyAdd(t, p, Vector256.Create(1.0))
                     : Fma.MultiplyAdd(t * x, p, x);
            var bits = (p.AsInt64() + Vector256.Create(Margin - Halfway)) & Vector256.Create(Mask);
            Avx.ConvertToVector128Single(p).Store(dst + i);
            uint uncertain = (uint)Vector256.LessThan(bits, Vector256.Create(2 * Margin + 1)).ExtractMostSignificantBits();
            if (uncertain != 0) Repair(src + i, dst + i, uncertain, cosh);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair(float* src, float* dst, uint uncertain, bool cosh)
    {
        for (; uncertain != 0; uncertain &= uncertain - 1)
        {
            int i = BitOperations.TrailingZeroCount(uncertain);
            dst[i] = cosh ? MathF.Cosh(src[i]) : MathF.Sinh(src[i]);
        }
    }
}
