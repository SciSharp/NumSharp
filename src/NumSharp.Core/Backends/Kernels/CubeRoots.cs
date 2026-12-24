using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Real cube roots on x64 hosts with matching scalar rounding. Decompose the
/// argument into a signed scale and a mantissa in [0.5, 1), then refine a
/// polynomial seed with one Halley step. No input or output aliases here.
/// </summary>
internal static unsafe class CubeRoots
{
    internal static bool Supported(NPTypeCode type)
        => Avx.IsSupported && (type == NPTypeCode.Double ? Host.Double : type == NPTypeCode.Single && Host.Single);

    private static class Host
    {
        internal static readonly bool Double, Single;

        static Host()
        {
            if (RuntimeInformation.RuntimeIdentifier != "linux-x64") return;
            // cbrtf has changed across libm releases. Test each precision
            // separately, including signed exponents with all remainders.
            double* a = stackalloc double[128];
            double* b = stackalloc double[128];
            float* c = stackalloc float[128];
            float* d = stackalloc float[128];
            for (int i = 0; i < 128; ++i)
            {
                a[i] = Math.ScaleB((i % 2 == 0 ? 1 : -1) * (1 + (i * 37 % 131) / 131.0), i - 64);
                c[i] = (float)a[i];
            }
            a[0] = double.Epsilon;
            a[1] = -BitConverter.Int64BitsToDouble(0x000fffffffffffff);
            a[2] = BitConverter.Int64BitsToDouble(0x0004000000000001);
            Run(a, b, 128);
            Run(c, d, 128);
            Double = Single = true;
            for (int i = 0; i < 128; ++i)
            {
                if (b[i] != Math.Cbrt(a[i])) Double = false;
                if (d[i] != MathF.Cbrt(c[i])) Single = false;
            }
        }
    }

    // Combine exponent adjustment with the two fractional powers of two.
    // The power-of-two shift is exact for every normal input. A negative
    // remainder uses the reciprocal of the rounded positive factor.
    private static class ScaleTable
    {
        internal static readonly double[] Values = CreateScales();
    }

    private static double[] CreateScales()
    {
        const double two = 1.2599210498948732, four = 1.5874010519681996;
        var scales = new double[2048];
        for (int index = 1; index < 2047; index++)
        {
            int e = index - 1022;
            double fraction = (e % 3) switch
            {
                -2 => 1 / four, -1 => 1 / two, 1 => two, 2 => four, _ => 1
            };
            scales[index] = Math.ScaleB(fraction, e / 3);
        }
        return scales;
    }

    // Degree-six seed coefficients and arithmetic order for the double
    // glibc model (sysdeps/ieee754/dbl-64/s_cbrt.c). Keep multiplication
    // separate from addition. The binary32 path widens first and rounds once.
    private const double C0 = 0.35489576504391984, C1 = 1.508191937815849,
                         C2 = -2.114994941673713, C3 = 2.4469312256353444,
                         C4 = -1.8346927748361308, C5 = 0.7849323449766392,
                         C6 = -0.14526389938548637;
    private const ulong Fraction = 0x000fffffffffffffUL;
    private const ulong Center = 1022UL << 52;

    // A float midpoint has discarded bits 1000...0. Keep a wide margin for
    // the double approximation and ask the scalar library for ambiguous lanes.
    private const ulong Lost = (1UL << 29) - 1;
    private const ulong Midpoint = 1UL << 28;
    private const ulong Margin = 4096;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run<T>(T* src, T* dst, long n) where T : unmanaged
    {
        long i = 0;
        fixed (double* scales = ScaleTable.Values)
        {
            if (typeof(T) == typeof(float) && !Avx2.IsSupported)
            {
                FloatTranscendentals.Cbrt((float*)src, (float*)dst, n, scales + (1023 - 127));
                return;
            }
            if (Avx512F.IsSupported)
            {
                for (; i <= n - 8; i += 8)
                {
                    var x = typeof(T) == typeof(double) ? Vector512.Load((double*)src + i)
                        : Avx512F.ConvertToVector512Double(Vector256.Load((float*)src + i));
                    var e = (Vector512.Abs(x).AsUInt64() >> 52).AsInt64();
                    if (Vector512.GreaterThanAny((e - Vector512.Create(1L)).AsUInt64(), Vector512.Create(2045UL)))
                    {
                        Repair(src + i, dst + i, 8);
                        continue;
                    }
                    var scale = Vector512.Create(Avx2.GatherVector256(scales, e.GetLower(), 8),
                                                 Avx2.GatherVector256(scales, e.GetUpper(), 8));
                    var m = ((x.AsUInt64() & Vector512.Create(Fraction)) | Vector512.Create(Center)).AsDouble();
                    var seed = Vector512.Create(C6) * m + Vector512.Create(C5);
                    seed = seed * m + Vector512.Create(C4);
                    seed = seed * m + Vector512.Create(C3);
                    seed = seed * m + Vector512.Create(C2);
                    seed = seed * m + Vector512.Create(C1);
                    seed = seed * m + Vector512.Create(C0);
                    var cube = seed * seed * seed;
                    var y = seed * (cube + (m + m)) / ((cube + cube) + m) * scale;
                    y |= x & Vector512.Create(-0.0);
                    if (typeof(T) == typeof(double))
                        y.Store((double*)dst + i);
                    else
                    {
                        var distance = (y.AsUInt64() & Vector512.Create(Lost)) - Vector512.Create(Midpoint - Margin);
                        if (Vector512.LessThanOrEqualAny(distance, Vector512.Create(2 * Margin)))
                            Repair(src + i, dst + i, 8);
                        else
                            Avx512F.ConvertToVector256Single(y).Store((float*)dst + i);
                    }
                }
            }
            for (; i <= n - 4; i += 4)
            {
                var x = typeof(T) == typeof(double) ? Vector256.Load((double*)src + i)
                    : Avx.ConvertToVector256Double(Vector128.Load((float*)src + i));
                var e = (Vector256.Abs(x).AsUInt64() >> 52).AsInt64();
                if (Vector256.GreaterThanAny((e - Vector256.Create(1L)).AsUInt64(), Vector256.Create(2045UL)))
                {
                    Repair(src + i, dst + i, 4);
                    continue;
                }
                // AVX has four double lanes even without AVX2 gathers.
                var scale = Avx2.IsSupported
                    ? Avx2.GatherVector256(scales, e, 8)
                    : Vector256.Create(scales[e.GetElement(0)], scales[e.GetElement(1)],
                                       scales[e.GetElement(2)], scales[e.GetElement(3)]);
                var m = ((x.AsUInt64() & Vector256.Create(Fraction)) | Vector256.Create(Center)).AsDouble();
                var seed = Vector256.Create(C6) * m + Vector256.Create(C5);
                seed = seed * m + Vector256.Create(C4);
                seed = seed * m + Vector256.Create(C3);
                seed = seed * m + Vector256.Create(C2);
                seed = seed * m + Vector256.Create(C1);
                seed = seed * m + Vector256.Create(C0);
                var cube = seed * seed * seed;
                var y = seed * (cube + (m + m)) / ((cube + cube) + m) * scale;
                y |= x & Vector256.Create(-0.0);
                if (typeof(T) == typeof(double))
                    y.Store((double*)dst + i);
                else
                {
                    var distance = (y.AsUInt64() & Vector256.Create(Lost)) - Vector256.Create(Midpoint - Margin);
                    Avx.ConvertToVector128Single(y).Store((float*)dst + i);
                    uint retry = Vector256.LessThanOrEqual(distance, Vector256.Create(2 * Margin)).ExtractMostSignificantBits();
                    while (retry != 0)
                    {
                        int lane = System.Numerics.BitOperations.TrailingZeroCount(retry);
                        ((float*)dst)[i + lane] = MathF.Cbrt(((float*)src)[i + lane]);
                        retry &= retry - 1;
                    }
                }
            }
        }
        if (i < n) Repair(src + i, dst + i, (int)(n - i));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair<T>(T* src, T* dst, int count) where T : unmanaged
    {
        if (typeof(T) == typeof(double))
            for (int j = 0; j < count; j++) ((double*)dst)[j] = ScalarDouble(((double*)src)[j]);
        else
            for (int j = 0; j < count; j++) ((float*)dst)[j] = MathF.Cbrt(((float*)src)[j]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ScalarDouble(double x)
    {
        ulong magnitude = BitConverter.DoubleToUInt64Bits(x) & 0x7fffffffffffffffUL;
        if (magnitude == 0 || magnitude >= 0x7ff0000000000000UL)
            return x + x; // Preserve signed zero and infinity, quiet a signaling NaN.
        if (magnitude > Fraction)
            return Math.Cbrt(x);

        // Scale subnormals by 2^1020 using only normal arithmetic. The
        // difference is exact and gives the fraction in units of 2^-52.
        // The exponent stays negative and its remainder modulo 3 is
        // unchanged, so the host selects the same rounded scale factor.
        double fraction = BitConverter.UInt64BitsToDouble(magnitude | 0x3ff0000000000000UL) - 1.0;
        double root = Math.Cbrt(Math.CopySign(fraction * 0.25, x));
        return root * BitConverter.Int64BitsToDouble((1023L - 340) << 52);
    }
}
