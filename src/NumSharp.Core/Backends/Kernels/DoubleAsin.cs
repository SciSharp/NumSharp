using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Binary64 arcsin on a contiguous run with a disjoint, fresh output.
/// Resolve ambiguous roundings and exceptional inputs with the host scalar loop.
/// </summary>
internal static unsafe class DoubleAsin
{
    // The rounding test is specific to the scalar library. Detect a different
    // final addition or polynomial before using either host's error envelope.
    internal static bool Supported => (Avx2.IsSupported && Fma.IsSupported || DoubleAngleFour.UnfusedLinux) && Host.Matches;

    private static class Host
    {
        internal static readonly bool Matches;

        static Host()
        {
            bool windows = OperatingSystem.IsWindows();
            if (RuntimeInformation.RuntimeIdentifier is not ("linux-x64" or "win-x64")) return;
            Matches = Math.Asin(0.3359375) == (windows ? 0.3426003988559651 : 0.34260039885596516)
                   && Math.Asin(0.421875) == (windows ? 0.4355123710644338 : 0.43551237106443375)
                   && Math.Asin(0.5390625) == (windows ? 0.5693236433207793 : 0.5693236433207794)
                   && Math.Asin(0.765625) == (windows ? 0.8720123418271584 : 0.8720123418271585)
                   && Math.Asin(0.984375) == (windows ? 1.3937886405068656 : 1.3937886405068658);
        }
    }

    // Predictable scalar calls on a single interval can beat the vector
    // reduction. Probe one block without scanning the entire input.
    private static bool Mixed(double* src)
    {
        uint above = 0, outside = 0;
        for (int j = 0; j < 32; j += 4)
        {
            var a = Vector256.Abs(Vector256.Load(src + j));
            above |= Vector256.GreaterThanOrEqual(a, Vector256.Create(0.5)).ExtractMostSignificantBits() << j;
            outside |= Vector256.GreaterThanOrEqual(a, Vector256.Create(1.0)).ExtractMostSignificantBits() << j;
        }
        return BitOperations.PopCount(outside) < 8 && BitOperations.PopCount(above) is >= 4 and <= 28;
    }

    internal static bool TryApply(double* src, double* dst, long count, bool firstRun = true)
    {
        if (DoubleAngleFour.UnfusedLinux || DoubleAngleFour.WindowsArc)
            return DoubleAngleFour.Asin(src, dst, count, firstRun);

        long start = 0;
        if (firstRun)
        {
            if (count < 32 || !Mixed(src)) return false;
            // Decide whether to use the vector loop before executing any
            // AVX-512 arithmetic. A rejected wide probe can slow the entire
            // scalar pass on processors that change frequency for AVX-512.
            uint uncertain = Block256(src, dst);
            if (BitOperations.PopCount(uncertain) >= 24) return false;
            Repair(src, dst, uncertain);
            start = 32;
        }

        ApplyRemaining(src, dst, start, count);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Block256(double* src, double* dst)
    {
        uint mask = 0;
        for (int j = 0; j < 32; j += 4)
            mask |= Four(src + j, dst + j) << j;
        return mask;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Repair(double* src, double* dst, uint uncertain)
    {
        while (uncertain != 0)
        {
            int at = BitOperations.TrailingZeroCount(uncertain);
            dst[at] = Math.Asin(src[at]);
            uncertain &= uncertain - 1;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ApplyRemaining(double* src, double* dst, long i, long count)
    {
        for (; i <= count - 32; i += 32)
        {
            uint uncertain = 0;
            if (Avx512F.IsSupported && OperatingSystem.IsLinux())
            {
                for (int j = 0; j < 32; j += 8)
                    uncertain |= Eight(src + i + j, dst + i + j, cosine: false) << j;
            }
            else
            {
                uncertain = Block256(src + i, dst + i);
            }

            // Include this whole block in the scalar suffix when most
            // lanes need another pass. Earlier blocks are already complete.
            if (BitOperations.PopCount(uncertain) >= 24) break;
            Repair(src + i, dst + i, uncertain);
        }
        for (; i < count; i++)
            dst[i] = Math.Asin(src[i]);
    }

    // At 100 decimal digits, approximate (asin(sqrt(z))/sqrt(z) - 1 - z/6) / z²
    // by mpmath.chebyfit(f, [0, 1/4], 15). Group powers modulo four to expose
    // independent FMA chains. Both widths use the same coefficients.
    internal const double C14 = 0.02824660836720429, C13 = -0.022243621693316944,
        C12 = 0.020666472224874055, C11 = 0.00014109362027965564, C10 = 0.007815758952697982,
        C9 = 0.007077542809105354, C8 = 0.008419092096337406, C7 = 0.009759102941212966,
        C6 = 0.011551954372560354, C5 = 0.013964837335412643, C4 = 0.01735276459743123,
        C3 = 0.022372159088063642, C2 = 0.030381944444468702, C1 = 0.04464285714285706, C0 = 0.075;
    private const double SixthLow = 9.25185853854297e-18;
    internal const double HalfPiLow = 6.123233995736766e-17;
    private const long ExponentMask = 0x7ff0000000000000L;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> D(double value) => Vector256.Create(value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> M(Vector256<double> a, Vector256<double> b, Vector256<double> c)
        => Fma.MultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Select(Vector256<double> mask, Vector256<double> yes, Vector256<double> no)
        => Avx.BlendVariable(no, yes, mask);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Four(double* src, double* dst)
    {
        var input = Vector256.Load(src);
        var a = Vector256.Abs(input);
        var high = Vector256.GreaterThanOrEqual(a, D(0.5));
        // asin(a) = pi/2 - 2 asin(sqrt((1-a)/2)) in the upper half.
        // Keep z itself for the polynomial rather than squaring the rounded root.
        var z = Select(high, (D(1) - a) * 0.5, a * a);
        var r = Select(high, Vector256.Sqrt(z), a);
        var dz = Fma.MultiplyAddNegated(r, r, z);
        var dr = dz / r;
        var t = Select(high, r * -2.0, r);
        var pi = high & D(Math.PI / 2);
        var b = pi + t;
        var u = z * t;
        var sixth = D(1.0 / 6);
        var v = u * sixth;
        var h = b + v;
        var e = ((b - h) + v) + (((pi - b) + t) + (high & D(HalfPiLow)));

        var z2 = z * z;
        var z4 = z2 * z2;
        var q0 = M(z4, M(z4, M(z4, D(C14), D(C10)), D(C6)), D(C2));
        var q1 = M(z4, M(z4, M(z4, D(C13), D(C9)), D(C5)), D(C1));
        var q2 = M(z4, M(z4, M(z4, D(C12), D(C8)), D(C4)), D(C0));
        var q3 = M(z4, M(z4, D(C11), D(C7)), D(C3));
        var q = z * M(z2, M(z, q3, q0), M(z, q1, q2));

        // Correct the root in the upper half, the rounded square in the lower.
        // Recover low terms before adding the small correction to h.
        var correction = Select(high, dr * M(z, sixth + q, D(1)), dz * (r * M(D(2), q, sixth)));
        var vError = Fma.MultiplySubtract(u, sixth, v) +
                     M(u, D(SixthLow), Fma.MultiplySubtract(z, t, u) * (sixth + q));
        var delta = M(u, q, (e + vError) - correction);
        var sum = h + delta;
        var rem = (h - sum) + delta;
        var binade = ((sum.AsInt64() - Vector256.Create(1L)) & Vector256.Create(ExponentMask)).AsDouble();
        Vector256<double> result, safe;
        if (OperatingSystem.IsWindows())
        {
            // UCRT's upper interval rounds the correction relative to pi/4.
            // Require both ends of the uncertainty interval to round alike.
            var shift = high & D(Math.PI / 4);
            var margin = M(Vector256.Abs(v), D(4.5 / (1L << 52)), binade * D(1.0 / (1L << 58)));
            var offset = sum - shift;
            var left = shift + (offset + (rem - margin));
            var right = shift + (offset + (rem + margin));
            result = left;
            safe = Vector256.Equals(left, right);
        }
        else
        {
            // glibc: reserve 1/32 ulp on both sides of each midpoint.
            // The binade above uses the smaller spacing at powers of two.
            result = sum;
            safe = Vector256.LessThan(Vector256.Abs(rem), binade * D(15.0 / (1L << 57)));
        }
        safe &= Vector256.LessThan(a, D(1)) & Vector256.GreaterThan(a, D(1e-30));
        (result | (input & D(-0.0))).Store(dst);
        return ~safe.ExtractMostSignificantBits() & 15;
    }

    internal static bool SupportsAcos => Supported &&
        (Avx512DQ.IsSupported && OperatingSystem.IsLinux() || DoubleAngleFour.UnfusedLinux || DoubleAngleFour.WindowsArc);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool TryAcos(double* src, double* dst, long count, bool first = true)
    {
        if (DoubleAngleFour.UnfusedLinux || OperatingSystem.IsWindows())
            return DoubleAngleFour.Acos(src, dst, count, first);
        if (count >= 8)
        {
            var a = Vector512.Abs(Vector512.Load(src));
            if (Vector512.LessThanAll(a, W(1e-6)) ||
                BitOperations.PopCount(Vector512.GreaterThanOrEqual(a, W(1)).ExtractMostSignificantBits()) > 2)
                return false;
        }
        long i = 0;
        for (; i <= count - 8; i += 8)
        {
            uint mask = Eight(src + i, dst + i, cosine: true);
            if (BitOperations.PopCount(mask) > 6)
            {
                if (i == 0) return false;
                break;
            }
            for (; mask != 0; mask &= mask - 1)
            {
                long at = i + BitOperations.TrailingZeroCount(mask);
                dst[at] = Math.Acos(src[at]);
            }
        }
        for (; i < count; i++) dst[i] = Math.Acos(src[i]);
        return true;
    }

    // The Linux AVX-512 loop mirrors Four. The approximate reciprocal
    // multiplies only the low residual of the square root, never the root itself.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> W(double value) => Vector512.Create(value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> M(Vector512<double> a, Vector512<double> b, Vector512<double> c)
        => Avx512F.FusedMultiplyAdd(a, b, c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> Select(Vector512<double> mask, Vector512<double> yes, Vector512<double> no)
        => Vector512.ConditionalSelect(mask, yes, no);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Eight(double* src, double* dst, bool cosine)
    {
        var input = Vector512.Load(src);
        var a = Vector512.Abs(input);
        var high = Vector512.GreaterThanOrEqual(a, W(0.5));
        var z = Select(high, (W(1) - a) * 0.5, a * a);
        var r = Select(high, Vector512.Sqrt(z), a);
        var dz = Avx512F.FusedMultiplyAddNegated(r, r, z);
        var dr = dz * Avx512F.Reciprocal14(r);
        var t = Select(high, r * -2.0, r);
        var pi = high & W(Math.PI / 2);
        // acos(x) = pi/2 - asin(x). Combine the constant terms
        // before rounding. The upper branch reduces to twice the
        // small angle for positive x and its supplement for negative x.
        var tail = high & W(HalfPiLow);
        var sign = ~input & W(-0.0);
        if (cosine)
        {
            pi = W(Math.PI / 2) + (pi ^ sign);
            tail = W(HalfPiLow) + (tail ^ sign);
            t ^= sign;
        }
        var b = pi + t;
        var u = z * t;
        var sixth = W(1.0 / 6);
        var v = u * sixth;
        var h = b + v;
        var e = ((b - h) + v) + (((pi - b) + t) + tail);

        var z2 = z * z;
        var z4 = z2 * z2;
        var q0 = M(z4, M(z4, M(z4, W(C14), W(C10)), W(C6)), W(C2));
        var q1 = M(z4, M(z4, M(z4, W(C13), W(C9)), W(C5)), W(C1));
        var q2 = M(z4, M(z4, M(z4, W(C12), W(C8)), W(C4)), W(C0));
        var q3 = M(z4, M(z4, W(C11), W(C7)), W(C3));
        var q = z * M(z2, M(z, q3, q0), M(z, q1, q2));

        var correction = Select(high, dr * M(z, sixth + q, W(1)), dz * (r * M(W(2), q, sixth)));
        var vError = Avx512F.FusedMultiplySubtract(u, sixth, v) +
                     M(u, W(SixthLow), Avx512F.FusedMultiplySubtract(z, t, u) * (sixth + q));
        if (cosine) correction ^= sign;
        var delta = M(u, q, (e + vError) - correction);
        var sum = h + delta;
        var rem = (h - sum) + delta;
        var binade = ((sum.AsInt64() - Vector512.Create(1L)) & Vector512.Create(ExponentMask)).AsDouble();
        var result = sum;
        var safe = Vector512.LessThan(Vector512.Abs(rem), binade * W(15.0 / (1L << 57)));
        safe &= Vector512.LessThan(a, W(1)) & Vector512.GreaterThan(a, W(1e-30));
        (cosine ? result : result | (input & W(-0.0))).Store(dst);
        return ~(uint)safe.ExtractMostSignificantBits() & 255;
    }
}
