using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static System.Runtime.Intrinsics.X86.Avx512F;
using V = System.Runtime.Intrinsics.Vector512<double>;

namespace NumSharp.Backends.Kernels;

/// <summary>Binary64 tangent on the moderate range, with scalar repair for ambiguous lanes.</summary>
internal static unsafe class DoubleTangent
{
    internal static bool Supported => (Avx512F.IsSupported || DoubleAngleFour.UnfusedLinux) && Host.Matches ||
        DoubleAngleFour.WindowsTan;

    private static class Host
    {
        // Match the host library on roundings close to the repair threshold.
        internal static readonly bool Matches = RuntimeInformation.RuntimeIdentifier == "linux-x64" &&
            Math.Tan(4.776298558612493) == -15.625797865674208 &&
            Math.Tan(-29.90985284648363) == 15.428964430007749 &&
            Math.Tan(39.20577805079789) == 15.571914533633596;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double x) => Vector512.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V F(V x, V y, V z) => FusedMultiplyAdd(x, y, z);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Eight(double* src, double* dst)
    {
        var x = Vector512.Load(src);
        // For |x| < 8 the product k * pi/4 (high part) is exact. Keep
        // the low part of the reduced argument alongside the polynomial.
        var k = RoundScale(x * D(4 / Math.PI), 0);
        var lo = D(-2.6951514290790595e-15);
        var a = F(k, D(-0.7853981633974456), x);
        var r = F(k, lo, a);
        var dr = F(k, lo, a - r);
        var octant = (k + D(6755399441055744.0)).AsInt64();
        var odd = Vector512.ShiftRightArithmetic(octant << 63, 63).AsDouble();
        var inverse = Vector512.ShiftRightArithmetic(octant << 62, 63).AsDouble();

        // tan(r) = r + r^3/3 + r^5 P(r^2). Interpolate the remainder
        // at ten Chebyshev nodes in [0,(pi/8)^2] with 85 decimal digits.
        var z = r * r;
        var zz = z * z;
        var z4 = zz * zz;
        var c4 = F(z, D(5.4096109344352175e-05), D(9.176529980807878e-05));
        var c3 = F(z, D(0.00024009073156471225), D(0.0005899202297874036));
        var c2 = F(z, D(0.0014558417399383283), D(0.003592127730681492));
        var c1 = F(z, D(0.008863235537193865), D(0.02186948853606709));
        var c0 = F(z, D(0.05396825396825438), D(0.13333333333333333));
        var q = z * F(z4, F(z4, c4, F(zz, c3, c2)), F(zz, c1, c0));
        var p = r * z;
        var third = D(1d / 3);
        var b = p * third;
        var dp = F(r, FusedMultiplySubtract(r, r, z), FusedMultiplySubtract(r, z, p));
        var h = r + b;
        var err = F(dp, third + q, F(p, D(1.850371707708594e-17), FusedMultiplySubtract(p, third, b)));
        var v = F(p, q, h);
        var dv = F(dr, F(v, v, D(1)), F(p, q, h - v) + ((r - h) + b) + err);

        // Odd octants use (s+v)/(1-s*v) for s = ±1. Even octants
        // return v or -1/v. Track the low parts of both arguments.
        var sign = inverse & D(-0.0);
        var s = D(1) ^ sign;
        var num0 = s + v;
        var den0 = D(1) - (v ^ sign);
        var num = Vector512.ConditionalSelect(odd, num0, Vector512.ConditionalSelect(inverse, D(-1), v));
        var den = Vector512.ConditionalSelect(odd, den0, Vector512.ConditionalSelect(inverse, v, D(1)));
        var dn = Vector512.ConditionalSelect(odd, (s - num0) + v + dv, Vector512.AndNot(dv, inverse));
        var dd = Vector512.ConditionalSelect(odd, (D(1) - den0) - (v ^ sign) - (dv ^ sign), inverse & dv);
        var quotient = num / den;
        var tail = FusedMultiplyAddNegated(quotient, dd, FusedMultiplyAddNegated(quotient, den, num) + dn)
            * Reciprocal14(den);
        var y = quotient + tail;
        var low = (quotient - y) + tail;
        // Reserve 1/8 ulp on either side of a rounding midpoint. Use
        // the narrower spacing at a power of two. Very close to zero
        // or a pole use the host's full argument reduction.
        var scale = ((y.AsInt64() - Vector512.Create(1L)) & Vector512.Create(0x7ff0000000000000L)).AsDouble();
        var safe = Vector512.LessThan(Vector512.Abs(low), scale * D(0.375 / (1L << 52)));
        safe &= Vector512.LessThan(Vector512.Abs(x), D(8)) & Vector512.GreaterThan(Vector512.Abs(r), D(1e-8));
        y.Store(dst);
        return ~(uint)safe.ExtractMostSignificantBits() & 255;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool TryApply(double* src, double* dst, long n, bool first = true)
    {
        if (DoubleAngleFour.UnfusedLinux || OperatingSystem.IsWindows())
            return DoubleAngleFour.Tan(src, dst, n, first);
        if (n >= 8)
        {
            var a = Vector512.Abs(Vector512.Load(src));
            if (Vector512.GreaterThanOrEqualAny(a, D(8)) || Vector512.LessThanAll(a, D(0.125))) return false;
        }
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            uint retry = Eight(src + i, dst + i);
            for (; retry != 0; retry &= retry - 1)
            {
                long j = i + BitOperations.TrailingZeroCount(retry);
                dst[j] = Math.Tan(src[j]);
            }
        }
        for (; i < n; i++) dst[i] = Math.Tan(src[i]);
        return true;
    }
}
