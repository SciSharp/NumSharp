// Adapted from AMD AOCL-LibM (BSD-3-Clause).
// See THIRD-PARTY-NOTICES.txt for the source revision and license.
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class DoubleExpLogFour
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V F(V a, V b, V c) => Fma.MultiplyAdd(a, b, c);

    // Truncate to a multiple of ln(2)/64. The split table value and
    // the separately rounded final multiply match the host exp loop.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsExp(V x)
    {
        var n = RoundToZero(Multiply(x, D(92.33248261689366)));
        var bits = Add(n, D(6755399441055744.0)).AsInt64();
        var index = bits & Vector256.Create(63L);
        V full, tail;
        fixed (double* powers = ExpFull, low = ExpTail)
        {
            full = Gather(powers, index);
            tail = Gather(low, index);
        }
        V head = And(full, Vector256.Create(-1L << 28).AsDouble());
        V r = F(n, D(-0.010830424696223417), x) + n * D(-2.5728046223276688e-14);
        V p = F(r, D(1d / 720), D(1d / 120));
        p = F(r, p, D(1d / 24));
        p = F(r, p, D(1d / 6));
        p = F(r, p, D(.5));
        V q = F(r * r, p, r);
        V y = head + (full * q + tail);
        var result = (y.AsInt64() + ((bits & Vector256.Create(-64L)) << 46)).AsDouble();
        return Select(CompareLessThanOrEqual(Abs(x), D(1.490116119384765625e-8)), D(1) + x, result);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsLog<T>(V x, out V reliable) where T : struct
    {
        // Round the significand to the nearest 1/256 grid point,
        // with the ninth bit rounding up. The index is in [0, 256].
        var bits = x.AsInt64();
        var m = Or((bits >>> 52).AsDouble(), D(4503599627370496d)) - D(4503599627371519d);
        var fraction = bits & Vector256.Create(0x000fffffffffffffL);
        var index = (fraction + Vector256.Create(1L << 43)) >>> 44;
        bool binary = typeof(T) == typeof(BinaryLog);
        bool common = typeof(T) == typeof(CommonLog);
        V inv, hi, lo;
        fixed (double* inverse = LogInverse, high = binary ? BinaryHead : common ? CommonHead : LogHead,
               low = binary ? BinaryTail : common ? CommonTail : LogTail)
        {
            inv = Gather(inverse, index);
            hi = Gather(high, index);
            lo = Gather(low, index);
        }
        var y = Or(fraction.AsDouble(), D(.5));
        var center = Or((index << 44).AsDouble(), D(.5));
        V r = (center - y) * inv;
        V r2 = r * r;
        V p = F(r, D(1d / 6), D(.2));
        V q = F(r, D(1d / 3), D(.5));
        p = F(r, p, D(.25));
        V correction = F(r2 * r2, p, F(r2, q, r));
        reliable = default;
        if (binary)
        {
            var head = m + hi;
            var tail = Fma.MultiplyAddNegated(correction, D(1.4426950408889634), lo);
            var sum = head + tail;
            // The Windows log2 approximation can differ in the last
            // bit. Use the final addition residual to reserve 2^-56
            // absolute distance from a rounding midpoint. This also
            // rejects the cancellation region close to one.
            var error = Abs((sum - head) - tail);
            var exponent = Abs(sum).AsInt64() & Vector256.Create(0x7ff0000000000000L);
            var halfUlp = (exponent - Vector256.Create(53L << 52)).AsDouble();
            reliable = CompareLessThan(error, halfUlp - D(1.3877787807814457e-17));
            return sum;
        }
        if (common)
        {
            var highPart = F(m, D(.3010299950838089), hi);
            var lowPart = Fma.MultiplySubtract(m, D(5.801722962879576e-10), correction * D(.4342944819032518));
            return highPart + (lowPart + lo);
        }
        V h = F(m, D(.6931471228599548), hi);
        return h + (Fma.MultiplySubtract(m, D(5.7699990475432854e-08), correction) + lo);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsNearOne(V x)
    {
        V r = x - D(1);
        V half = r / (D(2) + r);
        V u = half + half;
        V z = u * u;
        V p = F(z, D(.012500000003771751), D(.08333333333333179));
        V q = F(z, D(.0004348877777076146), D(.0022321399879194482));
        V u3 = z * u;
        V v = F((u3 * u3) * u, q, u3 * p);
        return r + (v - r * half);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Gather(double* p, Vector256<long> idx) =>
        Vector256.Create(p[idx.GetElement(0)], p[idx.GetElement(1)], p[idx.GetElement(2)], p[idx.GetElement(3)]);
}
