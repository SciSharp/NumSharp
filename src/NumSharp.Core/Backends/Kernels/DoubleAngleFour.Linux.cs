using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static NumSharp.Backends.Kernels.DoubleAsin;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

// Unfused AVX implementation of the existing wide angle reductions.
// Use AVX explicitly so the arithmetic stays four lanes wide on AVX-only x64.
internal static unsafe partial class DoubleAngleFour
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V M(V x, V y, V z) => Add(Multiply(x, y), z);

    // Only for the small residuals. The leading root and quotient use
    // double-precision instructions. Ambiguous lanes go to scalar libm.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V ReciprocalLow(V x) =>
        ConvertToVector256Double(Sse.Reciprocal(ConvertToVector128Single(x)));

    // Without FMA, split both operands after 26 significant bits so the
    // leading product is exact. Recover the rounding error with cross terms.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V ProductTail(V x, V y, V rounded)
    {
        var mask = Vector256.Create(-1L << 27).AsDouble();
        var a = And(x, mask);
        var b = And(y, mask);
        var da = Subtract(x, a);
        var db = Subtract(y, b);
        var cross = Add(Multiply(a, db), Multiply(da, b));
        return Add(Add(Subtract(Multiply(a, b), rounded), cross), Multiply(da, db));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V LinuxInverse(V input, bool cosine, out V valid)
    {
        var a = Abs(input);
        valid = And(CompareLessThan(a, D(1)), CompareGreaterThan(a, D(1e-30)));
        a = Select(valid, a, D(0.25));
        var high = CompareGreaterThanOrEqual(a, D(0.5));
        var z = Select(high, Multiply(Subtract(D(1), a), D(0.5)), Multiply(a, a));
        var r = Select(high, Sqrt(z), a);
        // z - r² is the root error on the upper interval and the
        // rounding of the input square on the lower interval.
        var rHi = And(r, Vector256.Create(-1L << 27).AsDouble());
        var rLo = Subtract(r, rHi);
        var dz = Subtract(Subtract(Subtract(z, Multiply(rHi, rHi)),
            Multiply(Add(rHi, rHi), rLo)), Multiply(rLo, rLo));
        var dr = Multiply(dz, ReciprocalLow(r));
        var t = Select(high, Multiply(D(-2), r), r);
        var pi = And(high, D(System.Math.PI / 2));
        var tail = And(high, D(HalfPiLow));
        var sign = AndNot(input, D(-0.0));
        if (cosine)
        {
            // Combine pi/2 - asin(x) before rounding either angle.
            pi = Add(D(System.Math.PI / 2), Xor(pi, sign));
            tail = Add(D(HalfPiLow), Xor(tail, sign));
            t = Xor(t, sign);
        }

        var b = Add(pi, t);
        var u = Multiply(z, t);
        var sixth = D(1d / 6);
        var v = Multiply(u, sixth);
        var h = Add(b, v);
        var e = Add(Add(Subtract(b, h), v), Add(Add(Subtract(pi, b), t), tail));

        var z2 = Multiply(z, z);
        var z4 = Multiply(z2, z2);
        var q0 = M(z4, M(z4, M(z4, D(C14), D(C10)), D(C6)), D(C2));
        var q1 = M(z4, M(z4, M(z4, D(C13), D(C9)), D(C5)), D(C1));
        var q2 = M(z4, M(z4, M(z4, D(C12), D(C8)), D(C4)), D(C0));
        var q3 = M(z4, M(z4, D(C11), D(C7)), D(C3));
        var q = Multiply(z, M(z2, M(z, q3, q0), M(z, q1, q2)));

        var correction = Select(high, Multiply(dr, M(z, Add(sixth, q), D(1))),
            Multiply(dz, Multiply(r, M(D(2), q, sixth))));
        if (cosine) correction = Xor(correction, sign);
        // Subtract 4v and 2v separately so that u - 6v retains its low bits.
        var lost = Subtract(Subtract(u, Multiply(v, D(4))), Add(v, v));
        e = M(ProductTail(t, z, u), Add(sixth, q), e);
        var delta = M(u, q, Subtract(M(lost, sixth, e), correction));
        var sum = Add(h, delta);
        var rem = Add(Subtract(h, sum), delta);
        valid = And(valid, CompareLessThan(Abs(rem), Multiply(Binade(sum), D(15.0 / (1L << 57)))));
        return cosine ? sum : Or(sum, And(input, D(-0.0)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Binade(V magnitude) => And((magnitude.AsInt64() - Vector256.Create(1L)).AsDouble(),
        Vector256.Create(0x7ff0000000000000L).AsDouble());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V LinuxTangent(V x, out V valid)
    {
        valid = CompareLessThan(Abs(x), D(8));
        x = Select(valid, x, D(0.25));
        // On this range the leading subtraction by a multiple of pi/4 is exact.
        var k = RoundToNearestInteger(Multiply(x, D(4 / System.Math.PI)));
        var lo = D(-2.6951514290790595e-15);
        var a = M(k, D(-0.7853981633974456), x);
        var r = M(k, lo, a);
        var dr = M(k, lo, Subtract(a, r));
        valid = And(valid, CompareGreaterThan(Abs(r), D(1e-8)));
        r = Select(valid, r, D(0.25));

        // The octant masks are used only for their sign bits.
        var octant = Add(k, D(6755399441055744.0)).AsInt64();
        var odd = (octant << 63).AsDouble();
        var reverse = (octant << 62).AsDouble();
        var z = Multiply(r, r);
        var zz = Multiply(z, z);
        var z4 = Multiply(zz, zz);
        var c4 = M(z, D(5.4096109344352175e-05), D(9.176529980807878e-05));
        var c3 = M(z, D(0.00024009073156471225), D(0.0005899202297874036));
        var c2 = M(z, D(0.0014558417399383283), D(0.003592127730681492));
        var c1 = M(z, D(0.008863235537193865), D(0.02186948853606709));
        var c0 = M(z, D(0.05396825396825438), D(0.13333333333333333));
        var q = Multiply(z, M(z4, M(z4, c4, M(zz, c3, c2)), M(zz, c1, c0)));
        var p = Multiply(r, z);
        var third = D(1d / 3);
        var b = Multiply(p, third);
        var dp = M(r, ProductTail(r, r, z), ProductTail(r, z, p));
        var h = Add(r, b);
        var err = Multiply(Subtract(Subtract(p, Add(b, b)), b), third);
        err = M(dp, Add(third, q), err);
        var v = M(p, q, h);
        var dv = M(dr, M(v, v, D(1)), Add(Add(M(p, q, Subtract(h, v)), Add(Subtract(r, h), b)), err));

        // Reconstruct v, -1/v or (s+v)/(1-s*v) with a compensated division.
        var sign = And(reverse, D(-0.0));
        var s = Xor(D(1), sign);
        var num0 = Add(s, v);
        var den0 = Subtract(D(1), Xor(v, sign));
        var num = Select(odd, num0, Select(reverse, D(-1), v));
        var den = Select(odd, den0, Select(reverse, v, D(1)));
        var dn = Select(odd, Add(Add(Subtract(s, num0), v), dv), Select(reverse, V.Zero, dv));
        var dd = Select(odd, Subtract(Subtract(Subtract(D(1), den0), Xor(v, sign)), Xor(dv, sign)),
            Select(reverse, dv, V.Zero));
        var quotient = Divide(num, den);
        var product = Multiply(quotient, den);
        var residual = Subtract(Subtract(num, product), ProductTail(quotient, den, product));
        var tail = Multiply(Subtract(Add(residual, dn), Multiply(quotient, dd)), ReciprocalLow(den));
        var y = Add(quotient, tail);
        var low = Add(Subtract(quotient, y), tail);
        valid = And(valid, CompareLessThan(Abs(low), Multiply(Binade(Abs(y)), D(0.375 / (1L << 52)))));
        return y;
    }
}
