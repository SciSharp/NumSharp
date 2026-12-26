// Rational approximations from AMD AOCL-LibM (BSD-3-Clause).
// See THIRD-PARTY-NOTICES.txt for the source revision and license.
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class DoubleAngleFour
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Top(V x) => And(x, Vector256.Create(-1L << 32).AsDouble());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V F(V x, V y, V z) => Fma.MultiplyAdd(x, y, z);

    // Both inverse functions use asin(s) = s + s*u(s²) for |s| <= 1/2.
    // Fold the two sides of the domain together but keep each final
    // subtraction and fused operation in the order used by the CRT.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsInverse(V x, bool cosine, out V valid)
    {
        var a = Abs(x);
        valid = CompareLessThan(a, D(1)) & CompareGreaterThan(a, D(1e-30));
        a = Select(valid, a, D(0.25));
        var large = CompareGreaterThanOrEqual(a, D(0.5));
        var z = Select(large, (D(1) - a) * D(0.5), a * a);
        var s = Select(large, Sqrt(z), a);
        // Recover the low part of sqrt(z) without squaring a rounded root.
        var h = Top(s);
        var c = (z - h * h) / (s + h);
        var p = F(z, D(0.0000482901920344787), D(0.0010924269723507467));
        p = F(p, z, D(-0.054998980923568586));
        p = F(p, z, D(0.27555817525693765));
        p = F(p, z, D(-0.4450172168676356));
        p = F(p, z, D(0.22748583555693502));
        var q = F(z, D(0.10586942208720437), D(-0.9436391370324927));
        q = F(q, z, D(2.76568859157271));
        q = F(q, z, D(-3.2843150572095867));
        q = F(q, z, D(1.3649150133416104));
        var u = (z * p) / q;
        var extra = D(DoubleAsin.HalfPiLow);
        if (cosine)
        {
            // Positive arguments reduce to twice the small angle. Negative
            // arguments use its supplement. BlendVariable reads just x's sign.
            var negative = D(Math.PI) - D(2) * (s + Fma.MultiplySubtract(s, u, extra));
            var positive = D(2) * (h + F(s, u, c));
            var center = D(Math.PI / 2) - (x - Fma.MultiplyAddNegated(x, u, extra));
            return Select(large, Select(x, negative, positive), center);
        }
        var quarter = D(Math.PI / 4);
        var error = Fma.MultiplySubtract(s + s, u, extra - D(2) * c);
        var outer = quarter - (error - (quarter - D(2) * h));
        return Or(Select(large, outer, F(a, u, a)), And(x, D(-0.0)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsTangent(V x, out V valid)
    {
        // Split pi/2 so k times the leading part is exact. Near poles and
        // half-way reductions leave argument reduction to Math.Tan.
        var a = Abs(x);
        valid = CompareLessThan(a, D(8));
        a = Select(valid, a, D(0.25));
        var k = RoundToNearestInteger(a * D(2 / Math.PI));
        var hi = a - k * D(1.5707963267341256);
        var lo = k * D(6.077100506506192e-11);
        var u = hi - lo;
        var v = (hi - u) - lo;
        var inverse = CompareNotEqual(k - D(2) * RoundToNearestInteger(k * D(0.5)), V.Zero);
        var magnitude = Abs(u);
        valid &= CompareGreaterThan(magnitude, D(0.000244140625)) &
                 CompareLessThan(magnitude, D(Math.PI / 4 - 1e-12)) &
                 CompareNotEqual(magnitude, D(0.68));

        // Reduce the outer part once more using the pi/4 addition identity.
        var fold = CompareGreaterThan(magnitude, D(0.68));
        var sign = And(u, D(-0.0));
        var r = Select(fold, (D(Math.PI / 4) - magnitude) + (D(3.0616169978683824e-17) - (v ^ sign)), u);
        var tail = AndNot(fold, v);
        var z = F(r + r, tail, r * r);
        var p = F(z, D(0.0002240444485370221), D(-0.022934508005756565));
        p = F(z, p, D(0.3723791597597922));
        var q = F(z, D(-0.00023237149408856356), D(0.026065662039864542));
        q = F(q, z, D(-0.5156585157290311));
        q = F(q, z, D(1.1171374792793767));
        var factor = z * (p / q);
        var correction = F(r, factor, tail);
        // The direct interval fuses the final addition. After reduction
        // the correction absorbs v before it is added to r.
        var t = Select(CompareLessThan(a, D(Math.PI / 4)), F(r, factor, r), r + correction);
        var top = Top(t);
        var reciprocal = D(-1) / t;
        var start = Top(reciprocal);
        var residual = F(start, correction - (top - r), F(start, top, D(1)));
        var negativeInverse = F(reciprocal, residual, start);
        var folded = Select(inverse, (t + t) / (t - D(1)) - D(1), D(1) - (t + t) / (D(1) + t)) ^ sign;
        return Select(fold, folded, Select(inverse, negativeInverse, t)) ^ And(x, D(-0.0));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V SinePolynomial(V z)
    {
        V p = F(z, D(1.5918144304485914e-10), D(-2.5051132068021698e-08));
        p = F(z, p, D(2.7557316103728802e-06));
        p = F(z, p, D(-0.00019841269836761127));
        p = F(z, p, D(0.00833333333333095));
        return p;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V CosinePolynomial(V z)
    {
        V q = F(z, D(-1.138263981623609e-11), D(2.0876146382372144e-09));
        q = F(z, q, D(-2.755731727234489e-07));
        q = F(z, q, D(2.4801587298767044e-05));
        q = F(z, q, D(-0.0013888888888887398));
        q = F(z, q, D(0.041666666666666664));
        return q;
    }

    // When a run starts in the direct interval, evaluate only the
    // required polynomial. Resume ordinary reduction at the first
    // vector that leaves the interval. Tiny arguments need CRT handling.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long WindowsDirectPrefix(double* input, double* output, long count, bool cosine)
    {
        long i = 0;
        for (; i <= count - 4; i += 4)
        {
            V x = LoadVector256(input + i);
            V a = Abs(x);
            if (MoveMask(CompareLessThan(a, D(Math.PI / 4 - 1e-12))) != 15) break;
            if (MoveMask(CompareGreaterThan(a, D(.00048828125))) != 15)
            {
                for (int j = 0; j < 4; j++)
                    output[i + j] = cosine ? Math.Cos(input[i + j]) : Math.Sin(input[i + j]);
                continue;
            }
            V z = x * x;
            V y = cosine ? F(z, F(z, CosinePolynomial(z), D(-.5)), D(1))
                         : F(x * z, F(z, SinePolynomial(z), D(-1d / 6)), x);
            Store(output + i, y);
        }
        return i;
    }

    // AMD AOCL-LibM reduces to a multiple of pi/2 and a two-part
    // remainder. Reproduce the CRT's two distinct evaluation orders on
    // the direct and reduced intervals. The quadrant selects sine or
    // cosine and supplies the sign without a branch per lane.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsCircular(V input, bool cosine, out V valid)
    {
        V a = Abs(input);
        valid = CompareLessThan(a, D(8));
        a = Select(valid, a, D(.25));
        V k = RoundToNearestInteger(a * D(2 / Math.PI));
        V head = a - k * D(1.5707963267341256);
        V low = k * D(6.077100506506192e-11);
        V x = head - low;
        V tail = (head - x) - low;
        V m = Abs(x);
        valid &= CompareGreaterThan(m, D(0.00048828125)) & CompareLessThan(m, D(Math.PI / 4 - 1e-12));
        V z = x * x, cube = x * z;
        V p = SinePolynomial(z);
        V q = CosinePolynomial(z);
        V half = z * D(.5);
        V top = D(1) - half;
        V e = Fma.MultiplyAddNegated(x, tail, (D(1) - top) - half);
        V c = top + F(z * z, q, e);
        V corr = Fma.MultiplyAddNegated(cube, D(-1d / 6), z * (D(.5) * tail - cube * p) - tail);
        V s = x - corr;
        // A low remainder can change the final bit at a midpoint.
        V err = (x - s) - corr;
        V scale = Binade(Abs(s));
        valid &= CompareLessThan(Abs(err), scale * D(.499 / (1L << 52)));
        if (cosine)
            c = Select(CompareEqual(k, V.Zero), F(z, F(z, q, D(-.5)), D(1)), c);
        else
            s = Select(CompareEqual(k, V.Zero), F(cube, F(z, p, D(-1d / 6)), x), s);
        var quadrant = (k + D(6755399441055744d + (cosine ? 1 : 0))).AsInt64();
        var negative = (quadrant << 62).AsDouble();
        if (!cosine) negative ^= input;
        return Select((quadrant << 63).AsDouble(), c, s) ^ And(negative, D(-0.0));
    }

    // Map five intervals to a common rational approximation on [-7/16, 7/16].
    // Keep both parts of the offset until the final reconstruction.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsAtan(V input, out V valid)
    {
        V a = Abs(input);
        valid = CompareLessThan(a, D(1e15)) & CompareGreaterThan(a, D(1e-7));
        a = Select(valid, a, D(.25));
        V h = CompareGreaterThan(a, D(7d / 16)), one = CompareGreaterThan(a, D(11d / 16));
        V t = CompareGreaterThan(a, D(19d / 16)), inv = CompareGreaterThan(a, D(39d / 16));
        V baseAngle = Select(inv, D(Math.PI / 2), Select(t, D(0.982793723247329),
            Select(one, D(Math.PI / 4), And(h, D(0.4636476090008061)))));
        V low = Select(inv, D(6.123233995736765e-17), Select(t, D(1.3903311031230995e-17),
            Select(one, D(3.0616169978683824e-17), And(h, D(2.269877745296168e-17)))));
        V center = Select(t, D(1.5), Select(one, D(1), And(h, D(.5))));
        V numerator = Select(inv, D(-1), a - center);
        V denominator = Select(inv, a, F(a, center, D(1)));
        V x = numerator / denominator;
        V z = x * x;
        V p = F(D(0.00014231690334231778), z, D(0.030445591950485303));
        V q = F(D(0.03895258739447422), z, D(0.4246025942038471));
        p = F(p, z, D(0.22063878071666743));
        q = F(q, z, D(1.4125425993195893));
        p = F(p, z, D(0.4476772068054975));
        q = F(q, z, D(1.8259678773750707));
        p = F(p, z, D(0.2682979205325459));
        q = F(q, z, D(0.8048937615976377));
        V correction = ((x * z) * p) / q;
        V result = baseAngle - ((correction - low) - x);
        return result ^ And(input, D(-0.0));
    }
}
