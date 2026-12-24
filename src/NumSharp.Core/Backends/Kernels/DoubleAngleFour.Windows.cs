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
}
