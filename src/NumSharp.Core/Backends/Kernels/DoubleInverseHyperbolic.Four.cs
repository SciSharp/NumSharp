using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using V = System.Runtime.Intrinsics.Vector256<double>;
using static System.Runtime.Intrinsics.X86.Avx;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class DoubleInverseHyperbolic
{
    private const double HighWordAboveTwo = 2.000001907348633; // 2 + 2^-19
    private const double SmallMagnitude = 1.9073486328125e-6; // 2^-19

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Four(double x) => Vector256.Create(x);

    // The Windows scalar functions use a compensated log1p even when
    // the argument is large. Keep the CRT log for its last-bit behavior.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V WindowsFour<T>(V a) where T : struct, IOperation
    {
        V w;
        var one = Four(1);
        if (T.Op == UnaryOp.Atanh)
            w = (a + a) / (one - a);
        else if (T.Op == UnaryOp.Acosh)
        {
            var g = a - one;
            w = g + Sqrt(g * (a + one));
        }
        else
        {
            var z = a * a;
            w = a + z / (one + Sqrt(one + z));
        }
        var u = one + w;
        var tail = ((u - one) - w) / u;
        var log = Vector256.Create(Math.Log(u.GetElement(0)), Math.Log(u.GetElement(1)),
            Math.Log(u.GetElement(2)), Math.Log(u.GetElement(3)));
        var v = log - tail;
        return T.Op == UnaryOp.Atanh ? v * Four(0.5) : v;
    }

    // Reuse the existing Arm log table and polynomial from DoubleLogarithm.
    // For kernels without fused multiply-add reduce around c = 1 / inv
    // using a two-part center, retaining the low bits after z - c.
    private static class Centers
    {
        internal static readonly double[] High = new double[128], Low = new double[128];
        static Centers()
        {
            for (int i = 0; i < 128; i++)
            {
                double inv = LogReductionData.NaturalInverse[i], h = 1 / inv;
                High[i] = h;
                Low[i] = Math.FusedMultiplyAdd(-h, inv, 1) / inv;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Gather(double* table, Vector256<long> index) =>
        Vector256.Create(table[index.GetElement(0)], table[index.GetElement(1)],
                         table[index.GetElement(2)], table[index.GetElement(3)]);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V NaturalFour(V value)
    {
        fixed (double* inverse = LogReductionData.NaturalInverse, centers = LogReductionData.NaturalCenter,
            hi = Centers.High, low = Centers.Low)
        {
            var bits = value.AsInt64();
            var tmp = bits - Vector256.Create(0x3fe6000000000000L);
            var z = (bits - (tmp & Vector256.Create(-1L << 52))).AsDouble();
            var m = Four(4503599627370496.0);
            var k = Subtract(Or((tmp >>> 52).AsDouble(), m), m);
            var idx = (tmp >>> 45) & Vector256.Create(127L);
            var inv = Gather(inverse, idx);
            var center = Gather(centers, idx);
            var r = Multiply(Subtract(Subtract(z, Gather(hi, idx)), Gather(low, idx)), inv);
            var r2 = Multiply(r, r);
            var h = Add(Multiply(k, Four(0.6931471805598903)), center);
            var sum = Add(h, r);
            var lo = Add(Multiply(k, Four(5.497923018708371e-14)), Add(Subtract(h, sum), r));
            lo = Add(Multiply(r2, Four(-0.5000000000000001)), lo);
            var p = Add(Multiply(r, Four(-0.2499999999622955)), Four(0.33333333331825593));
            var q = Add(Multiply(r, Four(-0.16667054827627667)), Four(0.20000304511814496));
            return Add(sum, Add(Multiply(Multiply(r2, r), Add(Multiply(r2, q), p)), lo));
        }
    }

    // Four lanes of the same non-fused log1p reduction as the scalar
    // Linux AVX implementation. The caller supplies a nonnegative argument.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V LogOneFour(V x, out V small)
    {
        var one = Four(1);
        var u = Add(one, x);
        var plain = CompareLessThan(x, Four(0.4142136573791504));
        var correction = BlendVariable(Subtract(one, Subtract(u, x)), Subtract(x, Subtract(u, one)), CompareLessThan(x, one));
        var shift = (u.AsInt64() - Vector256.Create(0x3fe6a09e00000000L)) >>> 52;
        var w = BlendVariable(Subtract((u.AsInt64() - (shift << 52)).AsDouble(), one), x, plain);
        var magic = Four(4503599627370496.0);
        var k = AndNot(plain, Subtract(Or(shift.AsDouble(), magic), magic));
        var c = AndNot(plain, Divide(correction, u));
        small = CompareLessThan(AndNot(Four(-0.0), w), Four(SmallMagnitude));
        var h = Multiply(Multiply(Four(0.5), w), w);
        var s = Divide(w, Add(Four(2), w));
        var t = Multiply(s, s);
        var t2 = Multiply(t, t);
        var t4 = Multiply(t2, t2);
        var p2 = Add(Multiply(t, Four(2.857142874366239149e-01)), Four(3.999999999940941908e-01));
        var p3 = Add(Multiply(t, Four(1.818357216161805012e-01)), Four(2.222219843214978396e-01));
        var p4 = Add(Multiply(t, Four(1.479819860511658591e-01)), Four(1.531383769920937332e-01));
        var p = Add(Multiply(t, Four(6.666666666666735130e-01)), Multiply(t2, p2));
        p = Add(Multiply(Multiply(t2, t4), p4), Add(Multiply(t4, p3), p));
        var hi = Multiply(k, Four(6.93147180369123816490e-01));
        var lo = Add(Multiply(k, Four(1.90821492927058770002e-10)), c);
        return Subtract(hi, Subtract(Subtract(h, Add(Multiply(s, Add(h, p)), lo)), w));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V LinuxFour<T>(V a, ref V bad) where T : struct, IOperation
    {
        var one = Four(1);
        var twice = Add(a, a);
        if (T.Op == UnaryOp.Atanh)
        {
            var lower = CompareLessThan(a, Four(0.5));
            var ratio = Divide(BlendVariable(twice, Multiply(twice, a), lower), Subtract(one, a));
            var p = LogOneFour(Add(And(lower, twice), ratio), out var tiny);
            bad = Or(bad, tiny);
            return Multiply(Four(0.5), p);
        }
        // The scalar logarithm branch tests whether the high word exceeds that of 2.
        var upper = CompareGreaterThanOrEqual(a, Four(HighWordAboveTwo));
        int mask = MoveMask(upper);
        var square = Multiply(a, a);
        var g = Subtract(a, one);
        var delta = T.Op == UnaryOp.Acosh
            ? BlendVariable(Add(Add(g, g), Multiply(g, g)), Subtract(square, one), upper)
            : Add(square, one);
        var root = Sqrt(delta);
        V low, high;
        if (T.Op == UnaryOp.Acosh)
        {
            low = Add(g, root);
            high = Subtract(twice, Divide(one, Add(a, root)));
        }
        else
        {
            var ratio = Divide(BlendVariable(square, one, upper), Add(root, BlendVariable(one, a, upper)));
            low = Add(a, ratio);
            high = Add(twice, ratio);
        }
        V v = default;
        if (mask != 15)
        {
            v = LogOneFour(AndNot(upper, low), out var small);
            bad = Or(bad, AndNot(upper, small));
        }
        if (mask == 0) return v;
        return BlendVariable(v, NaturalFour(high), upper);
    }

    // Never use the value of a rejected lane as an input to a square root,
    // division or logarithm. A run of four exceptions returns the remaining
    // work to the scalar loop, keeping any completed prefix.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long RunFour<T>(double* src, double* dst, long n) where T : struct, IOperation
    {
        bool cosh = T.Op == UnaryOp.Acosh;
        var sign = Four(-0.0);
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var x = LoadVector256(src + i);
            var a = cosh ? x : AndNot(sign, x);
            var valid = And(CompareGreaterThanOrEqual(a, Four(cosh ? 1 : SmallMagnitude)),
                CompareLessThan(a, Four(T.Op == UnaryOp.Atanh ? 1 : 268435456)));
            var bad = Xor(valid, Vector256.Create(-1L).AsDouble());
            if (!OperatingSystem.IsWindows() && cosh)
                bad = Or(bad, And(CompareGreaterThanOrEqual(a, Four(2)), CompareLessThan(a, Four(HighWordAboveTwo))));
            a = BlendVariable(a, Four(cosh ? 1.5 : 0.25), bad);
            var y = OperatingSystem.IsWindows() ? WindowsFour<T>(a) : LinuxFour<T>(a, ref bad);
            if (!cosh) y = Or(y, And(x, sign));
            Store(dst + i, y);
            uint repair = (uint)MoveMask(bad);
            if (repair != 0)
            {
                // Near-zero spans can reject the same two or three lanes in
                // every vector. Avoid paying for both reductions in that case.
                if (repair == 15 || (i == 0 && BitOperations.PopCount(repair) >= 2)) break;
                Repair(src + i, dst + i, repair, T.Op);
            }
        }
        return i;
    }
}
