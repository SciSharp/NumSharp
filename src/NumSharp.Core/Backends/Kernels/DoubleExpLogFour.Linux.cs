using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

internal static unsafe partial class DoubleExpLogFour
{
    // Reuse the Arm optimized-routines data licensed in LogReductionData.cs.
    // AVX lacks gather. Pack each row so four loads and a transpose supply
    // all four columns. The split of 1/inv replaces an FMA in the reduction.
    private static class Centers<T> where T : struct
    {
        internal static readonly double[] Rows = Build();

        private static double[] Build()
        {
            bool binary = typeof(T) == typeof(BinaryLog);
            var inverse = binary ? LogReductionData.BinaryInverse : LogReductionData.NaturalInverse;
            var center = binary ? LogReductionData.BinaryCenter : LogReductionData.NaturalCenter;
            var rows = new double[4 * inverse.Length];
            for (int i = 0; i < inverse.Length; i++)
            {
                double inv = inverse[i], high = 1 / inv;
                rows[4 * i] = inv;
                rows[4 * i + 1] = center[i];
                rows[4 * i + 2] = high;
                rows[4 * i + 3] = Math.FusedMultiplyAdd(-high, inv, 1) / inv;
            }
            return rows;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V LinuxLog(V value) => LinuxLog<NaturalLog>(value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V LinuxLog<T>(V value) where T : struct
    {
        bool binary = typeof(T) == typeof(BinaryLog);
        // Subtract the 0.6875 split with a bias of 1024 so the exponent
        // extraction is unsigned even for inputs below one.
        var tmp = value.AsInt64() + Vector256.Create(0x001a000000000000L);
        var z = ((tmp & Vector256.Create(0x000fffffffffffffL)) + Vector256.Create(0x3fe6000000000000L)).AsDouble();
        var k = Subtract(Or((tmp >>> 52).AsDouble(), D(4503599627370496.0)), D(4503599627371520.0));
        var idx = binary ? (tmp >>> 44) & Vector256.Create(252L) : (tmp >>> 43) & Vector256.Create(508L);
        V a, b, c, d;
        fixed (double* rows = Centers<T>.Rows)
        {
            a = LoadVector256(rows + idx.GetElement(0));
            b = LoadVector256(rows + idx.GetElement(1));
            c = LoadVector256(rows + idx.GetElement(2));
            d = LoadVector256(rows + idx.GetElement(3));
        }
        var u = Permute2x128(a, c, 0x20);
        var v = Permute2x128(b, d, 0x20);
        var w = Permute2x128(a, c, 0x31);
        var y = Permute2x128(b, d, 0x31);
        var inv = UnpackLow(u, v);
        var center = UnpackHigh(u, v);
        var r = Multiply(Subtract(Subtract(z, UnpackLow(w, y)), UnpackHigh(w, y)), inv);
        var r2 = Multiply(r, r);
        if (binary)
        {
            // Split r before multiplying by log2(e). Without FMA the high
            // product must be exact so the low product restores its tail.
            var high = And(r, Vector256.Create(-1L << 32).AsDouble());
            var t1 = Multiply(high, D(1.4426950407214463));
            var t2 = Add(Multiply(Subtract(r, high), D(1.4426950407214463)), Multiply(r, D(1.6751713164886512e-10)));
            var baseValue = Add(k, center);
            var hi = Add(baseValue, t1);
            var low = Add(Add(Subtract(baseValue, hi), t1), t2);
            var a2 = Add(D(-0.7213475204444882), Multiply(r, D(0.4808983469629985)));
            var b2 = Add(D(-0.36067375954075914), Multiply(r, D(0.2885390073180969)));
            var c2 = Add(D(-0.2404693555628422), Multiply(r, D(0.2061202382173603)));
            var poly = Add(Add(a2, Multiply(r2, b2)), Multiply(Multiply(r2, r2), c2));
            return Add(hi, Add(low, Multiply(r2, poly)));
        }
        var h = Add(Multiply(k, D(0.6931471805598903)), center);
        var sum = Add(h, r);
        var lo = Add(Multiply(k, D(5.497923018708371e-14)), Add(Subtract(h, sum), r));
        lo = Add(Multiply(r2, D(-0.5000000000000001)), lo);
        var p = Add(Multiply(r, D(-0.2499999999622955)), D(0.33333333331825593));
        var q = Add(Multiply(r, D(-0.16667054827627667)), D(0.20000304511814496));
        return Add(sum, Add(Multiply(Multiply(r2, r), Add(Multiply(r2, q), p)), lo));
    }
}
