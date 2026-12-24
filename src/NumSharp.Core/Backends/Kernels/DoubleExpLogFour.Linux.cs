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
    private static class Centers
    {
        internal static readonly double[] Rows = new double[128 * 4];

        static Centers()
        {
            for (int i = 0; i < 128; i++)
            {
                double inv = LogReductionData.NaturalInverse[i], high = 1 / inv;
                Rows[4 * i] = inv;
                Rows[4 * i + 1] = LogReductionData.NaturalCenter[i];
                Rows[4 * i + 2] = high;
                Rows[4 * i + 3] = Math.FusedMultiplyAdd(-high, inv, 1) / inv;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static V LinuxLog(V value)
    {
        // Subtract the 0.6875 split with a bias of 1024 so the exponent
        // extraction is unsigned even for inputs below one.
        var tmp = value.AsInt64() + Vector256.Create(0x001a000000000000L);
        var z = ((tmp & Vector256.Create(0x000fffffffffffffL)) + Vector256.Create(0x3fe6000000000000L)).AsDouble();
        var k = Subtract(Or((tmp >>> 52).AsDouble(), D(4503599627370496.0)), D(4503599627371520.0));
        var idx = (tmp >>> 43) & Vector256.Create(508L);
        V a, b, c, d;
        fixed (double* rows = Centers.Rows)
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
        var h = Add(Multiply(k, D(0.6931471805598903)), center);
        var sum = Add(h, r);
        var lo = Add(Multiply(k, D(5.497923018708371e-14)), Add(Subtract(h, sum), r));
        lo = Add(Multiply(r2, D(-0.5000000000000001)), lo);
        var p = Add(Multiply(r, D(-0.2499999999622955)), D(0.33333333331825593));
        var q = Add(Multiply(r, D(-0.16667054827627667)), D(0.20000304511814496));
        return Add(sum, Add(Multiply(Multiply(r2, r), Add(Multiply(r2, q), p)), lo));
    }
}
