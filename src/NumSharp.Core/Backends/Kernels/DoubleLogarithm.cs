// Coefficients and reduction tables follow Arm optimized-routines.
// See LogReductionData.cs for attribution and license.
using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;
using static NumSharp.Backends.Kernels.LogReductionData;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Reproduce the scalar FMA reduction on normal positive doubles.
/// Split the exponent at 0.6875 and reduce to log(1+r) using 128
/// intervals for log and 64 for log2. Each path preserves the order
/// of the scalar library's high and low terms. The AVX2 and AVX-512
/// loops are separate because the BCL has no common intrinsic-vector
/// interface across these target frameworks.
/// </summary>
internal static unsafe class DoubleLogarithm
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> D4(double x) => Vector256.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> D8(double x) => Vector512.Create(x);

    private static double Scalar(double x, UnaryOp op) => op switch
    {
        UnaryOp.Log => Math.Log(x),
        UnaryOp.Log2 => Math.Log2(x),
        UnaryOp.Log10 => Math.Log10(x),
        _ => NDLog1pExpm1Math.Log1p(x)
    };

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair(double* src, double* dst, uint mask, UnaryOp op)
    {
        for (; mask != 0; mask &= mask - 1)
        {
            int j = BitOperations.TrailingZeroCount(mask);
            dst[j] = Scalar(src[j], op);
        }
    }

    // Inputs are positive normal values outside the dedicated near-one
    // reduction. Share this rounding sequence with asinh and acosh.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<double> Natural8(Vector512<long> bits, double* inv, double* center)
    {
        var tmp = bits - Vector512.Create(0x3fe6000000000000L);
        var z = (bits - (tmp & Vector512.Create(-1L << 52))).AsDouble();
        var k = Vector512.ConvertToDouble(tmp >> 52);
        var index = (tmp >> 45) & Vector512.Create(127L);
        var inverse = Vector512.Create(Avx2.GatherVector256(inv, index.GetLower(), 8),
            Avx2.GatherVector256(inv, index.GetUpper(), 8));
        var offset = Vector512.Create(Avx2.GatherVector256(center, index.GetLower(), 8),
            Avx2.GatherVector256(center, index.GetUpper(), 8));
        var r = Avx512F.FusedMultiplyAdd(z, inverse, D8(-1));
        var r2 = r * r;
        var h = Avx512F.FusedMultiplyAdd(k, D8(0.6931471805598903), offset);
        var sum = h + r;
        var lo = Avx512F.FusedMultiplyAdd(k, D8(5.497923018708371e-14), (h - sum) + r);
        lo = Avx512F.FusedMultiplyAdd(r2, D8(-0.5000000000000001), lo);
        var p = Avx512F.FusedMultiplyAdd(r, D8(-0.2499999999622955), D8(0.33333333331825593));
        var q = Avx512F.FusedMultiplyAdd(r, D8(-0.16667054827627667), D8(0.20000304511814496));
        return sum + Avx512F.FusedMultiplyAdd(r2 * r, Avx512F.FusedMultiplyAdd(r2, q, p), lo);
    }

    internal static void Run(double* src, double* dst, long n, UnaryOp op)
    {
        switch (op)
        {
            case UnaryOp.Log: Run<Logarithms.Natural>(src, dst, n); break;
            case UnaryOp.Log2: Run<Logarithms.Binary>(src, dst, n); break;
            case UnaryOp.Log10: Run<Logarithms.Common>(src, dst, n); break;
            case UnaryOp.Log1p: Run<Logarithms.OnePlus>(src, dst, n); break;
            default: throw new ArgumentOutOfRangeException(nameof(op));
        }
    }

    private static void Run<TOp>(double* src, double* dst, long n) where TOp : struct, Logarithms.IOperation
    {
        if (Avx512F.IsSupported) Run8<TOp>(src, dst, n);
        else Run4<TOp>(src, dst, n);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> NearOne(Vector512<double> m)
    {
        var r = m - D8(1);
        var r2 = r * r;
        var r3 = r * r2;
        var a = Avx512F.FusedMultiplyAdd(r, D8(-0.24999999999998432), D8(0.3333333333333352));
        var b = Avx512F.FusedMultiplyAdd(r, D8(0.14285715076560868), D8(-0.16666666669929706));
        var c = Avx512F.FusedMultiplyAdd(r, D8(-0.10000486757818193), D8(0.11110712032936046));
        a = Avx512F.FusedMultiplyAdd(r2, D8(0.19999999999320328), a);
        b = Avx512F.FusedMultiplyAdd(r2, D8(-0.12499997863982555), b);
        c = Avx512F.FusedMultiplyAdd(r2, D8(0.09181994006195467), c);
        c = Avx512F.FusedMultiplyAdd(r3, D8(-0.08328363062289341), c);
        a = Avx512F.FusedMultiplyAdd(r3, Avx512F.FusedMultiplyAdd(r3, c, b), a);
        var split = Avx512F.FusedMultiplyAdd(r, D8(134217728), r);
        var high = Avx512F.FusedMultiplyAddNegated(r, D8(134217728), split);
        var low = r - high;
        var hi = Avx512F.FusedMultiplyAdd(high * high, D8(-0.5), r);
        var lo = Avx512F.FusedMultiplyAdd(high * high, D8(-0.5), r - hi);
        lo = Avx512F.FusedMultiplyAdd(low * D8(-0.5), r + high, lo);
        return hi + Avx512F.FusedMultiplyAdd(r3, a, lo);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run8<TOp>(double* src, double* dst, long n) where TOp : struct, Logarithms.IOperation
    {
        const int width = 8;
        var op = TOp.Op;
        bool plus = op == UnaryOp.Log1p;
        bool binary = op == UnaryOp.Log2;
        bool common = op == UnaryOp.Log10;
        long i = 0;
        fixed (double* inv = binary ? BinaryInverse : NaturalInverse, center = binary ? BinaryCenter : NaturalCenter)
        {
            for (; i <= n - width; i += width)
            {
                var x = Vector512.Load(src + i);
                // Here 1 + x rounds to 1 on both sides of zero.
                if (plus && Vector512.LessThanAll(Vector512.Abs(x).AsInt64(),
                    Vector512.Create(0x3c90000000000000L)))
                {
                    x.Store(dst + i);
                    continue;
                }
                var u = plus ? x + D8(1) : x;
                var bits = u.AsInt64();
                var invalid = Vector512.GreaterThan((bits - Vector512.Create(0x0010000000000000L)).AsUInt64(),
                    Vector512.Create(0x7fdfffffffffffffUL));
                Vector512<double> decade = default;
                if (common)
                {
                    // Compute log10(x) as a split multiple of log10(2)
                    // plus log(m) / log(10). Negative exponents use m < 1.
                    var exponent = (bits >> 52) - Vector512.Create(1023L);
                    exponent += exponent >>> 63;
                    decade = Vector512.ConvertToDouble(exponent);
                    bits -= exponent << 52;
                }

                // The host uses a separate series close to one.
                var delta = bits - Vector512.Create(binary ? 0x3feea4af00000000L : 0x3fee000000000000L);
                var close = Vector512.LessThan(delta.AsUInt64(), Vector512.Create(binary ? 0x210aa00000000UL : 0x3090000000000UL));
                uint retry = (uint)(invalid | close).ExtractMostSignificantBits();

                Vector512<double> y;
                if (binary)
                {
                    var tmp = bits - Vector512.Create(0x3fe6000000000000L);
                    var z = (bits - (tmp & Vector512.Create(-1L << 52))).AsDouble();
                    var k = Vector512.ConvertToDouble(tmp >> 52);
                    var index = (tmp >> 46) & Vector512.Create(63L);
                    var inverse = Vector512.Create(Avx2.GatherVector256(inv, index.GetLower(), 8),
                        Avx2.GatherVector256(inv, index.GetUpper(), 8));
                    var offset = Vector512.Create(Avx2.GatherVector256(center, index.GetLower(), 8),
                        Avx2.GatherVector256(center, index.GetUpper(), 8));
                    var r = Avx512F.FusedMultiplyAdd(z, inverse, D8(-1));
                    var r2 = r * r;
                    var baseValue = k + offset;
                    var hi = r * D8(1.4426950407214463);
                    var lo = Avx512F.FusedMultiplySubtract(r, D8(1.4426950407214463), hi);
                    lo = Avx512F.FusedMultiplyAdd(r, D8(1.6751713164886512e-10), lo);
                    var sum = baseValue + hi;
                    lo += (baseValue - sum) + hi;
                    var p = Avx512F.FusedMultiplyAdd(r, D8(0.4808983469629985), D8(-0.7213475204444882));
                    var q = Avx512F.FusedMultiplyAdd(r, D8(0.2885390073180969), D8(-0.36067375954075914));
                    var t = Avx512F.FusedMultiplyAdd(r, D8(0.2061202382173603), D8(-0.2404693555628422));
                    p = Avx512F.FusedMultiplyAdd(r2 * r2, t, Avx512F.FusedMultiplyAdd(r2, q, p));
                    y = sum + Avx512F.FusedMultiplyAdd(r2, p, lo);
                }
                else
                {
                    y = Natural8(bits, inv, center);
                    if (close != Vector512<ulong>.Zero)
                    {
                        y = Vector512.ConditionalSelect(close.AsDouble(), NearOne(Vector512.ConditionalSelect(close.AsDouble(), bits.AsDouble(), D8(1))), y);
                        retry = (uint)invalid.ExtractMostSignificantBits();
                    }
                    if (common)
                        y = (y * D8(0.4342944819032518) + decade * D8(3.694239077158931e-13))
                            + decade * D8(0.30102999566361177);
                    else if (plus)
                    {
                        y -= ((u - D8(1)) - x) / u;
                        y = Vector512.ConditionalSelect(Vector512.Equals(u, D8(1)), x, y);
                    }
                }
                y.Store(dst + i);
                if (retry != 0) Repair(src + i, dst + i, retry, op);
            }
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], op);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run4<TOp>(double* src, double* dst, long n) where TOp : struct, Logarithms.IOperation
    {
        const int width = 4;
        var op = TOp.Op;
        bool plus = op == UnaryOp.Log1p;
        bool binary = op == UnaryOp.Log2;
        bool common = op == UnaryOp.Log10;
        long i = 0;
        fixed (double* inv = binary ? BinaryInverse : NaturalInverse, center = binary ? BinaryCenter : NaturalCenter)
        {
            for (; i <= n - width; i += width)
            {
                var x = Vector256.Load(src + i);
                // Here 1 + x rounds to 1 on both sides of zero.
                if (plus && Vector256.LessThanAll(Vector256.Abs(x).AsInt64(),
                    Vector256.Create(0x3c90000000000000L)))
                {
                    x.Store(dst + i);
                    continue;
                }
                var u = plus ? x + D4(1) : x;
                var bits = u.AsInt64();
                var invalid = Vector256.GreaterThan((bits - Vector256.Create(0x0010000000000000L)).AsUInt64(),
                    Vector256.Create(0x7fdfffffffffffffUL));
                Vector256<double> decade = default;
                if (common)
                {
                    // Compute log10(x) as a split multiple of log10(2)
                    // plus log(m) / log(10). Negative exponents use m < 1.
                    // The sign is zero on every accepted lane.
                    var exponent = (bits >>> 52) - Vector256.Create(1023L);
                    exponent += exponent >>> 63;
                    decade = Vector256.ConvertToDouble(exponent);
                    bits -= exponent << 52;
                }

                // The host uses a separate series close to one.
                var delta = bits - Vector256.Create(binary ? 0x3feea4af00000000L : 0x3fee000000000000L);
                var close = Vector256.LessThan(delta.AsUInt64(), Vector256.Create(binary ? 0x210aa00000000UL : 0x3090000000000UL));
                uint retry = (uint)(invalid | close).ExtractMostSignificantBits();

                var tmp = bits - Vector256.Create(0x3fe6000000000000L);
                var z = (bits - (tmp & Vector256.Create(-1L << 52))).AsDouble();
                // AVX2 has no arithmetic shift on 64-bit lanes. .NET 8
                // otherwise spills and shifts all four lanes separately.
                // Flip the sign bit to bias the signed 12-bit exponent by
                // 2048, then remove the bias. The table index is unsigned.
                var biased = (tmp ^ Vector256.Create(long.MinValue)) >>> 52;
                var k = Vector256.ConvertToDouble(biased - Vector256.Create(2048L));
                var index = binary ? (tmp >>> 46) & Vector256.Create(63L) : (tmp >>> 45) & Vector256.Create(127L);
                var inverse = Avx2.GatherVector256(inv, index, 8);
                var offset = Avx2.GatherVector256(center, index, 8);
                var r = Fma.MultiplyAdd(z, inverse, D4(-1));
                var r2 = r * r;
                Vector256<double> y;
                if (binary)
                {
                    var baseValue = k + offset;
                    var hi = r * D4(1.4426950407214463);
                    var lo = Fma.MultiplySubtract(r, D4(1.4426950407214463), hi);
                    lo = Fma.MultiplyAdd(r, D4(1.6751713164886512e-10), lo);
                    var sum = baseValue + hi;
                    lo += (baseValue - sum) + hi;
                    var p = Fma.MultiplyAdd(r, D4(0.4808983469629985), D4(-0.7213475204444882));
                    var q = Fma.MultiplyAdd(r, D4(0.2885390073180969), D4(-0.36067375954075914));
                    var t = Fma.MultiplyAdd(r, D4(0.2061202382173603), D4(-0.2404693555628422));
                    p = Fma.MultiplyAdd(r2 * r2, t, Fma.MultiplyAdd(r2, q, p));
                    y = sum + Fma.MultiplyAdd(r2, p, lo);
                }
                else
                {
                    var h = Fma.MultiplyAdd(k, D4(0.6931471805598903), offset);
                    var sum = h + r;
                    var lo = Fma.MultiplyAdd(k, D4(5.497923018708371e-14), (h - sum) + r);
                    lo = Fma.MultiplyAdd(r2, D4(-0.5000000000000001), lo);
                    var p = Fma.MultiplyAdd(r, D4(-0.2499999999622955), D4(0.33333333331825593));
                    var q = Fma.MultiplyAdd(r, D4(-0.16667054827627667), D4(0.20000304511814496));
                    y = sum + Fma.MultiplyAdd(r2 * r, Fma.MultiplyAdd(r2, q, p), lo);
                    if (common)
                        y = (y * D4(0.4342944819032518) + decade * D4(3.694239077158931e-13))
                            + decade * D4(0.30102999566361177);
                    else if (plus)
                        y -= ((u - D4(1)) - x) / u;
                }
                y.Store(dst + i);
                if (retry != 0) Repair(src + i, dst + i, retry, op);
            }
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], op);
    }
}
