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
/// Float32 logarithms for fresh outputs. The scalar log2f and Linux
/// logf reductions have 16 centers. The other paths narrow a double
/// estimate only outside the host's ambiguous rounding region.
/// </summary>
internal static unsafe class SingleLogarithm
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> D4(double x) => Vector256.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> D8(double x) => Vector512.Create(x);

    private static float Scalar(float x, UnaryOp op) => op switch
    {
        UnaryOp.Log2 => MathF.Log2(x),
        UnaryOp.Log10 => MathF.Log10(x),
        _ => NDLog1pExpm1Math.Log1pF(x)
    };

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair(float* src, float* dst, uint mask, UnaryOp op)
    {
        for (; mask != 0; mask &= mask - 1)
        {
            int j = BitOperations.TrailingZeroCount(mask);
            dst[j] = Scalar(src[j], op);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Natural(float* src, float* dst, long n)
    {
        // NumPy's own float32 log polynomial differs from the scalar
        // library used inside log1p. Keep its NaN and subnormal handling.
        long i = 0;
        if (Avx512F.IsSupported)
            for (; i <= n - 16; i += 16)
                NDFloatMath.LogPositive(Vector512.Load(src + i)).Store(dst + i);
        for (; i <= n - 8; i += 8)
            NDFloatMath.LogPositive(Vector256.Load(src + i)).Store(dst + i);
        for (; i < n; i++) dst[i] = NDFloatMath.Log(src[i]);
    }

    // The official host functions can round differently from a true
    // logarithm rounded to float. Around a midpoint (bit 28 of the 29
    // discarded bits), restore with MathF. Windows accepts [4,128] with
    // a 1/128-float-ulp guard. Linux log10f accepts [0.5,128] with a
    // 1024-double-ulp guard. The wide Linux loop also covers the
    // other positive normal floats. Other libraries use scalar math.
    internal static void Run(float* src, float* dst, long n, UnaryOp op)
    {
        switch (op)
        {
            case UnaryOp.Log2: Run<Logarithms.Binary>(src, dst, n); break;
            case UnaryOp.Log10:
                if (Avx512F.IsSupported) Run8<Logarithms.Common>(src, dst, n);
                else if (Avx2.IsSupported && Fma.IsSupported) Run4<Logarithms.Common>(src, dst, n);
                else FloatTranscendentals.Log10(src, dst, n);
                break;
            case UnaryOp.Log1p: Run<Logarithms.OnePlus>(src, dst, n); break;
            default: throw new ArgumentOutOfRangeException(nameof(op));
        }
    }

    private static void Run<TOp>(float* src, float* dst, long n) where TOp : struct, Logarithms.IOperation
    {
        if (Avx512F.IsSupported) Run8<TOp>(src, dst, n);
        else Run4<TOp>(src, dst, n);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run8<TOp>(float* src, float* dst, long n) where TOp : struct, Logarithms.IOperation
    {
        const int width = 8;
        var op = TOp.Op;
        bool windows = OperatingSystem.IsWindows();
        bool armNatural = !windows && op == UnaryOp.Log1p;
        bool plus = op == UnaryOp.Log1p;
        bool binary = op == UnaryOp.Log2;
        long i = 0;
        fixed (double* inv = NaturalSingleInverse, center = binary ? BinarySingleCenter : NaturalSingleCenter)
        {
            for (; i <= n - width; i += width)
            {
                var x = Vector256.Load(src + i);
                // Here 1 + x rounds to 1 on both sides of zero.
                if (plus && Vector256.LessThanAll(Vector256.Abs(x).AsInt32(),
                    Vector256.Create(0x33000000)))
                {
                    x.Store(dst + i);
                    continue;
                }
                var u = plus ? x + Vector256.Create(1f) : x;
                var bits = u.AsInt32();
                var tmp = bits - Vector256.Create(0x3f330000);
                var key = (tmp >> 19) & Vector256.Create(15);
                var z = (bits - (tmp & Vector256.Create(-1 << 23))).AsSingle();
                var k = Avx512F.ConvertToVector512Double(tmp >> 23);
                var index = Avx512F.ConvertToVector512Int64(key);
                var inverse = Avx512F.PermuteVar8x64x2(Vector512.Load(inv), index, Vector512.Load(inv + 8));
                var offset = Avx512F.PermuteVar8x64x2(Vector512.Load(center), index, Vector512.Load(center + 8));
                var r = Avx512F.FusedMultiplyAdd(Avx512F.ConvertToVector512Double(z), inverse, D8(-1));
                var r2 = r * r;
                Vector512<double> y;
                uint retry;
                if (binary || armNatural)
                {
                    var h = binary ? k + offset : Avx512F.FusedMultiplyAdd(k, D8(0.6931471805599453), offset);
                    var p = Avx512F.FusedMultiplyAdd(r, D8(binary ? 0.4811247078767291 : 0.333456765744066),
                        D8(binary ? -0.7213476299867769 : -0.4999997485802103));
                    p = Avx512F.FusedMultiplyAdd(r2, D8(binary ? -0.36051725506874704 : -0.25089342214237154), p);
                    var hi = binary ? Avx512F.FusedMultiplyAdd(r, D8(1.4426950186867042), h) : r + h;
                    y = Avx512F.FusedMultiplyAdd(r2, p, hi);
                    retry = Vector256.GreaterThan((bits - Vector256.Create(0x00800000)).AsUInt32(),
                        Vector256.Create(0x7effffffu)).ExtractMostSignificantBits();
                }
                else
                {
                    // A double precision log1p(r) series for small |r|. Only round
                    // to single here when the host rounding test accepts the lane.
                    var p = Avx512F.FusedMultiplyAdd(r, D8(1.0 / 9), D8(-1.0 / 8));
                    var q = Avx512F.FusedMultiplyAdd(r, D8(1.0 / 7), D8(-1.0 / 6));
                    var a = Avx512F.FusedMultiplyAdd(r, D8(1.0 / 5), D8(-1.0 / 4));
                    var b = Avx512F.FusedMultiplyAdd(r, D8(1.0 / 3), D8(-0.5));
                    var t = Avx512F.FusedMultiplyAdd(r2 * r2, Avx512F.FusedMultiplyAdd(r2, p, q), Avx512F.FusedMultiplyAdd(r2, a, b));
                    var h = Avx512F.FusedMultiplyAdd(k, D8(0.6931471805599453), offset);
                    y = h + Avx512F.FusedMultiplyAdd(r2, t, r);
                    if (!plus) y *= D8(0.4342944819032518);
                    long guard = windows ? 1L << 22 : 1024;
                    var distance = (y.AsInt64() + Vector512.Create(guard - (1L << 28))) & Vector512.Create(0x1fffffffL);
                    retry = (uint)Vector512.LessThan(distance, Vector512.Create(2 * guard + 1)).ExtractMostSignificantBits();
                    retry |= Vector256.GreaterThan((bits - Vector256.Create(windows ? 0x40800000 : 0x00800000)).AsUInt32(),
                        Vector256.Create(windows ? 0x02800000u : 0x7effffffu)).ExtractMostSignificantBits();
                }
                var result = Avx512F.ConvertToVector256Single(y);
                if (plus)
                {
                    result -= ((u - Vector256.Create(1f)) - x) / u;
                    result = Vector256.ConditionalSelect(Vector256.Equals(u, Vector256.Create(1f)), x, result);
                }
                result.Store(dst + i);
                if (retry != 0) Repair(src + i, dst + i, retry, op);
            }
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], op);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run4<TOp>(float* src, float* dst, long n) where TOp : struct, Logarithms.IOperation
    {
        const int width = 4;
        var op = TOp.Op;
        bool windows = OperatingSystem.IsWindows();
        bool armNatural = !windows && op == UnaryOp.Log1p;
        bool plus = op == UnaryOp.Log1p;
        bool binary = op == UnaryOp.Log2;
        long i = 0;
        fixed (double* inv = NaturalSingleInverse, center = binary ? BinarySingleCenter : NaturalSingleCenter)
        {
            for (; i <= n - width; i += width)
            {
                var x = Vector128.Load(src + i);
                // Here 1 + x rounds to 1 on both sides of zero.
                if (plus && Vector128.LessThanAll(Vector128.Abs(x).AsInt32(),
                    Vector128.Create(0x33000000)))
                {
                    x.Store(dst + i);
                    continue;
                }
                var u = plus ? x + Vector128.Create(1f) : x;
                var bits = u.AsInt32();
                var tmp = bits - Vector128.Create(0x3f330000);
                var key = (tmp >> 19) & Vector128.Create(15);
                var z = (bits - (tmp & Vector128.Create(-1 << 23))).AsSingle();
                var k = Avx.ConvertToVector256Double(tmp >> 23);
                var inverse = Avx2.GatherVector256(inv, key, 8);
                var offset = Avx2.GatherVector256(center, key, 8);
                var r = Fma.MultiplyAdd(Avx.ConvertToVector256Double(z), inverse, D4(-1));
                var r2 = r * r;
                Vector256<double> y;
                uint retry;
                if (binary || armNatural)
                {
                    var h = binary ? k + offset : Fma.MultiplyAdd(k, D4(0.6931471805599453), offset);
                    var p = Fma.MultiplyAdd(r, D4(binary ? 0.4811247078767291 : 0.333456765744066),
                        D4(binary ? -0.7213476299867769 : -0.4999997485802103));
                    p = Fma.MultiplyAdd(r2, D4(binary ? -0.36051725506874704 : -0.25089342214237154), p);
                    var hi = binary ? Fma.MultiplyAdd(r, D4(1.4426950186867042), h) : r + h;
                    y = Fma.MultiplyAdd(r2, p, hi);
                    retry = Vector128.GreaterThan((bits - Vector128.Create(0x00800000)).AsUInt32(),
                        Vector128.Create(0x7effffffu)).ExtractMostSignificantBits();
                }
                else
                {
                    // A double precision log1p(r) series for small |r|. Only round
                    // to single here when the host rounding test accepts the lane.
                    var p = Fma.MultiplyAdd(r, D4(1.0 / 9), D4(-1.0 / 8));
                    var q = Fma.MultiplyAdd(r, D4(1.0 / 7), D4(-1.0 / 6));
                    var a = Fma.MultiplyAdd(r, D4(1.0 / 5), D4(-1.0 / 4));
                    var b = Fma.MultiplyAdd(r, D4(1.0 / 3), D4(-0.5));
                    var t = Fma.MultiplyAdd(r2 * r2, Fma.MultiplyAdd(r2, p, q), Fma.MultiplyAdd(r2, a, b));
                    var h = Fma.MultiplyAdd(k, D4(0.6931471805599453), offset);
                    y = h + Fma.MultiplyAdd(r2, t, r);
                    if (!plus) y *= D4(0.4342944819032518);
                    long guard = windows ? 1L << 22 : 1024;
                    var distance = (y.AsInt64() + Vector256.Create(guard - (1L << 28))) & Vector256.Create(0x1fffffffL);
                    retry = (uint)Vector256.LessThan(distance, Vector256.Create(2 * guard + 1)).ExtractMostSignificantBits();
                    retry |= Vector128.GreaterThan((bits - Vector128.Create(windows ? 0x40800000 : 0x3f000000)).AsUInt32(), Vector128.Create(windows ? 0x02800000u : 0x04000000u)).ExtractMostSignificantBits();
                }
                var result = Avx.ConvertToVector128Single(y);
                if (plus)
                {
                    result -= ((u - Vector128.Create(1f)) - x) / u;
                    result = Vector128.ConditionalSelect(Vector128.Equals(u, Vector128.Create(1f)), x, result);
                }
                result.Store(dst + i);
                if (retry != 0) Repair(src + i, dst + i, retry, op);
            }
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], op);
    }
}
