using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;
using static System.Runtime.Intrinsics.X86.Avx512F;
using V = System.Runtime.Intrinsics.Vector512<double>;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Single-precision angles and inverse hyperbolic functions. The SIMD
/// loop may revisit an input when narrowing is ambiguous. Use only
/// with disjoint outputs and the corresponding scalar math library.
/// </summary>
internal static unsafe partial class SingleAngles
{
    private enum Angle { Tan, Atan, Asin, Acos, Asinh, Acosh, Atanh, Atan2 }
    private interface IOp { static abstract Angle Mode { get; } }
    private readonly struct Tan : IOp { public static Angle Mode => Angle.Tan; }
    private readonly struct Atan : IOp { public static Angle Mode => Angle.Atan; }
    private readonly struct Asin : IOp { public static Angle Mode => Angle.Asin; }
    private readonly struct Acos : IOp { public static Angle Mode => Angle.Acos; }
    private readonly struct Asinh : IOp { public static Angle Mode => Angle.Asinh; }
    private readonly struct Acosh : IOp { public static Angle Mode => Angle.Acosh; }
    private readonly struct Atanh : IOp { public static Angle Mode => Angle.Atanh; }
    private readonly struct Atan2 : IOp { public static Angle Mode => Angle.Atan2; }

    // The ordinary results keep 24 of 53 significand bits. On Linux
    // the wide inverse angle guard covers 2048 binary64 ulps. UCRT can lie farther
    // from round-to-nearest. Its guard is 1/128 of a binary32 ulp.
    // Keep the two tangent kernels inside the tested interval [-8,8].
    private const long Halfway = 1L << 28;

    internal static bool Supports(UnaryOp op)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
            return (op is UnaryOp.Tan or UnaryOp.ATan) && Avx.IsSupported &&
                   RuntimeInformation.RuntimeIdentifier == "linux-x64" && Host.Tangents;
        return op switch
        {
            UnaryOp.Sin or UnaryOp.Cos => true,
            UnaryOp.Tan or UnaryOp.ATan => Host.Tangents,
            UnaryOp.ASin or UnaryOp.ACos => Wide,
            UnaryOp.Asinh or UnaryOp.Acosh or UnaryOp.Atanh => Wide || WindowsInverse.Supported,
            _ => false
        };
    }

    private static bool Wide => Avx512DQ.IsSupported && Host.Wide;
    internal static bool SupportsAtan2 => Wide;

    // UCRT and older libc implementations can differ by one or more
    // binary32 ulps from a narrowed double. Check diagnostic roundings
    // before enabling a path on each host.
    private static class Host
    {
        internal static readonly bool Tangents;
        internal static readonly bool Wide;

        static Host()
        {
            if (RuntimeInformation.RuntimeIdentifier == "win-x64")
            {
                Tangents = MathF.Tan(0.73431623f) == 0.90272075f &&
                    MathF.Tan(5.5501614f) == -0.9003781f &&
                    MathF.Atan(-0.34155107f) == -0.32912818f &&
                    MathF.Atan(0.41524503f) == 0.39357919f;
                return;
            }
            if (RuntimeInformation.RuntimeIdentifier != "linux-x64") return;
            ReadOnlySpan<float> probes = [0.27304873f, 0.46152827f, 0.5702355f, 0.73431623f, 0.76807785f, 0.34155107f, 0.41524503f, 0.14217883f, 0.945f, 0.3010722f];
            foreach (float x in probes)
                if (MathF.Tan(x) != (float)Math.Tan(x) || MathF.Atan(x) != (float)Math.Atan(x))
                    return;
            Tangents = true;
            foreach (float x in probes)
                if (MathF.Asin(x) != (float)Math.Asin(x) || MathF.Acos(x) != (float)Math.Acos(x) ||
                    MathF.Asinh(x) != (float)Math.Asinh(x) || MathF.Acosh(x + 1f) != (float)Math.Acosh(x + 1f) ||
                    MathF.Atanh(x) != (float)Math.Atanh(x) || MathF.Atan2(1f, x) != (float)Math.Atan2(1f, x))
                    return;
            Wide = true;
        }
    }

    internal static bool TryApply(float* src, float* dst, long n, UnaryOp op)
    {
        if (op is UnaryOp.Sin or UnaryOp.Cos)
        {
            NDFloatMath.SinCosDense(src, dst, n, op == UnaryOp.Cos);
            return true;
        }

        // Reject a block of out-of-domain data before doing a full
        // vector pass followed by a scalar repair for nearly every lane.
        if (n >= Vector256<float>.Count)
        {
            var sample = Vector256.Abs(Vector256.Load(src)).AsInt32();
            var limit = op switch
            {
                UnaryOp.ASin or UnaryOp.ACos => 0x3f800000,
                UnaryOp.Atanh => 0x3f7fffff,
                UnaryOp.Tan or UnaryOp.ATan => 0x41000000,
                _ => 0x7f7fffff
            };
            var outside = op == UnaryOp.Acosh
                ? Vector256.LessThan(Vector256.Load(src), Vector256.Create(1f)).AsInt32()
                : Vector256.GreaterThan(sample, Vector256.Create(limit));
            if (BitOperations.PopCount(outside.ExtractMostSignificantBits()) > 4) return false;
        }
        switch (op)
        {
            case UnaryOp.ASin: Run<Asin>(src, null, dst, n); break;
            case UnaryOp.ACos: Run<Acos>(src, null, dst, n); break;
            case UnaryOp.Asinh: InverseHyperbolic<Asinh>(src, dst, n); break;
            case UnaryOp.Acosh: InverseHyperbolic<Acosh>(src, dst, n); break;
            case UnaryOp.Atanh: InverseHyperbolic<Atanh>(src, dst, n); break;
            case UnaryOp.Tan:
                if (Avx512F.IsSupported) Tangent8(src, dst, n);
                else Tangent4<Tan>(src, dst, n);
                break;
            case UnaryOp.ATan:
                if (Wide) Run<Atan>(src, null, dst, n);
                else Tangent4<Atan>(src, dst, n);
                break;
            default: return false;
        }
        return true;
    }

    // NumPy HALF_arctan2 widens the arguments and rounds the answer
    // to float32 *before* narrowing to half. This intermediate rounding
    // is observable near a half midpoint. Keep NaNs and axis cases in
    // the exact scalar loop, including signalling NaN payloads.
    internal static void ApplyHalfAtan2(void* lhs, void* rhs, void* result, long* lhsStrides,
        long* rhsStrides, long* shape, int ndim, long count)
    {
        var y = (Half*)lhs;
        var x = (Half*)rhs;
        var dst = (Half*)result;
        long i = 0;
        if (count >= 128 && (y + count <= dst || dst + count <= y) && (x + count <= dst || dst + count <= x))
        {
            for (; i <= count - 8; i += 8)
            {
                var hy = Vector128.Load((ushort*)(y + i));
                var hx = Vector128.Load((ushort*)(x + i));
                var first = DirectILKernelGenerator.HalfWiden8V(hy);
                var second = DirectILKernelGenerator.HalfWiden8V(hx);
                var v = InvTan(ConvertToVector512Double(first), ConvertToVector512Double(second), true);
                var lower = (v.AsInt64() + Vector512.Create(128L - Halfway)) & Vector512.Create(2 * Halfway - 1);
                var mask = (uint)Vector512.LessThan(lower, Vector512.Create(257L)).ExtractMostSignificantBits();
                var mag = Vector128.Create((ushort)0x7fff);
                var last = Vector128.Create((ushort)0x7bff);
                var bad = Vector128.GreaterThan(hy & mag, last) | Vector128.GreaterThan(hx & mag, last) |
                          Vector128.Equals(hx & mag, Vector128<ushort>.Zero);
                mask |= bad.ExtractMostSignificantBits();
                DirectILKernelGenerator.HalfNarrow8V(ConvertToVector256Single(v)).Store((ushort*)(dst + i));
                for (; mask != 0; mask &= mask - 1)
                {
                    long at = i + BitOperations.TrailingZeroCount(mask);
                    dst[at] = DirectILKernelGenerator.ATan2HalfNumPy(y[at], x[at]);
                }
            }
        }
        for (; i < count; i++) dst[i] = DirectILKernelGenerator.ATan2HalfNumPy(y[i], x[i]);
    }

    internal static void ApplyAtan2(void* lhs, void* rhs, void* result, long* lhsStrides,
        long* rhsStrides, long* shape, int ndim, long count)
    {
        var y = (float*)lhs;
        var x = (float*)rhs;
        var dst = (float*)result;
        if (count >= 128 && (y + count <= dst || dst + count <= y) && (x + count <= dst || dst + count <= x))
            Run<Atan2>(y, x, dst, count);
        else
            for (long i = 0; i < count; i++) dst[i] = MathF.Atan2(y[i], x[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tangent4<T>(float* input, float* dst, long n) where T : struct, IOp
    {
        var one = Vector256.Create(1d);
        // Repair results close to a binary32 midpoint with the scalar host function.
        long guard = OperatingSystem.IsLinux() ? 128L : 1L << 22;
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var src = Vector128.Load(input + i);
            var x = Avx.ConvertToVector256Double(src);
            Vector256<double> result;
            if (T.Mode == Angle.Atan)
            {
                // Map the three intervals to |r| <= tan(pi/8).
                // The polynomial approximates atan(sqrt(t))/sqrt(t)
                // at twelve Chebyshev nodes in [0, tan(pi/8)^2].
                var a = Vector256.Abs(x);
                var small = Vector256.LessThan(a, Vector256.Create(0.41421356237309503));
                var large = Vector256.GreaterThan(a, Vector256.Create(2.414213562373095));
                var p = Vector256.ConditionalSelect(small, a, Vector256.ConditionalSelect(large, -one, a - one));
                var q = Vector256.ConditionalSelect(small, one, Vector256.ConditionalSelect(large, a, a + one));
                var r = p / q;
                var offset = Vector256.ConditionalSelect(small, Vector256<double>.Zero, Vector256.ConditionalSelect(large, Vector256.Create(Math.PI / 2), Vector256.Create(Math.PI / 4)));
                var t = r * r;
                var c1 = FloatTranscendentals.MulAdd(t, Vector256.Create(-0.017805397205419446), Vector256.Create(0.03796525745386593));
                var c2 = FloatTranscendentals.MulAdd(t, Vector256.Create(-0.05035102456601552), Vector256.Create(0.05846878297330872));
                var c3 = FloatTranscendentals.MulAdd(t, Vector256.Create(-0.06662951813629191), Vector256.Create(0.07692045330902225));
                var c4 = FloatTranscendentals.MulAdd(t, Vector256.Create(-0.09090896809064027), Vector256.Create(0.11111110744919658));
                var c5 = FloatTranscendentals.MulAdd(t, Vector256.Create(-0.14285714279250245), Vector256.Create(0.19999999999940893));
                var c6 = FloatTranscendentals.MulAdd(t, Vector256.Create(-0.3333333333333312), one);
                var t2 = t * t;
                var t4 = t2 * t2;
                var poly = FloatTranscendentals.MulAdd(t4, FloatTranscendentals.MulAdd(t4, FloatTranscendentals.MulAdd(t2, c1, c2), FloatTranscendentals.MulAdd(t2, c3, c4)), FloatTranscendentals.MulAdd(t2, c5, c6));
                result = FloatTranscendentals.MulAdd(r, poly, offset) | (x & Vector256.Create(-0d));
            }
            else
            {
                // Reduce by the nearest multiple of pi/2, using the low
                // bit of the biased rounded integer for the reciprocal.
                // The [4/5] Padé approximant to tan(r)/r in r squared
                // comes from the Taylor coefficients through r^18.
                var magic = Vector256.Create(6755399441055744d);
                var multiple = FloatTranscendentals.MulAdd(x, Vector256.Create(2 / Math.PI), magic);
                // For |x| <= 8, |k| <= 5. The high pi/2 constant has
                // three trailing zero bits, so k times it is exact even
                // on AVX hosts without a fused multiply-add.
                var k = multiple - magic;
                var r = FloatTranscendentals.MulAdd(k, Vector256.Create(-Math.PI / 2), x);
                r = FloatTranscendentals.MulAdd(k, Vector256.Create(-6.123233995736766e-17), r);
                var t = r * r;
                var p = FloatTranscendentals.MulAdd(t, Vector256.Create(8.400421197118823e-08), Vector256.Create(-3.9313971202516095e-05));
                var q = FloatTranscendentals.MulAdd(t, Vector256.Create(-1.5273493085670588e-09), Vector256.Create(2.2681137232220826e-06));
                p = FloatTranscendentals.MulAdd(t, p, Vector256.Create(0.0043343653250774));
                q = FloatTranscendentals.MulAdd(t, q, Vector256.Create(-0.00048159614723082214));
                p = FloatTranscendentals.MulAdd(t, p, Vector256.Create(-0.14035087719298245));
                q = FloatTranscendentals.MulAdd(t, q, Vector256.Create(0.02889576883384933));
                p = r * FloatTranscendentals.MulAdd(t, p, one);
                q = FloatTranscendentals.MulAdd(t, q, Vector256.Create(-0.47368421052631576));
                q = FloatTranscendentals.MulAdd(t, q, one);
                // Use the low bit as a floating blend mask on AVX1.
                var odd = (multiple.AsInt64() << 63).AsDouble();
                result = Avx.BlendVariable(p, -q, odd) / Avx.BlendVariable(q, p, odd);
            }
            uint repair;
            if (Avx2.IsSupported)
            {
                var bits = (result.AsInt64() + Vector256.Create(guard - Halfway)) & Vector256.Create(2 * Halfway - 1);
                repair = (uint)Vector256.LessThan(bits, Vector256.Create(2 * guard + 1)).ExtractMostSignificantBits();
            }
            else
                repair = FloatTranscendentals.Midpoints(result, 2048);
            repair |= Vector128.GreaterThan(Vector128.Abs(src).AsInt32(), Vector128.Create(0x41000000)).ExtractMostSignificantBits();
            Avx.ConvertToVector128Single(result).Store(dst + i);
            for (; repair != 0; repair &= repair - 1)
            {
                int j = BitOperations.TrailingZeroCount(repair);
                dst[i + j] = T.Mode == Angle.Atan ? MathF.Atan(input[i + j]) : MathF.Tan(input[i + j]);
            }
        }
        for (; i < n; i++) dst[i] = T.Mode == Angle.Atan ? MathF.Atan(input[i]) : MathF.Tan(input[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Tangent8(float* input, float* dst, long n)
    {
        var one = Vector512.Create(1d);
        // Repair results close to a binary32 midpoint with the scalar host function.
        long guard = OperatingSystem.IsLinux() ? 128L : 1L << 22;
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var src = Vector256.Load(input + i);
            var x = Avx512F.ConvertToVector512Double(src);
            Vector512<double> result;
            // Reduce by the nearest multiple of pi/2, using the low
            // bit of the biased rounded integer for the reciprocal.
            // The [4/5] Padé approximant to tan(r)/r in r squared
            // comes from the Taylor coefficients through r^18.
            var magic = Vector512.Create(6755399441055744d);
            var multiple = Avx512F.FusedMultiplyAdd(x, Vector512.Create(2 / Math.PI), magic);
            var k = multiple - magic;
            var r = Avx512F.FusedMultiplyAdd(k, Vector512.Create(-Math.PI / 2), x);
            r = Avx512F.FusedMultiplyAdd(k, Vector512.Create(-6.123233995736766e-17), r);
            var t = r * r;
            var p = Avx512F.FusedMultiplyAdd(t, Vector512.Create(8.400421197118823e-08), Vector512.Create(-3.9313971202516095e-05));
            var q = Avx512F.FusedMultiplyAdd(t, Vector512.Create(-1.5273493085670588e-09), Vector512.Create(2.2681137232220826e-06));
            p = Avx512F.FusedMultiplyAdd(t, p, Vector512.Create(0.0043343653250774));
            q = Avx512F.FusedMultiplyAdd(t, q, Vector512.Create(-0.00048159614723082214));
            p = Avx512F.FusedMultiplyAdd(t, p, Vector512.Create(-0.14035087719298245));
            q = Avx512F.FusedMultiplyAdd(t, q, Vector512.Create(0.02889576883384933));
            p = r * Avx512F.FusedMultiplyAdd(t, p, one);
            q = Avx512F.FusedMultiplyAdd(t, q, Vector512.Create(-0.47368421052631576));
            q = Avx512F.FusedMultiplyAdd(t, q, one);
            var odd = Vector512.Equals((multiple.AsInt64() & Vector512.Create(1L)), Vector512.Create(1L)).AsDouble();
            result = Vector512.ConditionalSelect(odd, -q, p) / Vector512.ConditionalSelect(odd, p, q);
            var bits = (result.AsInt64() + Vector512.Create(guard - Halfway)) & Vector512.Create(2 * Halfway - 1);
            uint repair = (uint)Vector512.LessThan(bits, Vector512.Create(2 * guard + 1)).ExtractMostSignificantBits();
            repair |= Vector256.GreaterThan(Vector256.Abs(src).AsInt32(), Vector256.Create(0x41000000)).ExtractMostSignificantBits();
            Avx512F.ConvertToVector256Single(result).Store(dst + i);
            for (; repair != 0; repair &= repair - 1)
            {
                int j = BitOperations.TrailingZeroCount(repair);
                dst[i + j] = MathF.Tan(input[i + j]);
            }
        }
        for (; i < n; i++) dst[i] = MathF.Tan(input[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double v) => Vector512.Create(v);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V F(V x, V y, V z) => FusedMultiplyAdd(x, y, z);

    private static float Scalar<T>(float x, float b) where T : struct, IOp => T.Mode switch
    {
        Angle.Asin => MathF.Asin(x),
        Angle.Acos => MathF.Acos(x),
        Angle.Asinh => MathF.Asinh(x),
        Angle.Acosh => MathF.Acosh(x),
        Angle.Atanh => MathF.Atanh(x),
        Angle.Atan => MathF.Atan(x),
        _ => MathF.Atan2(x, b)
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Inverse(V x, bool cosine)
    {
        // Both asin and acos use the same small argument.
        // asin(x) = pi/2 - 2 asin(sqrt((1-x)/2)) for x >= 1/2.
        // Interpolate asin(sqrt(t))/sqrt(t) at 10 Chebyshev nodes
        // in [0,1/4]. For acos near 1, keep the small result directly.
        V a = Vector512.Abs(x);
        V z = F(a, D(-0.5), D(0.5));
        V t = Vector512.Min(a * a, z);
        V s = Sqrt(z);
        V t2 = t * t, t4 = t2 * t2;
        V p0 = F(t, D(0.03194399638410843), D(-0.0028563505336838967));
        V p1 = F(t, D(0.018638508213446328), D(0.016472738109361944));
        V p2 = F(t, D(0.022472629272259407), D(0.030375046838709736));
        V p3 = F(t, D(0.044643126897073435), D(0.07499999467531561));
        V p4 = F(t, D(0.16666666670723188), D(0.9999999999999493));
        V p = F(t4, F(t4, p0, F(t2, p1, p2)), F(t2, p3, p4));
        V small = Vector512.LessThan(a, D(0.5));
        if (cosine)
        {
            V high = Vector512.ConditionalSelect(Vector512.LessThan(x, V.Zero), D(Math.PI), V.Zero);
            V r = Vector512.ConditionalSelect(small, -x, (s + s) ^ (x & D(-0.0)));
            return F(p, r, Vector512.ConditionalSelect(small, D(Math.PI / 2), high));
        }
        V k = Vector512.ConditionalSelect(small, a, -(s + s));
        return F(p, k, Vector512.AndNot(D(Math.PI / 2), small)) | (x & D(-0.0));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V InvTan(V y, V x, bool binary)
    {
        // Subtract an exact multiple of pi/4 before the division.
        // This avoids overflow of y/x and keeps the series argument
        // in the same interval as the four-lane atan kernel.
        V a = Vector512.Abs(y), b = Vector512.Abs(x);
        V small = Vector512.LessThan(a, b * D(0.41421356237309503));
        V large = Vector512.GreaterThan(a, b * D(2.414213562373095));
        V num = Vector512.ConditionalSelect(small, a, Vector512.ConditionalSelect(large, -b, a - b));
        V den = Vector512.ConditionalSelect(small, b, Vector512.ConditionalSelect(large, a, a + b));
        V r = num / den;
        V offset = Vector512.AndNot(Vector512.ConditionalSelect(large, D(Math.PI / 2), D(Math.PI / 4)), small);
        V t = r * r, t2 = t * t, t4 = t2 * t2;
        // atan(sqrt(t))/sqrt(t) at nine Chebyshev nodes on [0, 3-2 sqrt(2)].
        V c0 = F(t, D(0.030662440370424447), D(-0.05874505621307831));
        V c1 = F(t, D(0.07563703551915192), D(-0.09078392072943424));
        V c2 = F(t, D(0.11110385046148014), D(-0.14285690423839287));
        V c3 = F(t, D(0.19999999604891977), D(-0.33333333330803444));
        var poly = F(t, F(t4, F(t2, c0, c1), F(t2, c2, c3)), D(0.9999999999999732));
        var v = F(r, poly, offset);
        if (binary) v = Vector512.ConditionalSelect(Vector512.LessThan(x, V.Zero), D(Math.PI) - v, v);
        return v | (y & D(-0.0));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Log(V u)
    {
        // Write u = 2^e z with z in [sqrt(1/2),sqrt(2)).
        // log(z) = 2 atanh((z-1)/(z+1)). The series argument has
        // magnitude at most 0.172. Use six Chebyshev nodes in t².
        var k = (u.AsInt64() - Vector512.Create(0x3fe6a09e667f3bcdL)) & Vector512.Create(-1L << 52);
        V z = (u.AsInt64() - k).AsDouble();
        V e = Avx512DQ.ConvertToVector512Double(Vector512.ShiftRightArithmetic(k, 52));
        V t = (z - D(1)) / (z + D(1));
        V t2 = t * t, t4 = t2 * t2;
        var a = F(t2, D(0.19608095639753054), D(0.2217424991007749));
        var b = F(t2, D(0.28572166145875727), D(0.3999999489183238));
        var c = F(t2, D(0.6666666667957926), D(1.9999999999999472));
        var p = F(t4, F(t4, a, b), c);
        return F(e, D(0.6931471805599453), p * t);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V InvHyp(V x, Angle op)
    {
        var a = Vector512.Abs(x);
        // Evaluate the defining log identities in double precision.
        // The product of two binary32 inputs cannot overflow this type.
        var u = op == Angle.Atanh ? (D(1) + a) / (D(1) - a) : a + Sqrt(F(a, a, D(op == Angle.Acosh ? -1 : 1)));
        var r = Log(u);
        if (op == Angle.Atanh) r *= D(0.5);
        if (op != Angle.Acosh)
        {
            r |= (x & D(-0d));
            // Both odd functions round to x below 2^-12. This also
            // avoids cancellation when the log argument rounds to one.
            r = Vector512.ConditionalSelect(Vector512.LessThan(a, D(1.0 / 4096)), x, r);
        }
        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Run<T>(float* src, float* right, float* dst, long n) where T : struct, IOp
    {
        var op = T.Mode;
        bool angle = op == Angle.Atan2;
        bool inverse = op is Angle.Asin or Angle.Acos;
        bool atan = angle || op == Angle.Atan;
        long guard = inverse || atan ? 2048L : 1L << 16;
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var orig = Vector256.Load(src + i);
            V x = ConvertToVector512Double(orig);
            var b = angle ? Vector256.Load(right + i) : Vector256.Create(1f);
            V v = inverse ? Inverse(x, op == Angle.Acos)
                : atan ? InvTan(x, ConvertToVector512Double(b), angle)
                : InvHyp(x, op);
            // There are 29 low significand bits beyond a normal float.
            // Use a wider guard for the conditioning of log near one.
            var lower = (v.AsInt64() + Vector512.Create(guard - Halfway)) & Vector512.Create(2 * Halfway - 1);
            uint m = (uint)Vector512.LessThan(lower, Vector512.Create(2 * guard + 1)).ExtractMostSignificantBits();
            var abs = Vector256.Abs(orig).AsInt32();
            var bad = op == Angle.Acosh
                ? Vector256.GreaterThan((orig.AsInt32() - Vector256.Create(0x3f800000)).AsUInt32(), Vector256.Create(0x3fffffffu)).AsInt32()
                : Vector256.GreaterThan(abs, Vector256.Create(inverse ? 0x3f800000 : op == Angle.Atanh ? 0x3f7fffff : 0x7f7fffff));
            if (angle)
            {
                bad |= Vector256.GreaterThan((Vector256.Abs(b).AsInt32() - Vector256.Create(1)).AsUInt32(), Vector256.Create(0x7f7ffffeu)).AsInt32();

                m |= (uint)Vector512.LessThan(Vector512.Abs(v), D(1.1754943508222875e-38)).ExtractMostSignificantBits();
            }
            m |= bad.ExtractMostSignificantBits();
            ConvertToVector256Single(v).Store(dst + i);
            for (; m != 0; m &= m - 1)
            {
                int j = BitOperations.TrailingZeroCount(m);
                dst[i + j] = Scalar<T>(src[i + j], angle ? right[i + j] : 0f);
            }
        }
        for (; i < n; i++) dst[i] = Scalar<T>(src[i], angle ? right[i] : 0f);
    }
}
