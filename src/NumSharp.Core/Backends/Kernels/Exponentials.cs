using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels;

/// <summary>
/// Exponential loops for disjoint, fully written outputs. A repaired lane
/// rereads the original input. The ufunc dispatcher handles out and where.
/// </summary>
// The ExpF polynomial follows Arm optimized-routines (expf_data).
// See LogReductionData.cs for the attribution and license.
internal static unsafe class Exponentials
{
    internal static bool IsExp(UnaryOp op) => op is UnaryOp.Exp or UnaryOp.Exp2 or UnaryOp.Expm1;

    internal static bool Supported(UnaryOp op, NPTypeCode type)
    {
        if (type == NPTypeCode.Double && op == UnaryOp.Exp2 && DoubleExpLogFour.SupportsExp2)
            return true;
        if (type == NPTypeCode.Double && op is UnaryOp.Exp or UnaryOp.Expm1 && DoubleExpLogFour.SupportsExp)
            return true;
        if (op == UnaryOp.Expm1 && Avx.IsSupported && !Avx512F.IsSupported && !Fma.IsSupported &&
            RuntimeInformation.RuntimeIdentifier == "linux-x64")
            return type == NPTypeCode.Single ? Host.Single : type == NPTypeCode.Double && Host.Double;
        if (!IsExp(op) || !Avx2.IsSupported || !Fma.IsSupported) return false;
        if (type == NPTypeCode.Single)
            return op != UnaryOp.Expm1 || Host.Single;
        return type == NPTypeCode.Double && (op == UnaryOp.Exp2 || Host.Double);
    }

    // The host exp, expf and pow reductions can differ even on x64.
    // Include bin midpoints and inputs that distinguish FMA ordering.
    private static class Host
    {
        internal static readonly bool Double = RuntimeInformation.RuntimeIdentifier == "linux-x64" && CheckDouble();
        internal static readonly bool Single = RuntimeInformation.RuntimeIdentifier is "win-x64" or "linux-x64" && CheckSingle();

        private static bool CheckDouble()
        {
            ReadOnlySpan<double> samples =
            [
                4.521515012961586, 7.600753878988677, 208.396324399052, -205.39629675819097,
                493.58203125000006, 119.05078125000004, -381.4257812500002, -155.70703125000009,
                6.292837139355409, 1.25, -1.75, 10, -256, 0.125, 3.14159, 0.49999999999999994
            ];
            double* output = stackalloc double[samples.Length];
            fixed (double* input = samples)
            {
                foreach (var op in Fma.IsSupported ? new[] { UnaryOp.Exp, UnaryOp.Exp2 } : new[] { UnaryOp.Expm1 })
                {
                    DoubleLoop(input, output, samples.Length, op);
                    for (int i = 0; i < samples.Length; i++)
                        if (output[i] != Scalar(input[i], op)) return false;
                }
            }
            return true;
        }

        private static bool CheckSingle()
        {
            ReadOnlySpan<float> samples =
            [
                3.8836566f, 3.9130042f, 1.25f, -1.75f, -8.75f, 9.5f, 0.46f, 3.14159f,
                -2.8125f, 1.0078125f, 2.875f, 4.21875f, 8.9375f, 7.28125f, 0.875f, -1.25f
            ];
            float* output = stackalloc float[samples.Length];
            fixed (float* input = samples)
            {
                Expm1Single(input, output, samples.Length);
                for (int i = 0; i < samples.Length; i++)
                    if (output[i] != NDLog1pExpm1Math.Expm1F(input[i])) return false;
            }
            return true;
        }
    }

    // Sample logical positions before gathering. The sample only estimates
    // the cost of exceptional lanes. Each vector independently checks them.
    internal static bool Worthwhile<T>(T* src, long cols, long step, UnaryOp op,
        long rows = 1, long rowStep = 0) where T : unmanaged
    {
        if (typeof(T) == typeof(float) && op != UnaryOp.Expm1) return true;
        bool binary = typeof(T) == typeof(double) && op == UnaryOp.Exp2;
        if (binary && (OperatingSystem.IsWindows() || !DoubleExpLogFour.SupportsExp2)) return true;
        // On AVX2 Windows gathering long float32 expm1 runs costs more
        // than the scalar loop outside the small-argument region.
        bool gathered = typeof(T) == typeof(float) && OperatingSystem.IsWindows() &&
                        !Avx512F.IsSupported && step != 1 && cols >= 512;
        bool four = binary || typeof(T) == typeof(double) && DoubleExpLogFour.SupportsExp;
        // An even spacing can sample the same lane of every repeated vector.
        long spacing = cols / 16;
        if (four && spacing > 0 && (spacing & 1) == 0) --spacing;
        int rejected = 0;
        for (int i = 0; i < 16; i++)
        {
            long at = i * spacing * step;
            if (rows > 1) at += (i * (rows - 1) / 15) * rowStep;
            double x = typeof(T) == typeof(float) ? ((float*)src)[at] : ((double*)src)[at];
            double limit = typeof(T) == typeof(float) ? (OperatingSystem.IsWindows() ? 16 : 86)
                : binary ? 736 : four ? DoubleExpLogFour.ExpLimit : 512;
            if (gathered) limit = SmallLimit;
            if (!(Math.Abs(x) < limit) ||
                (op == UnaryOp.Expm1 && !four && !(Avx512F.IsSupported && OperatingSystem.IsLinux()) && Math.Abs(x) >= SmallLimit && x >= -0.6931472 && x <= 0.4054652))
                if (++rejected > (four ? 3 : 5)) return false;
        }
        return true;
    }

    internal static bool TryRun<T>(T* src, T* dst, long n, UnaryOp op, bool first = true) where T : unmanaged
    {
        if (typeof(T) == typeof(double) && op is UnaryOp.Exp or UnaryOp.Expm1 && DoubleExpLogFour.SupportsExp)
        {
            if (op == UnaryOp.Exp) DoubleExpLogFour.Exp((double*)src, (double*)dst, n);
            else DoubleExpLogFour.Expm1((double*)src, (double*)dst, n);
            return true;
        }
        if (typeof(T) == typeof(double) && op == UnaryOp.Exp2)
        {
            double* x = (double*)src;
            if (DoubleExpLogFour.SupportsExp2)
            {
                // The original Windows loop can decline a block with
                // many exceptions, and is cheaper for tiny arguments.
                if (OperatingSystem.IsWindows() && (NeedsWideRange(x, n) ||
                    (n >= 4 && Vector256.LessThanAll(Vector256.Abs(Vector256.Load(x)), D4(1e-6)))))
                    return NDFloatMath.TryExp2Dense(x, (double*)dst, n, first);
                DoubleExpLogFour.Exp2(x, (double*)dst, n);
                return true;
            }
            // The older guarded reduction spans a wider exponent range.
            // Retain it on tiles where frequent repairs would dominate.
            if (!Host.Double || NeedsWideRange(x, n))
                return NDFloatMath.TryExp2Dense(x, (double*)dst, n, first);
        }
        if (typeof(T) == typeof(double))
            DoubleLoop((double*)src, (double*)dst, n, op);
        else if (op == UnaryOp.Expm1)
            Expm1Single((float*)src, (float*)dst, n);
        else
            SingleLoop((float*)src, (float*)dst, n, op == UnaryOp.Exp2);
        return true;
    }

    private static bool NeedsWideRange(double* src, long n)
    {
        int outside = 0;
        for (int i = 0; i < 16; i++)
            if (!(Math.Abs(src[i * (n / 16)]) < 736) && ++outside >= 2) return true;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SingleLoop(float* src, float* dst, long n, bool binary)
    {
        // Explicit ZMM on CPUs where the JIT defaults to 256-bit vectors.
        // Both widths use the existing NumPy-compatible polynomials.
        long i = 0;
        if (Avx512F.IsSupported)
            for (; i <= n - 16; i += 16)
            {
                var x = Vector512.Load(src + i);
                (binary ? NDFloatMath.Exp2Wide(x) : NDFloatMath.ExpWide(x)).Store(dst + i);
            }
        for (; i <= n - 8; i += 8)
        {
            var x = Vector256.Load(src + i);
            (binary ? NDFloatMath.Exp2Wide(x) : NDFloatMath.ExpWide(x)).Store(dst + i);
        }
        for (; i < n; i++) dst[i] = binary ? NDFloatMath.Exp2(src[i]) : NDFloatMath.Exp(src[i]);
    }

    private static double Scalar(double x, UnaryOp op) => op switch
    {
        UnaryOp.Exp => Math.Exp(x),
        UnaryOp.Exp2 => Math.Pow(2, x),
        _ => NDLog1pExpm1Math.Expm1(x)
    };

    // The no-reduction arm of Expm1Sun ends at this high-word boundary.
    private const double SmallLimit = 0.3465735912322998046875;

    private readonly struct Natural { }
    private readonly struct Binary { }
    private readonly struct MinusOne { }

    private static void DoubleLoop(double* src, double* dst, long n, UnaryOp op)
    {
        switch (op)
        {
            case UnaryOp.Exp: DoubleLoop<Natural>(src, dst, n); break;
            case UnaryOp.Exp2: DoubleLoop<Binary>(src, dst, n); break;
            case UnaryOp.Expm1:
#if NET8_0
                if (Avx512F.IsSupported && n is >= 512 and <= 2048 && SparseBand(src, n))
                {
                    ShortExpm1(src, dst, n);
                    break;
                }
#endif
                DoubleLoop<MinusOne>(src, dst, n);
                break;
            default: throw new ArgumentOutOfRangeException(nameof(op));
        }
    }

#if NET8_0
    // For short AVX-512 runs with few arguments near zero the .NET 8
    // loop spends more on a second polynomial than on scalar repairs.
    // Sampling only selects a loop. Both inspect every lane.
    private static bool SparseBand(double* src, long n)
    {
        var limit = D8(-NDLog1pExpm1Math.Expm1BandLow);
        var first = Vector512.LessThanOrEqual(Vector512.Abs(Vector512.Load(src)), limit);
        var middle = Vector512.LessThanOrEqual(Vector512.Abs(Vector512.Load(src + n / 2)), limit);
        var last = Vector512.LessThanOrEqual(Vector512.Abs(Vector512.Load(src + n - 8)), limit);
        return BitOperations.PopCount(first.ExtractMostSignificantBits() |
            (middle.ExtractMostSignificantBits() << 8) | (last.ExtractMostSignificantBits() << 16)) <= 3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ShortExpm1(double* src, double* dst, long n)
    {
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var x = Vector512.Load(src + i);
            var useExp = Vector512.LessThan(Vector512.Abs(x), D8(512)) &
                (Vector512.LessThan(x, D8(NDLog1pExpm1Math.Expm1BandLow)) |
                 Vector512.GreaterThan(x, D8(NDLog1pExpm1Math.Expm1BandHigh)));
            uint retry = (uint)(~useExp).ExtractMostSignificantBits();
            if (retry == 255)
            {
                // A change of distribution can invalidate the sample.
                Double8<MinusOne>(src + i, dst + i, n - i);
                return;
            }
            (NDFloatMath.ExpReduced(x & useExp) - D8(1)).Store(dst + i);
            if (retry != 0) Repair(src + i, dst + i, retry, UnaryOp.Expm1);
        }
        for (; i < n; i++) dst[i] = NDLog1pExpm1Math.Expm1(src[i]);
    }
#endif

    private static void DoubleLoop<T>(double* src, double* dst, long n) where T : struct
    {
        if (Avx512F.IsSupported) Double8<T>(src, dst, n);
        else Double4<T>(src, dst, n);
    }

    // For -ln(2) < x < ln(1.5), Expm1F narrows the double result
    // once. Approximate (expm1(x)-x)/x² with 12 Chebyshev nodes on
    // that interval (mpmath, 85 digits). Reserve 64 double ulps on
    // each side of a float midpoint for the original scalar kernel.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> SmallSingle(Vector512<double> x, out Vector512<double> retry)
    {
        var a = Avx512F.FusedMultiplyAdd(x, D8(1.4258650069756686e-10), D8(2.08341070235923e-9));
        var b = Avx512F.FusedMultiplyAdd(x, D8(2.505897151922812e-8), D8(2.7557645684119715e-7));
        var c = Avx512F.FusedMultiplyAdd(x, D8(2.7557310718136534e-6), D8(2.4801586721630615e-5));
        var d = Avx512F.FusedMultiplyAdd(x, D8(0.00019841269844943433), D8(0.0013888888889289552));
        var e = Avx512F.FusedMultiplyAdd(x, D8(0.008333333333333047), D8(0.0416666666666657));
        var f = Avx512F.FusedMultiplyAdd(x, D8(1.0 / 6), D8(0.5));
        var x2 = x * x;
        var x4 = x2 * x2;
        var p = Avx512F.FusedMultiplyAdd(x4, Avx512F.FusedMultiplyAdd(x2, a, b),
            Avx512F.FusedMultiplyAdd(x2, c, d));
        p = Avx512F.FusedMultiplyAdd(x4, p, Avx512F.FusedMultiplyAdd(x2, e, f));
        var y = Avx512F.FusedMultiplyAdd(x2, p, x);
        var bits = (y.AsInt64() + Vector512.Create(64L - (1L << 28))) & Vector512.Create(0x1fffffffL);
        retry = Vector512.LessThan(bits, Vector512.Create(129L)).AsDouble();
        return Vector512.ConditionalSelect(Vector512.Equals(x, Vector512<double>.Zero), x, y);
    }

    // Outside the band, round expf to float before the subtraction.
    // Splitting at the vector level lets mixed inputs retain both
    // rounding rules without a scalar call for every small lane.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MixedSingle(float* src, float* dst, long n)
    {
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var x = Avx512F.ConvertToVector512Double(Vector256.Load(src + i));
            var band = Vector512.GreaterThan(x, D8(NDLog1pExpm1Math.Expm1BandLowF)) &
                       Vector512.LessThan(x, D8(NDLog1pExpm1Math.Expm1BandHighF));
            var valid = Vector512.LessThan(Vector512.Abs(x), D8(86));
            Vector256<float> y = default;
            if (band.AsInt64() != Vector512.Create(-1L))
            {
                var exp = ExpF(x);
                // Multiplication by 32/log(2) can change the low bits
                // of the scalar reduction. Keep 64 double ulps clear
                // of the final expf midpoint, including x = 32.564632f.
                var bits = (exp.AsInt64() + Vector512.Create(64L - (1L << 28))) & Vector512.Create(0x1fffffffL);
                valid &= band | Vector512.GreaterThan(bits, Vector512.Create(128L)).AsDouble();
                y = Avx512F.ConvertToVector256Single(exp) - Vector256.Create(1f);
            }
            if (band != Vector512<double>.Zero)
            {
                var t = SmallSingle(x & band, out var uncertain);
                valid &= ~uncertain;
                y = Vector256.ConditionalSelect(Avx512F.ConvertToVector256Int32(band.AsInt64()).AsSingle(),
                    Avx512F.ConvertToVector256Single(t), y);
            }
            y.Store(dst + i);
            if ((~valid) != Vector512<double>.Zero)
                Repair(src + i, dst + i, (uint)(~valid).ExtractMostSignificantBits());
        }
        for (; i < n; i++) dst[i] = NDLog1pExpm1Math.Expm1F(src[i]);
    }

    private static void Expm1Single(float* src, float* dst, long n)
    {
        if (Avx512F.IsSupported && OperatingSystem.IsLinux()) MixedSingle(src, dst, n);
        else if (Avx512F.IsSupported) Single8(src, dst, n);
        else Single4(src, dst, n);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair(double* src, double* dst, uint mask, UnaryOp op)
    {
        for (; mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            dst[i] = Scalar(src[i], op);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void Repair(float* src, float* dst, uint mask)
    {
        for (; mask != 0; mask &= mask - 1)
        {
            int i = BitOperations.TrailingZeroCount(mask);
            dst[i] = NDLog1pExpm1Math.Expm1F(src[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> D4(double x) => Vector256.Create(x);

    // Mirror NDLog1pExpm1Math.Expm1Sun for k == 0. Do not fuse the
    // Horner steps. Float32 uses the same double result narrowed once.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Small(Vector256<double> x)
    {
        var half = x * D4(0.5);
        var h = x * half;
        var r = D4(4.00821782732936239552e-06) + h * D4(-2.01099218183624371326e-07);
        r = D4(-7.93650757867487942473e-05) + h * r;
        r = D4(1.58730158725481460165e-03) + h * r;
        r = D4(-3.33333333333331316428e-02) + h * r;
        r = D4(1) + h * r;
        var t = D4(3) - r * half;
        var e = h * ((r - t) / (D4(6) - x * t));
        return x - (x * e - h);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Double4<T>(double* src, double* dst, long n) where T : struct
    {
        bool binary = typeof(T) == typeof(Binary);
        bool minus = typeof(T) == typeof(MinusOne);
        var op = binary ? UnaryOp.Exp2 : minus ? UnaryOp.Expm1 : UnaryOp.Exp;
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var x = Vector256.Load(src + i);
            var abs = Vector256.Abs(x);
            if (minus && Vector256.LessThanAll(abs, D4(SmallLimit)))
            {
                // Avoid arithmetic on subnormals and preserve negative zero.
                var tiny = Vector256.LessThan(abs, D4(5.551115123125783e-17));
                if (tiny.AsInt64() == Vector256.Create(-1L))
                    x.Store(dst + i);
                else
                    Vector256.ConditionalSelect(tiny, x, Small(Vector256.AndNot(x, tiny))).Store(dst + i);
                continue;
            }
            // Outside the normal reduction interval the scalar library
            // rounds overflow and underflow on separate paths.
            var safe = Vector256.LessThan(abs, D4(binary ? 736 : 512));
            if (minus)
                safe &= Vector256.LessThan(x, D4(NDLog1pExpm1Math.Expm1BandLow)) |
                        Vector256.GreaterThan(x, D4(NDLog1pExpm1Math.Expm1BandHigh));
            // exp and exp2 round to one below 2^-54. Avoid feeding
            // subnormals to the reduction. Minus-one lanes are repaired.
            var reduced = Vector256.AndNot(x, Vector256.LessThan(abs, D4(5.551115123125783e-17)));
            var y = minus && !Fma.IsSupported
                ? DoubleHyperbolic.ExpAvx(reduced)
                : NDFloatMath.ExpReduced(reduced, binary);
            if (minus) y -= D4(1);
            y.Store(dst + i);
            uint retry = (uint)(~safe).ExtractMostSignificantBits();
            if (retry != 0) Repair(src + i, dst + i, retry, op);
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], op);
    }

    // The host expf inside expm1f differs from NumPy's float32 exp.
    // Use every fourth entry of the 128-bin exp table for 2^(k/32).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> ExpF(Vector256<double> x)
    {
        var z = x * D4(46.16624130844683);
        var shift = D4(6755399441055744.0);
        var rounded = z + shift;
        var k = rounded.AsInt64();
        var index = k & Vector256.Create(31L);
        var r = z - (rounded - shift);
        Vector256<double> h;
        fixed (double* table = NDFloatMath.Exp2High)
            h = Avx2.GatherVector256(table, index << 2, 8);
        h = (h.AsInt64() + ((k - index) << 47)).AsDouble();
        var p = Fma.MultiplyAdd(r, D4(1.6938359250920212e-06), D4(0.00023459809789509004));
        var q = Fma.MultiplyAdd(r, D4(0.021660849396613134), D4(1));
        return Fma.MultiplyAdd(p, r * r, q) * h;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Single4(float* src, float* dst, long n)
    {
        long i = 0;
        for (; i <= n - 4; i += 4)
        {
            var x = Vector128.Load(src + i);
            var a = Avx.ConvertToVector256Double(x);
            var abs = Vector256.Abs(a);
            if (Vector256.LessThanAll(abs, D4(SmallLimit)))
            {
                if (NDLog1pExpm1Math.UseWindowsUcrt)
                {
                    NDLog1pExpm1Math.WindowsBand(x).Store(dst + i);
                    continue;
                }
                var tiny = Vector256.LessThan(abs, D4(5.551115123125783e-17));
                if (tiny.AsInt64() == Vector256.Create(-1L))
                    x.Store(dst + i);
                else
                    Avx.ConvertToVector128Single(Vector256.ConditionalSelect(tiny, a, Small(a))).Store(dst + i);
                continue;
            }
            var safe = Vector256.LessThanOrEqual(a, D4(NDLog1pExpm1Math.Expm1BandLowF)) |
                       Vector256.GreaterThanOrEqual(a, D4(NDLog1pExpm1Math.Expm1BandHighF));
            Vector256<double> y;
            uint margin = 0;
            if (OperatingSystem.IsWindows())
            {
                // Windows expf may choose the other float at a midpoint.
                // Keep a 1/64-ulp guard on either side and use the original
                // routine outside the interval checked by enumeration.
                y = NDFloatMath.ExpReduced(a);
                var distance = (y.AsInt64() + Vector256.Create((1L << 23) - (1L << 28))) & Vector256.Create(0x1fffffffL);
                safe &= Vector256.GreaterThan(distance, Vector256.Create(1L << 24)).AsDouble() &
                        Vector256.LessThan(abs, D4(16));
            }
            else if (!Fma.IsSupported)
            {
                // AVX1 without FMA or gather. The 1/256-ulp margin
                // includes both expf and polynomial rounding errors.
                y = FloatTranscendentals.Exp(a);
                margin = FloatTranscendentals.Midpoints(y, 1L << 21);
                safe &= Vector256.LessThan(abs, D4(86));
            }
            else
            {
                y = ExpF(a);
                var bits = (y.AsInt64() + Vector256.Create(64L - (1L << 28))) & Vector256.Create(0x1fffffffL);
                safe &= Vector256.LessThan(abs, D4(86)) & Vector256.GreaterThan(bits, Vector256.Create(128L)).AsDouble();
            }
            // Round before subtracting one, just like MathF.Exp(x) - 1f.
            (Avx.ConvertToVector128Single(y) - Vector128.Create(1f)).Store(dst + i);
            uint retry = (uint)(~safe).ExtractMostSignificantBits() | margin;
            if (retry != 0) Repair(src + i, dst + i, retry);
        }
        for (; i < n; i++) dst[i] = NDLog1pExpm1Math.Expm1F(src[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> D8(double x) => Vector512.Create(x);

    // Mirror NDLog1pExpm1Math.Expm1Sun for k == 0. Do not fuse the
    // Horner steps. Float32 uses the same double result narrowed once.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> SmallCorrection(Vector512<double> x, out Vector512<double> h)
    {
        var half = x * D8(0.5);
        h = x * half;
        var r = D8(4.00821782732936239552e-06) + h * D8(-2.01099218183624371326e-07);
        r = D8(-7.93650757867487942473e-05) + h * r;
        r = D8(1.58730158725481460165e-03) + h * r;
        r = D8(-3.33333333333331316428e-02) + h * r;
        r = D8(1) + h * r;
        var t = D8(3) - r * half;
        return h * ((r - t) / (D8(6) - x * t));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> Small(Vector512<double> x)
    {
        var e = SmallCorrection(x, out var h);
        return x - (x * e - h);
    }

    // Match the original double kernel's k = -1, 0 and 1 reductions
    // without contracting any rounded products into an FMA.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> Band(Vector512<double> a)
    {
        var abs = Vector512.Abs(a);
        var shift = Vector512.GreaterThan(abs.AsInt64(), Vector512.Create(0x3fd62e42ffffffffL)).AsDouble();
        var sign = a & D8(-0.0);
        var hi = a - (shift & (D8(6.93147180369123816490e-01) | sign));
        var lo = shift & (D8(1.90821492927058770002e-10) | sign);
        var x = hi - lo;
        var c = (hi - x) - lo;
        var e = SmallCorrection(x, out var h);
        var direct = x - (x * e - h);
        e = (x * (e - c) - c) - h;
        var pos = Vector512.ConditionalSelect(Vector512.LessThan(x, D8(-0.25)),
            D8(-2) * (e - (x + D8(0.5))), D8(1) + D8(2) * (x - e));
        var scaled = Vector512.ConditionalSelect(Vector512.LessThan(a, D8(0)), D8(0.5) * (x - e) - D8(0.5), pos);
        return Vector512.ConditionalSelect(shift, scaled, direct);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Double8<T>(double* src, double* dst, long n) where T : struct
    {
        bool binary = typeof(T) == typeof(Binary);
        bool minus = typeof(T) == typeof(MinusOne);
        var op = binary ? UnaryOp.Exp2 : minus ? UnaryOp.Expm1 : UnaryOp.Exp;
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var x = Vector512.Load(src + i);
            var abs = Vector512.Abs(x);
            if (minus && Vector512.LessThanAll(abs, D8(SmallLimit)))
            {
                // Avoid arithmetic on subnormals and preserve negative zero.
                var tiny = Vector512.LessThan(abs, D8(5.551115123125783e-17));
                if (tiny.AsInt64() == Vector512.Create(-1L))
                    x.Store(dst + i);
                else
                    Vector512.ConditionalSelect(tiny, x, Small(Vector512.AndNot(x, tiny))).Store(dst + i);
                continue;
            }
            // Outside the normal reduction interval the scalar library
            // rounds overflow and underflow on separate paths.
            var safe = Vector512.LessThan(abs, D8(binary ? 736 : 512));
            // exp and exp2 round to one below 2^-54. Avoid feeding
            // subnormals to the reduction. Minus-one lanes are repaired.
            var reduced = Vector512.AndNot(x, Vector512.LessThan(abs, D8(5.551115123125783e-17)));
            Vector512<double> y;
            if (minus)
            {
                var band = Vector512.GreaterThanOrEqual(x, D8(NDLog1pExpm1Math.Expm1BandLow)) &
                           Vector512.LessThanOrEqual(x, D8(NDLog1pExpm1Math.Expm1BandHigh));
                y = band.AsInt64() == Vector512.Create(-1L) ? default : NDFloatMath.ExpReduced(reduced) - D8(1);
                if (band != Vector512<double>.Zero)
                {
                    var local = Band(band & reduced);
                    local = Vector512.ConditionalSelect(Vector512.LessThan(abs, D8(5.551115123125783e-17)), x, local);
                    y = Vector512.ConditionalSelect(band, local, y);
                }
            }
            else y = NDFloatMath.ExpReduced(reduced, binary);
            y.Store(dst + i);
            uint retry = (uint)(~safe).ExtractMostSignificantBits();
            if (retry != 0) Repair(src + i, dst + i, retry, op);
        }
        for (; i < n; i++) dst[i] = Scalar(src[i], op);
    }

    // Pack the 32 centers once for two register lookups on AVX-512.
    // Each permute reads the low four index bits. Bit four chooses the pair.
    private static class Centers
    {
        internal static readonly Vector512<double> A = Load(0), B = Load(8), C = Load(16), D = Load(24);

        private static Vector512<double> Load(int start)
        {
            Span<double> entries = stackalloc double[8];
            for (int i = 0; i < entries.Length; i++) entries[i] = NDFloatMath.Exp2High[4 * (start + i)];
            return Vector512.Create<double>(entries);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> ExpF(Vector512<double> x)
    {
        var z = x * D8(46.16624130844683);
        var shift = D8(6755399441055744.0);
        var rounded = z + shift;
        var k = rounded.AsInt64();
        var index = k & Vector512.Create(31L);
        var r = z - (rounded - shift);
        var lo = Avx512F.PermuteVar8x64x2(Centers.A, index, Centers.B);
        var hi = Avx512F.PermuteVar8x64x2(Centers.C, index, Centers.D);
        var h = Vector512.ConditionalSelect(Vector512.LessThan(index, Vector512.Create(16L)).AsDouble(), lo, hi);
        h = (h.AsInt64() + ((k - index) << 47)).AsDouble();
        var p = Avx512F.FusedMultiplyAdd(r, D8(1.6938359250920212e-06), D8(0.00023459809789509004));
        var q = Avx512F.FusedMultiplyAdd(r, D8(0.021660849396613134), D8(1));
        return Avx512F.FusedMultiplyAdd(p, r * r, q) * h;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Single8(float* src, float* dst, long n)
    {
        long i = 0;
        for (; i <= n - 8; i += 8)
        {
            var x = Vector256.Load(src + i);
            var a = Avx512F.ConvertToVector512Double(x);
            var abs = Vector512.Abs(a);
            if (Vector512.LessThanAll(abs, D8(SmallLimit)))
            {
                if (NDLog1pExpm1Math.UseWindowsUcrt)
                {
                    Vector256.Create(NDLog1pExpm1Math.WindowsBand(x.GetLower()),
                        NDLog1pExpm1Math.WindowsBand(x.GetUpper())).Store(dst + i);
                    continue;
                }
                var tiny = Vector512.LessThan(abs, D8(5.551115123125783e-17));
                if (tiny.AsInt64() == Vector512.Create(-1L))
                    x.Store(dst + i);
                else
                    Avx512F.ConvertToVector256Single(Vector512.ConditionalSelect(tiny, a, Small(a))).Store(dst + i);
                continue;
            }
            var safe = Vector512.LessThanOrEqual(a, D8(NDLog1pExpm1Math.Expm1BandLowF)) |
                       Vector512.GreaterThanOrEqual(a, D8(NDLog1pExpm1Math.Expm1BandHighF));
            Vector512<double> y;
            if (OperatingSystem.IsWindows())
            {
                // Windows expf may choose the other float at a midpoint.
                // Keep a 1/64-ulp guard on either side and use the original
                // routine outside the interval checked by enumeration.
                y = NDFloatMath.ExpReduced(a);
                var distance = (y.AsInt64() + Vector512.Create((1L << 23) - (1L << 28))) & Vector512.Create(0x1fffffffL);
                safe &= Vector512.GreaterThan(distance, Vector512.Create(1L << 24)).AsDouble() &
                        Vector512.LessThan(abs, D8(16));
            }
            else
            {
                y = ExpF(a);
                safe &= Vector512.LessThan(abs, D8(86));
            }
            // Round before subtracting one, just like MathF.Exp(x) - 1f.
            (Avx512F.ConvertToVector256Single(y) - Vector256.Create(1f)).Store(dst + i);
            uint retry = (uint)(~safe).ExtractMostSignificantBits();
            if (retry != 0) Repair(src + i, dst + i, retry);
        }
        for (; i < n; i++) dst[i] = NDLog1pExpm1Math.Expm1F(src[i]);
    }
}
