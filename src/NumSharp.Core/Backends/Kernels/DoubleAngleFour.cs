using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static System.Runtime.Intrinsics.X86.Avx;
using V = System.Runtime.Intrinsics.Vector256<double>;

namespace NumSharp.Backends.Kernels;

/// <summary>Four independent angles on a unit-stride run with a fresh destination.</summary>
internal static unsafe partial class DoubleAngleFour
{
    internal static bool UnfusedLinux => Avx.IsSupported && !Fma.IsSupported &&
        RuntimeInformation.RuntimeIdentifier == "linux-x64";

    private static bool WindowsFma => Avx2.IsSupported && Fma.IsSupported &&
        RuntimeInformation.RuntimeIdentifier == "win-x64";

    internal static bool WindowsArc => WindowsFma && WindowsHost.Arc;
    internal static bool WindowsTan => WindowsFma && WindowsHost.Tangent;

    // A runtime or a CRT can disable contraction independently. Probe actual
    // results, including cases where the final fused operation changes a bit.
    private static class WindowsHost
    {
        internal static readonly bool Arc = CheckArc();
        internal static readonly bool Tangent = CheckTangent();

        private static bool CheckArc()
        {
            ReadOnlySpan<double> probes =
            [
                0.35248800616361575, -0.6052702980140552, -0.3804498293346026, 0.546106370885906,
                0.3576781029615914, 0.5770391428736221, -0.507983009101815, 0.7667734565989921,
                -0.5, 0.5, 0.9999999999999999, 0.984375
            ];
            foreach (double x in probes)
                if (WindowsInverse(D(x), false, out _).GetElement(0) != Math.Asin(x) ||
                    WindowsInverse(D(x), true, out _).GetElement(0) != Math.Acos(x)) return false;
            return true;
        }

        private static bool CheckTangent()
        {
            ReadOnlySpan<double> probes =
            [
                0.6582549206146991, 0.4540726119869009, -0.6789549013073357, -0.33521291132507286,
                5.8295839508454526, 5.374763129406562, 0.43553469547963614, 0.9809707927992545,
                -2.19582177785905, 5.838768144699696, 0.731, -2.305
            ];
            foreach (double x in probes)
                if (WindowsTangent(D(x), out _).GetElement(0) != Math.Tan(x)) return false;
            return true;
        }
    }

    internal static bool SupportsCircular => UnfusedLinux && TrigHost.LinuxCircularMatches ||
        WindowsFma && TrigHost.WindowsCircularMatches;
    internal static bool SupportsAtan => UnfusedLinux && TrigHost.LinuxAtanMatches ||
        WindowsFma && TrigHost.WindowsAtanMatches;

    private static class TrigHost
    {
        internal static readonly bool WindowsCircularMatches = WindowsFma && CheckWindows(false);
        internal static readonly bool WindowsAtanMatches = WindowsFma && CheckWindows(true);
        internal static readonly bool LinuxCircularMatches = UnfusedLinux && DoubleAsin.Supported &&
            Math.Sin(6.2791226432314335) == -0.004062652772289353 &&
            Math.Cos(0.22837298448352633) == 0.9740360290753524 &&
            Math.Cos(0.6639573635869935) == 0.7875597256077059;
        internal static readonly bool LinuxAtanMatches = UnfusedLinux && DoubleAsin.Supported &&
            Math.Atan(2.7981453644103116) == 1.2275624626533725 &&
            Math.Atan(2.6551887535747087) == 1.2106052121676527;

        private static bool CheckWindows(bool atan)
        {
            ReadOnlySpan<double> probes =
            [
                .22837298448352633, -.7346227963531036, .64212511941051, .555743627931583,
                .6639573635869935, -.7228317585521314, 1.4, 3.9, -.3749129233765012, 2.7981453644103116,
                2.6551887535747087, .35248800616361575, 1.234375, 1.770257460234502, 5.342908743586435
            ];
            foreach (double x in probes)
            {
                if (atan)
                {
                    if (WindowsAtan(D(x), out _).GetElement(0) != Math.Atan(x)) return false;
                }
                else if (WindowsCircular(D(x), false, out _).GetElement(0) != Math.Sin(x) ||
                         WindowsCircular(D(x), true, out _).GetElement(0) != Math.Cos(x)) return false;
            }
            return true;
        }
    }

    private readonly struct ArcSine { }
    private readonly struct ArcCosine { }
    private readonly struct ArcTangent { }
    private readonly struct Sine { }
    private readonly struct Cosine { }
    private readonly struct Tangent { }

    internal static bool Sin(double* input, double* output, long count, bool first) =>
        Run<Sine>(input, output, count, first);

    internal static bool Cos(double* input, double* output, long count, bool first) =>
        Run<Cosine>(input, output, count, first);

    internal static bool Atan(double* input, double* output, long count, bool first) =>
        Run<ArcTangent>(input, output, count, first);

    internal static bool Asin(double* input, double* output, long count, bool first) =>
        Run<ArcSine>(input, output, count, first);

    internal static bool Acos(double* input, double* output, long count, bool first) =>
        Run<ArcCosine>(input, output, count, first);

    internal static bool Tan(double* input, double* output, long count, bool first) =>
        Run<Tangent>(input, output, count, first);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double x) => Vector256.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Abs(V x) => AndNot(D(-0.0), x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Binade(V magnitude) => And((magnitude.AsInt64() - Vector256.Create(1L)).AsDouble(),
        Vector256.Create(0x7ff0000000000000L).AsDouble());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Select(V test, V yes, V no) => BlendVariable(no, yes, test);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Compute<T>(V x, out V valid) where T : struct
    {
        if (typeof(T) == typeof(ArcTangent))
            return OperatingSystem.IsWindows() ? WindowsAtan(x, out valid) : LinuxAtan(x, out valid);
        if (typeof(T) == typeof(Sine) || typeof(T) == typeof(Cosine))
            return OperatingSystem.IsWindows()
                ? WindowsCircular(x, typeof(T) == typeof(Cosine), out valid)
                : LinuxCircular(x, typeof(T) == typeof(Cosine), out valid);
        if (typeof(T) == typeof(Tangent))
            return OperatingSystem.IsWindows() ? WindowsTangent(x, out valid) : LinuxTangent(x, out valid);
        return OperatingSystem.IsWindows()
            ? WindowsInverse(x, typeof(T) == typeof(ArcCosine), out valid)
            : LinuxInverse(x, typeof(T) == typeof(ArcCosine), out valid);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Scalar<T>(double x) where T : struct =>
        typeof(T) == typeof(Sine) ? Math.Sin(x) :
        typeof(T) == typeof(Cosine) ? Math.Cos(x) :
        typeof(T) == typeof(ArcTangent) ? Math.Atan(x) :
        typeof(T) == typeof(Tangent) ? Math.Tan(x) :
        typeof(T) == typeof(ArcCosine) ? Math.Acos(x) : Math.Asin(x);

    // Finish a tile in vectors before crossing into scalar libm. Alternating
    // the two on every vector is particularly costly on AVX-only .NET 8.
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool Run<T>(double* input, double* output, long count, bool first) where T : struct
    {
        if (first)
        {
            if (count < 32) return false;
            V a = Abs(LoadVector256(input)), b = Abs(LoadVector256(input + 4));
            bool tangent = typeof(T) == typeof(Tangent);
            bool circular = typeof(T) == typeof(Sine) || typeof(T) == typeof(Cosine);
            // A tiny circular run would send every vector through the
            // scalar repair loop. Let the original contiguous kernel do it
            // directly. Both hosts also have a cheap small tangent.
            double small = tangent ? .625 : circular || !OperatingSystem.IsWindows() ? .001 : 1e-6;
            if (MoveMask(CompareLessThan(Max(a, b), D(small))) == 15) return false;
            if (typeof(T) == typeof(ArcSine))
            {
                // Repetition of an entire vector can still mix intervals.
                // Check each magnitude against the same element.
                V value = D(a.GetElement(0));
                if (MoveMask(And(CompareEqual(a, value), CompareEqual(b, value))) == 15) return false;
            }
            bool arc = typeof(T) == typeof(ArcSine) || typeof(T) == typeof(ArcCosine);
            var bound = D(arc ? 1 : typeof(T) == typeof(ArcTangent) && OperatingSystem.IsWindows() ? 1e15 : 8);
            int inside = MoveMask(CompareLessThan(a, bound)) | (MoveMask(CompareLessThan(b, bound)) << 4);
            // A mix of large-argument reductions and ordinary values can
            // cost more to repair than a single pass through scalar libm.
            bool requireAll = circular || (tangent && !OperatingSystem.IsWindows());
            if (requireAll ? inside != 255 : BitOperations.PopCount((uint)inside) < 6)
                return false;

            if (circular && OperatingSystem.IsWindows() && MoveMask(CompareLessThan(Max(a, b), D(.6875))) == 15)
            {
                long prefix = WindowsDirectPrefix(input, output, count, typeof(T) == typeof(Cosine));
                input += prefix;
                output += prefix;
                count -= prefix;
                first = false;
            }
        }

        const int blocks = 16;
        uint* masks = stackalloc uint[blocks];
        long i = 0;
        for (; i <= count - 32;)
        {
            int length = (int)Math.Min(blocks, (count - i) / 32);
            uint any = 0;
            for (int block = 0; block < length; block++)
            {
                long at = i + 32 * block;
                uint mask = 0;
                for (int j = 0; j < 32; j += 4)
                {
                    var y = Compute<T>(LoadVector256(input + at + j), out var valid);
                    Store(output + at + j, y);
                    mask |= (uint)(15 ^ MoveMask(valid)) << j;
                }
                masks[block] = mask;
                any |= mask;
            }
            if (any != 0)
            {
                if (first && i == 0)
                {
                    // Near multiples of pi/4 a circular reduction can need
                    // libm in most lanes. Sample two blocks before committing.
                    int retries = BitOperations.PopCount(masks[0]);
                    if (length > 1 && (typeof(T) == typeof(Sine) || typeof(T) == typeof(Cosine) ||
                        (typeof(T) == typeof(Tangent) && !OperatingSystem.IsWindows())))
                    {
                        if (retries + BitOperations.PopCount(masks[1]) >= 32) return false;
                    }
                    else if (retries >= 24) return false;
                }
                Repair<T>(input + i, output + i, masks, length);
            }
            i += 32 * length;
        }

        for (; i < count; i++) output[i] = Scalar<T>(input[i]);
        return true;
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void Repair<T>(double* src, double* dst, uint* masks, int length) where T : struct
    {
        for (int block = 0; block < length; block++)
            for (uint mask = masks[block]; mask != 0; mask &= mask - 1)
            {
                int at = block * 32 + BitOperations.TrailingZeroCount(mask);
                dst[at] = Scalar<T>(src[at]);
            }
    }
}
