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

    private readonly struct Sine { }
    private readonly struct Cosine { }
    private readonly struct Tangent { }

    internal static bool Asin(double* input, double* output, long count, bool first) =>
        Run<Sine>(input, output, count, first);

    internal static bool Acos(double* input, double* output, long count, bool first) =>
        Run<Cosine>(input, output, count, first);

    internal static bool Tan(double* input, double* output, long count, bool first) =>
        Run<Tangent>(input, output, count, first);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V D(double x) => Vector256.Create(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Abs(V x) => AndNot(D(-0.0), x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Select(V test, V yes, V no) => BlendVariable(no, yes, test);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static V Compute<T>(V x, out V valid) where T : struct
    {
        if (typeof(T) == typeof(Tangent))
            return OperatingSystem.IsWindows() ? WindowsTangent(x, out valid) : LinuxTangent(x, out valid);
        return OperatingSystem.IsWindows()
            ? WindowsInverse(x, typeof(T) == typeof(Cosine), out valid)
            : LinuxInverse(x, typeof(T) == typeof(Cosine), out valid);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Scalar<T>(double x) where T : struct =>
        typeof(T) == typeof(Tangent) ? Math.Tan(x) :
        typeof(T) == typeof(Cosine) ? Math.Acos(x) : Math.Asin(x);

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
            // A predictable small interval favors scalar libm on the unfused
            // host. Windows also has a cheap direct tangent for small inputs.
            double small = tangent ? 0.625 : OperatingSystem.IsWindows() ? 1e-6 : 0.001;
            if (MoveMask(CompareLessThan(Max(a, b), D(small))) == 15) return false;
            if (typeof(T) == typeof(Sine))
            {
                // Repetition of an entire vector can still mix intervals.
                // Check each magnitude against the same element.
                V value = D(a.GetElement(0));
                if (MoveMask(And(CompareEqual(a, value), CompareEqual(b, value))) == 15) return false;
            }
            var bound = D(tangent ? 8 : 1);
            int inside = MoveMask(CompareLessThan(a, bound)) | (MoveMask(CompareLessThan(b, bound)) << 4);
            // The unfused tangent already needs a compensated quotient.
            // Paying for additional large-argument reductions loses its gain.
            if (tangent && !OperatingSystem.IsWindows() ? inside != 255 : BitOperations.PopCount((uint)inside) < 6)
                return false;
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
                    // Near multiples of pi/4 the unfused reduction can need
                    // libm in most lanes. Sample two blocks before committing.
                    int retries = BitOperations.PopCount(masks[0]);
                    if (typeof(T) == typeof(Tangent) && !OperatingSystem.IsWindows() && length > 1)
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
