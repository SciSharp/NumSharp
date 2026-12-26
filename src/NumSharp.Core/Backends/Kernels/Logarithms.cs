using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels;

/// <summary>Dispatch for disjoint, fully overwritten real logarithm outputs.</summary>
internal static unsafe class Logarithms
{
    // Specialize the arithmetic at JIT time. A constant operation removes
    // all unrelated polynomials and branches from the inner loop.
    internal interface IOperation
    {
        static abstract UnaryOp Op { get; }
    }

    internal readonly struct Natural : IOperation { public static UnaryOp Op => UnaryOp.Log; }
    internal readonly struct Binary : IOperation { public static UnaryOp Op => UnaryOp.Log2; }
    internal readonly struct Common : IOperation { public static UnaryOp Op => UnaryOp.Log10; }
    internal readonly struct OnePlus : IOperation { public static UnaryOp Op => UnaryOp.Log1p; }

    internal static bool IsLog(UnaryOp op)
        => op is UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 or UnaryOp.Log1p;

    internal static bool Supported(UnaryOp op, NPTypeCode type)
    {
        if (type == NPTypeCode.Double && IsLog(op) && DoubleExpLogFour.SupportsLogarithm(op))
            return true;
        if (op == UnaryOp.Log10 && type == NPTypeCode.Single && Avx.IsSupported &&
            (Avx2.IsSupported && Fma.IsSupported || RuntimeInformation.RuntimeIdentifier == "linux-x64"))
            return Host.Common;
        if (!Avx2.IsSupported || !Fma.IsSupported) return false;
        if (type == NPTypeCode.Single)
        {
            if (op == UnaryOp.Log) return true;
            return op switch
            {
                UnaryOp.Log2 => Host.Binary,
                UnaryOp.Log10 => Host.Common,
                UnaryOp.Log1p => Host.OnePlus,
                _ => false
            };
        }
        return type == NPTypeCode.Double && IsLog(op) && Host.Double;
    }

    // Scalar libraries differ in reduction tables and how they round.
    // Include hard-to-round samples and both sides of one. Do not pay
    // for the comparison on platforms without the required intrinsics.
    private static class Host
    {
        internal static readonly bool Binary, Common, OnePlus, Double;

        static Host()
        {
            if (RuntimeInformation.RuntimeIdentifier is not ("linux-x64" or "win-x64")) return;
            Common = CheckSingle(UnaryOp.Log10);
            if (!Avx2.IsSupported || !Fma.IsSupported) return;
            Binary = CheckSingle(UnaryOp.Log2);
            OnePlus = CheckSingle(UnaryOp.Log1p);
            Double = OperatingSystem.IsLinux() && CheckDouble();
        }

        private static bool CheckSingle(UnaryOp op)
        {
            ReadOnlySpan<float> points =
            [
                1.0000019f, 1.0000026f, 1.0013423f, 1.0004929f, 1.0003263f, 1.0234531f, 1.0654571f, 1.0576524f,
                4.125f, 5.5f, 7.25f, 10f, 35.375f, 42.0625f, 100f, 127.5f
            ];
            float* input = stackalloc float[points.Length];
            float* output = stackalloc float[points.Length];
            for (int i = 0; i < points.Length; i++)
                input[i] = op == UnaryOp.Log1p ? points[i] - 1f : points[i];
            SingleLogarithm.Run(input, output, points.Length, op);
            for (int i = 0; i < points.Length; i++)
            {
                float x = input[i];
                float expected = op == UnaryOp.Log2 ? MathF.Log2(x) :
                    op == UnaryOp.Log10 ? MathF.Log10(x) : NDLog1pExpm1Math.Log1pF(x);
                if (output[i] != expected) return false;
            }
            return true;
        }

        private static bool CheckDouble()
        {
            ReadOnlySpan<double> points =
            [
                0.945, 0.75, 1.015625, 1.2189842053777464, 1.9971681986922252,
                5.8542581055566005, 9.129769800291289, 29.73200742934458,
                30.289585207258156, 50.289585207258156, 61.29352320371826,
                73.76081883942747, 98.28809767276427, 100, 1024, 129.2123
            ];
            double* output = stackalloc double[points.Length];
            fixed (double* input = points)
            {
                foreach (var op in new[] { UnaryOp.Log, UnaryOp.Log2, UnaryOp.Log10, UnaryOp.Log1p })
                {
                    DoubleLogarithm.Run(input, output, points.Length, op);
                    for (int i = 0; i < points.Length; i++)
                    {
                        double x = input[i];
                        double expected = op switch
                        {
                            UnaryOp.Log => Math.Log(x),
                            UnaryOp.Log2 => Math.Log2(x),
                            UnaryOp.Log10 => Math.Log10(x),
                            _ => NDLog1pExpm1Math.Log1p(x)
                        };
                        if (output[i] != expected) return false;
                    }
                }
            }
            return true;
        }
    }

    // Sample across the logical view before gathering. A prefix of tiny
    // values can hide a wide exponent range, and a positive prefix can
    // hide a long run of negatives. This only estimates the cost of
    // scalar repairs. Every SIMD lane still has its own checks.
    internal static bool Worthwhile<T>(T* src, long cols, long step, UnaryOp op,
        long rows = 1, long rowStep = 0) where T : unmanaged
    {
        if (typeof(T) == typeof(float) && op == UnaryOp.Log) return true;
        bool four = typeof(T) == typeof(double) && DoubleExpLogFour.SupportsLogarithm(op);
        bool unfused = four && !Fma.IsSupported;
        const int samples = 16;
        long spacing = cols / samples;
        // Vary the sampled lane even on power-of-two rows.
        if (four && spacing > 0 && (spacing & 1) == 0) --spacing;
        spacing *= step;
        bool bounded = op == UnaryOp.Log10 && !(OperatingSystem.IsLinux() && Avx512F.IsSupported) ||
                       op == UnaryOp.Log1p && OperatingSystem.IsWindows();
        float low = OperatingSystem.IsWindows() ? 4f : 0.5f;
        int rejected = 0;
        int nearMantissas = 0;
        for (int i = 0; i < samples; i++)
        {
            long at = i * spacing;
            if (rows > 1) at += (i * (rows - 1) / (samples - 1)) * rowStep;
            if (typeof(T) == typeof(float))
            {
                float x = ((float*)src)[at];
                float u = op == UnaryOp.Log1p ? 1f + x : x;
                if (!float.IsNormal(u) || u < 0 || (bounded && (u < low || u > 128) &&
                    !(op == UnaryOp.Log1p && u == 1f))) rejected++;
            }
            else
            {
                double x = ((double*)src)[at];
                double u = op == UnaryOp.Log1p ? 1.0 + x : x;
                if (!double.IsNormal(u) || u < 0) rejected++;
                else if (unfused && op == UnaryOp.Log10)
                {
                    long fraction = BitConverter.DoubleToInt64Bits(u) & 0x000fffffffffffffL;
                    double mantissa = BitConverter.Int64BitsToDouble(fraction | (u < 1 ? 0x3fe0000000000000L : 0x3ff0000000000000L));
                    // Near-one mantissas are common even far from one.
                    // Keep the SIMD path for scattered repairs, but avoid
                    // it for long runs of powers of two and their neighbors.
                    if (Math.Abs(mantissa - 1) < .066 && ++nearMantissas > 6) return false;
                }
                else if (unfused)
                {
                    if (Math.Abs(u - 1) < .066 && !(op == UnaryOp.Log1p && u == 1)) rejected++;
                }
                else if (op == UnaryOp.Log2)
                {
                    if (four ? u > .5 && u < 2 : Math.Abs(u - 1) < .0625) rejected++;
                }
                else if (four && op == UnaryOp.Log10 && Math.Abs(u - 1) < .0625) rejected++;
            }
            if (rejected > 3) return false;
        }
        return true;
    }

    internal static bool TryContiguous<T>(T* src, T* dst, long n, UnaryOp op) where T : unmanaged
    {
        if (!Worthwhile(src, n, 1, op)) return false;
        Run(src, dst, n, op);
        return true;
    }

    internal static void Run<T>(T* src, T* dst, long n, UnaryOp op) where T : unmanaged
    {
        if (typeof(T) == typeof(double) && DoubleExpLogFour.SupportsLogarithm(op))
        {
            double* x = (double*)src;
            double* y = (double*)dst;
            switch (op)
            {
                case UnaryOp.Log: DoubleExpLogFour.Log(x, y, n); break;
                case UnaryOp.Log2: DoubleExpLogFour.Log2(x, y, n); break;
                case UnaryOp.Log10: DoubleExpLogFour.Log10(x, y, n); break;
                case UnaryOp.Log1p: DoubleExpLogFour.Log1p(x, y, n); break;
            }
        }
        else if (typeof(T) == typeof(double))
            DoubleLogarithm.Run((double*)src, (double*)dst, n, op);
        else if (op == UnaryOp.Log)
            SingleLogarithm.Natural((float*)src, (float*)dst, n);
        else
            SingleLogarithm.Run((float*)src, (float*)dst, n, op);
    }
}
