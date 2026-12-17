using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Utilities;

namespace NumSharp.Backends.Kernels
{
    internal static unsafe partial class CloseScan
    {
        // Four consecutive complex128 values occupy two vectors of interleaved doubles.
        // The scan consumes them in physical order and produces either bytes or an all reduction.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool ScanComplex(Complex* x, Complex* y, long n, double rtol, double atol,
                                        bool equalNan, byte* output)
        {
            long i = 0;
            // FMA implies AVX. NumPy uses one rounding for ratio² + 1.
            if (Fma.IsSupported)
            {
                var relative = Vector256.Create(rtol);
                var absolute = Vector256.Create(atol);
                var infinity = Vector256.Create(double.PositiveInfinity);
                for (; i <= n - 4; i += 4)
                {
                    var x0 = Avx.LoadVector256((double*)(x + i));
                    var x1 = Avx.LoadVector256((double*)(x + i + 2));
                    var y0 = Avx.LoadVector256((double*)(y + i));
                    var y1 = Avx.LoadVector256((double*)(y + i + 2));

                    // Exact equality wins even for infinities or invalid tolerances.
                    var eq0 = Vector256.Equals(x0, y0);
                    var eq1 = Vector256.Equals(x1, y1);
                    if (Avx.MoveMask(eq0 & eq1) == 15)
                    {
                        if (output != null) Unsafe.WriteUnaligned(output + i, 0x01010101u);
                        continue;
                    }

                    var d0 = Vector256.Abs(x0 - y0);
                    var d1 = Vector256.Abs(x1 - y1);
                    y0 = Vector256.Abs(y0);
                    y1 = Vector256.Abs(y1);

                    // Use the full scalar rule for NaNs, infinities and overflow in either
                    // subtraction. Infinite distance can pass an infinite tolerance.
                    var finite = Vector256.LessThan(d0, infinity) & Vector256.LessThan(d1, infinity)
                               & Vector256.LessThan(y0, infinity) & Vector256.LessThan(y1, infinity);
                    if (Avx.MoveMask(finite) != 15)
                    {
                        if (!ScanComplexScalar(x, y, i, i + 4, rtol, atol, equalNan, output)) return false;
                        continue;
                    }

                    // Unpack gives lanes 0,2,1,3. Keep that order through the comparison.
                    var exact = Avx.UnpackLow(eq0, eq1) & Avx.UnpackHigh(eq0, eq1);
                    var distance = FiniteMagnitude(d0, d1);
                    var reference = FiniteMagnitude(y0, y1);
                    // The multiply and add are separate NumPy ufuncs, each rounded once.
                    var scaled = Avx.Multiply(relative, reference);
                    var tolerance = Avx.Add(absolute, scaled);
                    var matches = exact | Vector256.LessThanOrEqual(distance, tolerance);
                    uint bits = (uint)Avx.MoveMask(matches);
                    if (output == null)
                    {
                        if (bits != 15) return false;
                    }
                    else
                    {
                        bits = (bits & 9u) | ((bits & 2u) << 1) | ((bits & 4u) >> 1);
                        Unsafe.WriteUnaligned(output + i, (uint)DirectILKernelGenerator.SpreadBitsToBytes(bits));
                    }
                }
            }
            return ScanComplexScalar(x, y, i, n, rtol, atol, equalNan, output);
        }

        // The finite part of NDComplexMath.Abs, NumPy's simd_cabsolute_f64. Both inputs
        // already have their sign bits cleared. Only the ratio squared plus one is fused.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<double> FiniteMagnitude(Vector256<double> lo, Vector256<double> hi)
        {
            var re = Avx.UnpackLow(lo, hi);
            var im = Avx.UnpackHigh(lo, hi);
            var larger = Avx.Max(re, im);
            var smaller = Avx.Min(re, im);
            var denominator = Avx.BlendVariable(larger, Vector256.Create(1d), Vector256.Equals(larger, Vector256<double>.Zero));
            var ratio = smaller / denominator;
            return Avx.Sqrt(Fma.MultiplyAdd(ratio, ratio, Vector256.Create(1d))) * larger;
        }

        // Complex.IsNaN excludes (infinity, NaN). NumPy tests the components independently.
        private static bool HasNaN(Complex z) => double.IsNaN(z.Real) || double.IsNaN(z.Imaginary);

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool ScanComplexScalar(Complex* x, Complex* y, long start, long end,
                                        double rtol, double atol, bool equalNan, byte* output)
        {
            for (long i = start; i < end; i++)
            {
                Complex a = x[i], b = y[i];
                // NaN in either component marks the whole element. Only b needs to be finite.
                bool match = a == b ||
                    (equalNan && HasNaN(a) && HasNaN(b)) ||
                    (double.IsFinite(b.Real) && double.IsFinite(b.Imaginary)
                     && NDComplexMath.Abs(a - b) <= atol + rtol * NDComplexMath.Abs(b));
                if (output != null) output[i] = match ? (byte)1 : (byte)0;
                else if (!match) return false;
            }
            return true;
        }
    }
}
