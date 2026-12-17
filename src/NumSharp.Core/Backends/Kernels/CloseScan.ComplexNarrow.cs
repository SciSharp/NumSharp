using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    internal static unsafe partial class CloseScan
    {
        private readonly partial struct ComplexLoop
        {
            // A float16/32 reference rounds the tolerance twice in its own precision.
            // A weak complex literal on either side also makes the distance float32.
            [SkipLocalsInit]
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            private bool ScanNarrow(byte* x, byte* y, byte* dst, long sx, long sy, long sd, long count)
            {
                if (Avx2.IsSupported && Fma.IsSupported && count >= 8)
                {
                    bool half = (_weakY ? _x : _y) == NPTypeCode.Half;
                    long step = _weakY ? sx : sy;
                    var relative = Vector256.Create((float)_rtol);
                    var absolute = Vector256.Create((float)_atol);
                    var literal = _single ? *(Complex*)(_weakY ? y : x) : default;
                    var re = Vector256.Create((float)literal.Real);
                    var im = Vector256.Create(MathF.Abs((float)literal.Imaginary));
                    byte* realBuffer = stackalloc byte[8 * sizeof(float)];
                    Complex* complexBuffer = stackalloc Complex[8];

                    // A broadcast column supplies one value per row. Read it and round
                    // its tolerance once, even when the inner loop spans many vectors.
                    var v = Vector256<float>.Zero;
                    var tolerance = absolute;
                    if (step == 0)
                    {
                        byte* p = _weakY ? x : y;
                        float value = half ? (float)*(Half*)p : *(float*)p;
                        v = Vector256.Create(value);
                        if (!_weakY)
                            tolerance = half ? Vector256.Create(HalfTolerance(value)) : absolute + relative * Vector256.Abs(v);
                    }

                    for (; count >= 8; count -= 8, x += 8 * sx, y += 8 * sy)
                    {
                        if (step != 0)
                        {
                            byte* real = _weakY ? x : y;
                            int size = half ? sizeof(Half) : sizeof(float);
                            if (step != size)
                            {
                                for (int i = 0; i < 8; i++)
                                    Unsafe.CopyBlockUnaligned(realBuffer + i * size, real + i * step, (uint)size);
                                real = realBuffer;
                            }
                            v = half
                                ? DirectILKernelGenerator.HalfBitsToFloatExact(Avx2.ConvertToVector256Int32((ushort*)real))
                                : Avx.LoadVector256((float*)real);
                        }
                        if (!_weakY && step != 0)
                        {
                            var scaled = relative * Vector256.Abs(v);
                            if (half)
                            {
                                scaled = RoundHalf(scaled);
                                // Default atol rounds to zero in binary16. Adding it cannot
                                // change the comparison, including for a signed zero.
                                tolerance = _atol == 0 ? scaled : RoundHalf(absolute + scaled);
                            }
                            else
                                tolerance = absolute + scaled;
                        }

                        int bits;
                        if (_single)
                        {
                            // Complex64 subtraction. A NaN or infinity needs the original y's
                            // finiteness and the component-wise scalar rule.
                            var dr = Vector256.Abs(v - re);
                            var hi = Avx.Max(dr, im);
                            var lo = Avx.Min(dr, im);
                            var finite = Vector256.LessThan(dr, Vector256.Create(float.PositiveInfinity))
                                       & Vector256.LessThan(im, Vector256.Create(float.PositiveInfinity));
                            var exact = Vector256.Equals(hi, Vector256<float>.Zero);
                            var ratio = lo / Avx.BlendVariable(hi, Vector256.Create(1f), exact);
                            var distance = hi * Avx.Sqrt(Fma.MultiplyAdd(ratio, ratio, Vector256.Create(1f)));
                            bits = Avx.MoveMask(finite) == 255
                                ? Avx.MoveMask(exact | Vector256.LessThanOrEqual(distance, tolerance)) : -1;
                        }
                        else
                        {
                            var a = Gather(x, sx, NPTypeCode.Complex, complexBuffer, 8);
                            int low = CompareFour(a, v.GetLower(), tolerance.GetLower());
                            int high = CompareFour(a + 4, v.GetUpper(), tolerance.GetUpper());
                            bits = low | (high << 4);
                        }

                        if (bits < 0)
                        {
                            if (!CompareRounded(x, y, dst, sx, sy, sd, 8)) return false;
                        }
                        else if (!_write)
                        {
                            if (bits != 255) return false;
                        }
                        else if (sd == 1)
                            Unsafe.WriteUnaligned(dst, DirectILKernelGenerator.SpreadBitsToBytes((uint)bits));
                        else
                            for (int j = 0; j < 8; j++) dst[j * sd] = (byte)((bits >> j) & 1);
                        if (_write) dst += 8 * sd;
                    }
                }
                return CompareRounded(x, y, dst, sx, sy, sd, count);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static Vector256<float> RoundHalf(Vector256<float> value) =>
                DirectILKernelGenerator.HalfBitsToFloatExact(DirectILKernelGenerator.FloatToHalfBits(value));

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static int CompareFour(Complex* a, Vector128<float> y, Vector128<float> tolerance)
            {
                // Interleave real y with zero imaginary parts. Pair 0 with 2 and 1 with 3
                // so FiniteMagnitude's lane-local unpacks restore the original order.
                var x0 = Avx.LoadVector256((double*)a);
                var x1 = Avx.LoadVector256((double*)(a + 2));
                var b = Avx.ConvertToVector256Double(y);
                var d0 = Vector256.Abs(Avx.Permute2x128(x0, x1, 0x20) - Avx.UnpackLow(b, Vector256<double>.Zero));
                var d1 = Vector256.Abs(Avx.Permute2x128(x0, x1, 0x31) - Avx.UnpackHigh(b, Vector256<double>.Zero));
                var infinity = Vector256.Create(double.PositiveInfinity);
                if (Avx.MoveMask(Vector256.LessThan(d0, infinity) & Vector256.LessThan(d1, infinity)) != 15)
                    return -1;
                var distance = FiniteMagnitude(d0, d1);
                return Avx.MoveMask(Vector256.Equals(distance, Vector256<double>.Zero) |
                                   Vector256.LessThanOrEqual(distance, Avx.ConvertToVector256Double(tolerance)));
            }
        }
    }
}
