using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    public static partial class SimdMatMul
    {
        // With contiguous matrix rows, keep each output vector in registers
        // for four depths. These are the same increasing-k FMAs as the
        // single-row IKJ loop. The scalar column tail stays unfused.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool TryRowGevm(double* x, long inc, double* b, long pitch, double* y, long n, long k)
        {
            long i = 0;
            for (; i <= k - 4; i += 4)
            {
                var a0 = Vector256.Create(x[i * inc]);
                var a1 = Vector256.Create(x[(i + 1) * inc]);
                var a2 = Vector256.Create(x[(i + 2) * inc]);
                var a3 = Vector256.Create(x[(i + 3) * inc]);
                double* row0 = b + i * pitch;
                double* row1 = row0 + pitch;
                double* row2 = row1 + pitch;
                double* row3 = row2 + pitch;
                for (long j = 0; j <= n - 4; j += 4)
                {
                    var sum = Fma.MultiplyAdd(a0, Vector256.Load(row0 + j), Vector256.Load(y + j));
                    sum = Fma.MultiplyAdd(a1, Vector256.Load(row1 + j), sum);
                    sum = Fma.MultiplyAdd(a2, Vector256.Load(row2 + j), sum);
                    Fma.MultiplyAdd(a3, Vector256.Load(row3 + j), sum).Store(y + j);
                }
            }
            for (; i < k; i++)
            {
                var a = Vector256.Create(x[i * inc]);
                double* row = b + i * pitch;
                for (long j = 0; j <= n - 4; j += 4)
                    Fma.MultiplyAdd(a, Vector256.Load(row + j), Vector256.Load(y + j)).Store(y + j);
            }

            long col = 0;
            for (; col <= n - 4; col += 4)
            {
                var v = Vector256.Load(y + col);
                if (!Vector256.EqualsAll(v, v)) return false;
            }
            for (; col < n; col++)
            {
                double value = 0;
                for (i = 0; i < k; i++) value += x[i * inc] * b[i * pitch + col];
                if (double.IsNaN(value)) return false;
                y[col] = value;
            }
            return true;
        }

        // A single row against a reversed, stepped, or broadcast matrix.
        // Like the packed edge kernels, fuse complete vectors and
        // round the scalar suffix separately. On NaN, use the packed loop
        // to preserve its choice of payload.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool TryStridedGevm<T>(T* x, long inc, T* b, long pitch, long step,
            T* output, long n, long k) where T : unmanaged, System.Numerics.IFloatingPointIeee754<T>
        {
            int width = Vector256<T>.Count;
            long full = n - n % width;
            if (step == 0)
            {
                T value = T.Zero;
                for (long i = 0; i < k; i++)
                    value = T.FusedMultiplyAdd(x[i * inc], b[i * pitch], value);
                if (T.IsNaN(value)) return false;
                var repeated = Vector256.Create(value);
                for (long j = 0; j < full; j += width) repeated.Store(output + j);
            }
            else
            {
                for (long j = 0; j < full; j += width)
                {
                    var sum = Vector256<T>.Zero;
                    T* row = b + j * step;
                    for (long i = 0; i < k; i++, row += pitch)
                    {
                        var left = Vector256.Create(x[i * inc]);
                        // The two loads for step 2 overlap at one element.
                        // The last byte read belongs to the last selected lane.
                        if (typeof(T) == typeof(float))
                        {
                            var v = step == -1
                                ? Avx2.PermuteVar8x32(Vector256.Load((float*)row - 7), Vector256.Create(7, 6, 5, 4, 3, 2, 1, 0))
                                : Avx2.Permute4x64(Avx.Shuffle(Vector256.Load((float*)row),
                                    Vector256.Load((float*)row + 7), 0xD8).AsInt64(), 0xD8).AsSingle();
                            sum = Fma.MultiplyAdd(left.AsSingle(), v, sum.AsSingle()).As<float, T>();
                        }
                        else
                        {
                            var v = step == -1
                                ? Avx2.Permute4x64(Vector256.Load((double*)row - 3), 0x1B)
                                : Avx2.Permute4x64(Avx.Shuffle(Vector256.Load((double*)row),
                                    Vector256.Load((double*)row + 3), 0xA), 0xD8);
                            sum = Fma.MultiplyAdd(left.AsDouble(), v, sum.AsDouble()).As<double, T>();
                        }
                    }
                    if (!Vector256.EqualsAll(sum, sum)) return false;
                    sum.Store(output + j);
                }
            }
            for (long j = full; j < n; j++)
            {
                T value = T.Zero;
                for (long i = 0; i < k; i++) value += x[i * inc] * b[i * pitch + j * step];
                if (T.IsNaN(value)) return false;
                output[j] = value;
            }
            return true;
        }

        // One vector on the left, contiguous columns on the right. Transpose
        // register-sized tiles while reading them, without packing a GEMM panel.
        // Preserve the packed edge kernel's increasing depth, fused full vectors
        // and unfused scalar remainder. A NaN returns to that kernel to preserve
        // its choice of payload even if the JIT changes FMA operand order.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool TryColumnGevm(float* x, long inc, float* b, long pitch, float* output, long n, long k)
        {
            long col = 0;
            for (; col <= n - 8; col += 8, b += 8 * pitch)
            {
                var acc = Vector256<float>.Zero;
                long i = 0;
                for (; i <= k - 4; i += 4)
                {
                    float* q = b + i;
                    float* w = q + 4 * pitch;
                    // Four consecutive depths in each column. Keep columns 0..3 and 4..7
                    // in the two 128-bit halves so every shuffle stays within its lane.
                    var a0 = Vector256.Create(Vector128.Load(q), Vector128.Load(w));
                    var a1 = Vector256.Create(Vector128.Load(q + pitch), Vector128.Load(w + pitch));
                    var a2 = Vector256.Create(Vector128.Load(q + 2 * pitch), Vector128.Load(w + 2 * pitch));
                    var a3 = Vector256.Create(Vector128.Load(q + 3 * pitch), Vector128.Load(w + 3 * pitch));
                    var lo01 = Avx.UnpackLow(a0, a1);
                    var hi01 = Avx.UnpackHigh(a0, a1);
                    var lo23 = Avx.UnpackLow(a2, a3);
                    var hi23 = Avx.UnpackHigh(a2, a3);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[i * inc]), Avx.Shuffle(lo01, lo23, 0x44), acc);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[(i + 1) * inc]), Avx.Shuffle(lo01, lo23, 0xee), acc);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[(i + 2) * inc]), Avx.Shuffle(hi01, hi23, 0x44), acc);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[(i + 3) * inc]), Avx.Shuffle(hi01, hi23, 0xee), acc);
                }
                for (; i < k; i++)
                {
                    float* q = b + i;
                    var row = Vector256.Create(q[0], q[pitch], q[2 * pitch], q[3 * pitch],
                        q[4 * pitch], q[5 * pitch], q[6 * pitch], q[7 * pitch]);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[i * inc]), row, acc);
                }
                if (!Vector256.EqualsAll(acc, acc)) return false;
                acc.Store(output + col);
            }
            for (; col < n; col++, b += pitch)
            {
                float sum = 0;
                for (long i = 0; i < k; i++)
                    sum += x[i * inc] * b[i];
                if (float.IsNaN(sum)) return false;
                output[col] = sum;
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool TryColumnGevm(double* x, long inc, double* b, long pitch, double* output, long n, long k)
        {
            long col = 0;
            for (; col <= n - 4; col += 4, b += 4 * pitch)
            {
                var acc = Vector256<double>.Zero;
                long i = 0;
                for (; i <= k - 2; i += 2)
                {
                    double* q = b + i;
                    var a0 = Vector256.Create(Vector128.Load(q), Vector128.Load(q + 2 * pitch));
                    var a1 = Vector256.Create(Vector128.Load(q + pitch), Vector128.Load(q + 3 * pitch));
                    acc = Fma.MultiplyAdd(Vector256.Create(x[i * inc]), Avx.UnpackLow(a0, a1), acc);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[(i + 1) * inc]), Avx.UnpackHigh(a0, a1), acc);
                }
                if (i < k)
                {
                    double* q = b + i;
                    var row = Vector256.Create(q[0], q[pitch], q[2 * pitch], q[3 * pitch]);
                    acc = Fma.MultiplyAdd(Vector256.Create(x[i * inc]), row, acc);
                }
                if (!Vector256.EqualsAll(acc, acc)) return false;
                acc.Store(output + col);
            }
            for (; col < n; col++, b += pitch)
            {
                double sum = 0;
                for (long i = 0; i < k; i++)
                    sum += x[i * inc] * b[i];
                if (double.IsNaN(sum)) return false;
                output[col] = sum;
            }
            return true;
        }
    }
}
