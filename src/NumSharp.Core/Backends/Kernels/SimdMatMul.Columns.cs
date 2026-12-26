using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace NumSharp.Backends.Kernels
{
    public static partial class SimdMatMul
    {
        /// <summary>
        /// A matrix with adjacent rows times a vector, as in NumPy's column-major GEMV.
        /// Each lane owns a distinct output. The one-column GEMM edge kernel uses a
        /// sequential multiply then add, so never fuse the operations or reduce lanes.
        /// Return false on NaNs to retain that kernel's exact operand/payload choice.
        /// The caller then clears the entire destination and computes the usual GEMM.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal static unsafe bool TryColumnGemv<T>(
            T* matrix, long columnStride, T* vector, long vectorStride, T* result, long rows, long depth)
            where T : unmanaged, INumber<T>
        {
            int width = Vector256<T>.Count;
            if (rows < width || depth <= 0)
                return false;

            // If the first load already contains a non-finite operand, use the
            // original kernel immediately. This avoids processing a full block
            // twice on invalid data. Still check every completed sum below.
            bool floating = typeof(T) == typeof(float) || typeof(T) == typeof(double);
            if (floating && (!T.IsFinite(*vector) ||
                !Vector256.LessThanAll(Vector256.Abs(Vector256.Load(matrix)), Vector256.Create(T.CreateChecked(double.PositiveInfinity)))))
                return false;
            long i = 0;
            if (columnStride == 0 && floating && rows >= 4 * width &&
                !RepeatedColumn(matrix, vector, vectorStride, result, rows, depth, ref i))
                return false;
            // Reuse a broadcast of x[k] across four independent accumulation chains.
            for (; i <= rows - 4 * width; i += 4 * width)
            {
                var s0 = Vector256<T>.Zero;
                var s1 = Vector256<T>.Zero;
                var s2 = Vector256<T>.Zero;
                var s3 = Vector256<T>.Zero;
                for (long k = 0; k < depth; k++)
                {
                    var x = Vector256.Create(vector[k * vectorStride]);
                    T* column = matrix + i + k * columnStride;
                    s0 += Vector256.Load(column) * x;
                    s1 += Vector256.Load(column + width) * x;
                    s2 += Vector256.Load(column + 2 * width) * x;
                    s3 += Vector256.Load(column + 3 * width) * x;
                }
                if (floating && (!Vector256.EqualsAll(s0, s0) || !Vector256.EqualsAll(s1, s1) ||
                    !Vector256.EqualsAll(s2, s2) || !Vector256.EqualsAll(s3, s3)))
                    return false;
                s0.Store(result + i);
                s1.Store(result + i + width);
                s2.Store(result + i + 2 * width);
                s3.Store(result + i + 3 * width);
            }

            for (; i <= rows - width; i += width)
            {
                var sum = Vector256<T>.Zero;
                for (long k = 0; k < depth; k++)
                    sum += Vector256.Load(matrix + i + k * columnStride) * Vector256.Create(vector[k * vectorStride]);
                if (floating && !Vector256.EqualsAll(sum, sum))
                    return false;
                sum.Store(result + i);
            }

            for (; i < rows; i++)
            {
                T sum = T.Zero;
                for (long k = 0; k < depth; k++)
                    sum += matrix[i + k * columnStride] * vector[k * vectorStride];
                if (T.IsNaN(sum))
                    return false;
                result[i] = sum;
            }
            return true;
        }

        // A read-only broadcast of one column reuses the four loaded
        // vectors. Keep the same multiply/add sequence for every k.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool RepeatedColumn<T>(T* matrix, T* vector, long stride,
            T* result, long rows, long depth, ref long i) where T : unmanaged, INumber<T>
        {
            int w = Vector256<T>.Count;
            for (; i <= rows - 4 * w; i += 4 * w)
            {
                var a = Vector256.Load(matrix + i);
                var b = Vector256.Load(matrix + i + w);
                var c = Vector256.Load(matrix + i + 2 * w);
                var d = Vector256.Load(matrix + i + 3 * w);
                var s0 = Vector256<T>.Zero;
                var s1 = Vector256<T>.Zero;
                var s2 = Vector256<T>.Zero;
                var s3 = Vector256<T>.Zero;
                for (long k = 0; k < depth; k++)
                {
                    var x = Vector256.Create(vector[k * stride]);
                    s0 += a * x;
                    s1 += b * x;
                    s2 += c * x;
                    s3 += d * x;
                }
                if (!Vector256.EqualsAll(s0, s0) || !Vector256.EqualsAll(s1, s1) ||
                    !Vector256.EqualsAll(s2, s2) || !Vector256.EqualsAll(s3, s3))
                    return false;
                s0.Store(result + i);
                s1.Store(result + i + w);
                s2.Store(result + i + 2 * w);
                s3.Store(result + i + 3 * w);
            }
            return true;
        }
    }
}
