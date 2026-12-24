using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Backends.Kernels
{
    /// <summary>
    /// Small integer coordinates have only a few possible angles. Each promotion
    /// tier uses the same scalar operation as the generated arctan2 loop. No
    /// rounding or quadrant approximation is introduced by the lookup.
    /// </summary>
    internal static unsafe class IntegerAtan2
    {
        private const int Radius = 8;
        private const int Width = 2 * Radius;

        private static readonly Lazy<Half[]> Halves = new(() =>
            Build((y, x) => DirectILKernelGenerator.ATan2HalfNumPy((Half)y, (Half)x)));
        private static readonly Lazy<float[]> Singles = new(() => Build((y, x) => MathF.Atan2(y, x)));
        private static readonly Lazy<double[]> Doubles = new(() => Build((y, x) => Math.Atan2(y, x)));

        private static T[] Build<T>(Func<int, int, T> angle)
        {
            var values = new T[Width * Width];
            for (int y = 0; y < Width; y++)
                for (int x = 0; x < Width; x++)
                    values[y * Width + x] = angle(y - Radius, x - Radius);
            return values;
        }

        // On a miss restart the regular strided kernel on the whole input.
        // Its offsets cannot be advanced using the linear output position.
        internal static long WriteViews(NDArray y, NDArray x, Shape ys, Shape xs, NDArray result)
        {
            byte* a = (byte*)y.Address + ys.offset * y.itemsize;
            byte* b = (byte*)x.Address + xs.offset * x.itemsize;
            void* dst = result.Address;
            return y.typecode switch
            {
                NPTypeCode.Boolean => Views(a, b, (Half*)dst, ys, xs, Halves, 1),
                NPTypeCode.Byte => Views(a, b, (Half*)dst, ys, xs, Halves),
                NPTypeCode.SByte => Views((sbyte*)a, (sbyte*)b, (Half*)dst, ys, xs, Halves),
                NPTypeCode.Int16 => Views((short*)a, (short*)b, (float*)dst, ys, xs, Singles),
                NPTypeCode.UInt16 or NPTypeCode.Char => Views((ushort*)a, (ushort*)b, (float*)dst, ys, xs, Singles),
                NPTypeCode.Int32 => Views((int*)a, (int*)b, (double*)dst, ys, xs, Doubles),
                NPTypeCode.UInt32 => Views((uint*)a, (uint*)b, (double*)dst, ys, xs, Doubles),
                NPTypeCode.Int64 => Views((long*)a, (long*)b, (double*)dst, ys, xs, Doubles),
                NPTypeCode.UInt64 => Views((ulong*)a, (ulong*)b, (double*)dst, ys, xs, Doubles),
                _ => 0
            };
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long Views<T, U>(T* y, T* x, U* dst, Shape ys, Shape xs, Lazy<U[]> table,
            int maximum = Radius - 1) where T : unmanaged, IBinaryInteger<T> where U : unmanaged
        {
            T low = T.CreateSaturating(-Radius), high = T.CreateChecked(maximum);
            long cols = ys.dimensions[^1], rows = ys.size / cols;
            long yi = ys.strides[^1], xi = xs.strides[^1];
            long lastY = (rows - 1) * ys.strides[0] + (cols - 1) * yi;
            long lastX = (rows - 1) * xs.strides[0] + (cols - 1) * xi;
            if (*y < low || *y > high || *x < low || *x > high ||
                y[lastY] < low || y[lastY] > high || x[lastX] < low || x[lastX] > high)
                return 0;
            var values = table.Value;
            for (long r = 0; r < rows; r++, y += ys.strides[0], x += xs.strides[0])
            {
                T* py = y;
                T* px = x;
                for (long c = 0; c < cols; c++, py += yi, px += xi)
                {
                    T a = *py, b = *px;
                    if (a < low || a > high || b < low || b > high) return 0;
                    *dst++ = values[(int.CreateTruncating(a) + Radius) * Width + int.CreateTruncating(b) + Radius];
                }
            }
            return ys.size;
        }

        // Only called for same-type dense inputs, their default result tier and a fresh output.
        // Return the number of results written before the first out-of-range coordinate.
        internal static long WritePrefix(NDArray y, NDArray x, NDArray result)
        {
            System.Diagnostics.Debug.Assert(result.size > 0 && y.size == result.size && x.size == result.size);
            return WritePrefix(y.typecode, (byte*)y.Address + y.Shape.offset * y.itemsize, (byte*)x.Address + x.Shape.offset * x.itemsize,
                result.Address, result.size);
        }

        /// <summary>Reads the angles of a dense run of small coordinates from the table.</summary>
        /// <param name="type">The coordinates' integer dtype; the angles have the dtype of its default loop.</param>
        /// <param name="a">The first ordinate.</param>
        /// <param name="b">The first abscissa.</param>
        /// <param name="dst">The first angle.</param>
        /// <param name="n">The number of pairs, at least 1.</param>
        /// <returns>The pairs before the first with a coordinate outside the table, 0 for a dtype without one: the ordinary loop
        ///     goes on from there.</returns>
        internal static long WritePrefix(NPTypeCode type, byte* a, byte* b, void* dst, long n)
        {
            return type switch
            {
                NPTypeCode.Boolean => Lookup(a, b, (Half*)dst, n, Halves, 1),
                NPTypeCode.Byte => Lookup(a, b, (Half*)dst, n, Halves),
                NPTypeCode.SByte => Lookup((sbyte*)a, (sbyte*)b, (Half*)dst, n, Halves),
                NPTypeCode.Int16 => Lookup((short*)a, (short*)b, (float*)dst, n, Singles),
                NPTypeCode.UInt16 or NPTypeCode.Char => Lookup((ushort*)a, (ushort*)b, (float*)dst, n, Singles),
                NPTypeCode.Int32 => Lookup((int*)a, (int*)b, (double*)dst, n, Doubles),
                NPTypeCode.UInt32 => Lookup((uint*)a, (uint*)b, (double*)dst, n, Doubles),
                NPTypeCode.Int64 => Lookup((long*)a, (long*)b, (double*)dst, n, Doubles),
                NPTypeCode.UInt64 => Lookup((ulong*)a, (ulong*)b, (double*)dst, n, Doubles),
                _ => 0
            };
        }

        // The two indices select a row and a column of a 16 x 16
        // table. Validate them as unsigned offsets before gathering.
        // The first wider pair resumes in the ordinary scalar loop.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long Gather<T>(T* y, T* x, double* dst, long n, double* table)
            where T : unmanaged, IBinaryInteger<T>
        {
            long i = 0;
            int bias = T.IsNegative(T.AllBitsSet) ? Radius : 0;
            int origin = (Radius - bias) * (Width + 1);
            if (sizeof(T) == 4)
            {
                var shift = Vector128.Create(bias);
                for (; i <= n - 4; i += 4)
                {
                    var a = Vector128.Load((int*)y + i) + shift;
                    var b = Vector128.Load((int*)x + i) + shift;
                    if (Vector128.GreaterThanAny((a | b).AsUInt32(), Vector128.Create((uint)(Radius + bias - 1)))) break;
                    Avx2.GatherVector256(table + origin, (a << 4) | b, 8).Store(dst + i);
                }
            }
            else
            {
                var shift = Vector256.Create((long)bias);
                for (; i <= n - 4; i += 4)
                {
                    var a = Vector256.Load((long*)y + i) + shift;
                    var b = Vector256.Load((long*)x + i) + shift;
                    if (Vector256.GreaterThanAny((a | b).AsUInt64(), Vector256.Create((ulong)(Radius + bias - 1)))) break;
                    Avx2.GatherVector256(table + origin, (a << 4) | b, 8).Store(dst + i);
                }
            }
            return i;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long Lookup<T, TResult>(T* y, T* x, TResult* dst, long n, Lazy<TResult[]> table,
            int maximum = Radius - 1)
            where T : unmanaged, IBinaryInteger<T> where TResult : unmanaged
        {
            T low = T.CreateSaturating(-Radius);
            T high = T.CreateChecked(maximum);
            // Don't initialize a table for an immediate range miss.
            if (y[0] < low || y[0] > high || x[0] < low || x[0] > high)
                return 0;

            var values = table.Value;
            long start = 0;
            if (typeof(TResult) == typeof(double) && Avx2.IsSupported && n >= 128)
                fixed (TResult* ptr = values)
                    start = Gather(y, x, (double*)dst, n, (double*)ptr);
            for (long i = start; i < n; i++)
            {
                T a = y[i], b = x[i];
                // Range-check in the original width, including UInt64, before narrowing.
                if (a < low || a > high || b < low || b > high)
                    return i;
                int row = int.CreateTruncating(a) + Radius;
                int col = int.CreateTruncating(b) + Radius;
                dst[i] = values[row * Width + col];
            }
            return n;
        }
    }
}
