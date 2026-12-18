using System;
using System.Numerics;
using System.Runtime.CompilerServices;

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

        // Only called for same-type dense inputs, their default result tier and a fresh output.
        // Return the number of results written before the first out-of-range coordinate.
        internal static long WritePrefix(NDArray y, NDArray x, NDArray result)
        {
            System.Diagnostics.Debug.Assert(result.size > 0 && y.size == result.size && x.size == result.size);
            byte* a = (byte*)y.Address + y.Shape.offset * y.itemsize;
            byte* b = (byte*)x.Address + x.Shape.offset * x.itemsize;
            void* dst = result.Address;
            long n = result.size;
            return y.typecode switch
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
            for (long i = 0; i < n; i++)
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
