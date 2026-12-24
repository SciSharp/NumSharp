using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace NumSharp.Utilities
{
    internal static partial class QuickSelect
    {
        // Each byte of comparison bits expands to up to eight byte offsets in
        // scan order. The right scanner reads ascending memory but visits the
        // high lane first, so its table interprets bit 7 as distance zero.
        private static class StopOffsets
        {
            internal static readonly ulong[] Left = Build(false);
            internal static readonly ulong[] Right = Build(true);

            private static ulong[] Build(bool right)
            {
                var table = new ulong[256];
                for (int mask = 0; mask < 256; mask++)
                {
                    int shift = 0;
                    for (int i = 0; i < 8; i++)
                    {
                        if ((mask & (1 << (right ? 7 - i : i))) == 0) continue;
                        table[mask] |= (ulong)i << shift;
                        shift += 8;
                    }
                }
                return table;
            }
        }

        // BlockSize is 128. Before appending group i at most i offsets
        // exist, so even a full eight-byte store fits the offset buffer.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe int AppendStops(byte* offsets, int count, int i, uint bits, ulong[] table)
        {
            uint mask = bits & 255;
            Unsafe.WriteUnaligned(offsets + count, table[mask] + (uint)i * 0x0101010101010101UL);
            return count + BitOperations.PopCount(mask);
        }

        // The exact multi-kth path and the complex comparator stop at
        // different crossings, but consume their offset lists in the same
        // order. Only replace the scan, never the swaps or pivot decisions.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe int OrderedStops<T, TLess>(T* first, T* pivot, byte* offsets, bool right)
            where T : unmanaged where TLess : struct, INpyLess<T>
        {
            TLess less = default;
            if (less.IsRawOrder)
                return ScanBlock(first, pivot, offsets, right);
            if (typeof(TLess) == typeof(CDoubleLess) && Avx2.IsSupported)
            {
                int found = ComplexStops((Complex*)first, *(Complex*)pivot, offsets, right);
                if (found >= 0) return found;
            }

            int count = 0;
            for (int i = 0; i < BlockSize; i++)
            {
                offsets[count] = (byte)i;
                count += (right ? less.Lt(pivot, first - i) : less.Lt(first + i, pivot)) ? 0 : 1;
            }
            return count;
        }

        // A NaN in either component requires NumPy's full CDOUBLE_LT
        // ordering. Retry that block before any of its offsets are consumed.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe int ComplexStops(Complex* first, Complex pivot, byte* offsets, bool right)
        {
            if (double.IsNaN(pivot.Real) || double.IsNaN(pivot.Imaginary)) return -1;
            var table = right ? StopOffsets.Right : StopOffsets.Left;
            var re = Vector256.Create(pivot.Real);
            var im = Vector256.Create(pivot.Imaginary);
            int count = 0;
            for (int i = 0; i < BlockSize; i += 8)
            {
                double* p = (double*)(right ? first - i - 7 : first + i);
                uint bits = 0;
                for (int j = 0; j < 2; j++)
                {
                    var a = Vector256.Load(p + 8 * j);
                    var b = Vector256.Load(p + 8 * j + 4);
                    if (!Vector256.EqualsAll(a, a) || !Vector256.EqualsAll(b, b)) return -1;
                    // Unpack produces 0,2,1,3. Restore the original lane order
                    // after comparing the imaginary components of real ties.
                    var x = Avx.UnpackLow(a, b);
                    var y = Avx.UnpackHigh(a, b);
                    var equal = Vector256.Equals(x, re);
                    var stop = right
                        ? Vector256.LessThan(x, re) | (equal & Vector256.LessThanOrEqual(y, im))
                        : Vector256.GreaterThan(x, re) | (equal & Vector256.GreaterThanOrEqual(y, im));
                    bits |= Vector256.ExtractMostSignificantBits(Avx2.Permute4x64(stop, 0xD8)) << (4 * j);
                }
                count = AppendStops(offsets, count, i, bits, table);
            }
            return count;
        }

        // Called only for raw ordering. The floating-point lanes have already
        // been checked for NaNs. Compare Half as a signed magnitude key, with
        // both zero representations equal, exactly as HalfOrderKey does.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe uint Stops<T>(T* p, Vector256<T> pivot, bool right, bool half) where T : unmanaged
        {
            var v = Vector256.Load(p);
            if (half)
            {
                var x = v.AsInt16();
                var sign = Vector256.ShiftRightArithmetic(x, 15);
                var key = ((x & Vector256.Create(short.MaxValue)) ^ sign) - sign;
                return Vector256.ExtractMostSignificantBits(right
                    ? Vector256.LessThanOrEqual(key, pivot.AsInt16())
                    : Vector256.GreaterThanOrEqual(key, pivot.AsInt16()));
            }
            return Vector256.ExtractMostSignificantBits(right
                ? Vector256.LessThanOrEqual(v, pivot)
                : Vector256.GreaterThanOrEqual(v, pivot));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe int ScanBlock<T>(T* first, T* pivot, byte* offsets, bool right)
            where T : unmanaged
        {
            if (typeof(T) == typeof(double) && Avx.IsSupported && !Avx2.IsSupported)
            {
                // The stop table only needs the comparison bits. AVX can
                // compare four doubles without any integer vector operations.
                var table = right ? StopOffsets.Right : StopOffsets.Left;
                var key = Vector256.Create(*(double*)pivot);
                int used = 0;
                for (int i = 0; i < BlockSize; i += 8)
                {
                    double* p = (double*)first + (right ? -i - 7 : i);
                    var a = Avx.LoadVector256(p);
                    var b = Avx.LoadVector256(p + 4);
                    int lo = Avx.MoveMask(right ? Avx.CompareLessThanOrEqual(a, key) : Avx.CompareGreaterThanOrEqual(a, key));
                    int hi = Avx.MoveMask(right ? Avx.CompareLessThanOrEqual(b, key) : Avx.CompareGreaterThanOrEqual(b, key));
                    used = AppendStops(offsets, used, i, (uint)(lo | (hi << 4)), table);
                }
                return used;
            }
            if (!Vector256.IsHardwareAccelerated ||
                !(Vector256<T>.IsSupported || typeof(T) == typeof(char) || typeof(T) == typeof(Half) || typeof(T) == typeof(bool)))
            {
                int count = 0;
                for (int i = 0; i < BlockSize; i++)
                {
                    offsets[count] = (byte)i;
                    count += (right ? LtPtr(pivot, first - i) : LtPtr(first + i, pivot)) ? 0 : 1;
                }
                return count;
            }
            if (typeof(T) == typeof(char))
                return ScanVectors((ushort*)first, *(ushort*)pivot, offsets, right, false);
            if (typeof(T) == typeof(bool))
            {
                // The scalar comparator tests truth, including noncanonical bytes.
                if (right == (*(byte*)pivot != 0))
                {
                    for (int i = 0; i < BlockSize; i++) offsets[i] = (byte)i;
                    return BlockSize;
                }
                return ScanVectors((byte*)first, right ? (byte)0 : (byte)1, offsets, right, false);
            }
            if (typeof(T) == typeof(Half))
                return ScanVectors((short*)first, (short)HalfOrderKey(*(ushort*)pivot), offsets, right, true);
            return ScanVectors(first, *pivot, offsets, right, false);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe int ScanVectors<T>(T* first, T value, byte* offsets, bool right, bool half)
            where T : unmanaged
        {
            var table = right ? StopOffsets.Right : StopOffsets.Left;
            var pivot = Vector256.Create(value);
            int width = Math.Max(8, Vector256<T>.Count);
            int count = 0;
            for (int i = 0; i < BlockSize; i += width)
            {
                T* p = right ? first - i - width + 1 : first + i;
                uint bits = Stops(p, pivot, right, half);
                if (Vector256<T>.Count == 4)
                    bits |= Stops(p + 4, pivot, right, half) << 4;
                for (int j = 0; j < width; j += 8)
                    count = AppendStops(offsets, count, i + j, bits >> (right ? width - j - 8 : j), table);
            }
            return count;
        }
    }
}
