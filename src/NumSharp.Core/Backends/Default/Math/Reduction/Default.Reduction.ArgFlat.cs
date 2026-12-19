using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // Like the axis hooks, these are local to the calling test thread.
        [ThreadStatic] internal static bool DisableFlatArgView;
        [ThreadStatic] internal static long FlatArgViewRuns;

        /// <summary>
        /// NumPy's PyArray_CheckAxis with NPY_RAVEL_AXIS scans a C-order ravel. Walk that order in
        /// runs, retaining both the address and the logical flat index of each run. The first copy
        /// of a broadcast axis always wins, so omit that axis from the walk but keep its extent
        /// in the logical strides. The caller handles empty inputs, scalars, text and dense C arrays.
        /// </summary>
        [SkipLocalsInit]
        private static unsafe bool TryFlatArgView(NDArray a, bool isMax, out long index)
        {
            index = 0;
            var shape = a.Shape;
            int rank = shape.NDim;
            if (DisableFlatArgView || rank > AxisArgMaxDims)
                return false;

            // Rank one already has an incremental IL loop for 64-bit integers.
            // Long strided Decimal vectors also fare better in their existing NDIter loop.
            if (rank == 1 && shape.strides[0] != 0 &&
                (a.GetTypeCode is NPTypeCode.Int64 or NPTypeCode.UInt64 ||
                 (a.GetTypeCode == NPTypeCode.Decimal && shape.size >= 512)))
                return false;

            long* dims = stackalloc long[rank];
            long* input = stackalloc long[rank];
            long* logical = stackalloc long[rank];
            long* coord = stackalloc long[rank];
            long step = shape.size;
            long unique = 1;
            int runs = 0;
            for (int d = 0; d < rank; d++)
            {
                long n = shape.dimensions[d];
                long stride = shape.strides[d];
                step /= n;
                if (n == 1 || stride == 0)
                    continue;

                unique *= n;
                // Both progressions must chain. A skipped broadcast can leave a gap in
                // the logical index even if consecutive physical samples are adjacent.
                if (runs > 0 && input[runs - 1] == n * stride && logical[runs - 1] == n * step)
                    dims[runs - 1] *= n;
                else
                    dims[runs++] = n;
                input[runs - 1] = stride;
                logical[runs - 1] = step;
            }

#if NET8_0
            // On .NET 8 the existing Decimal inner loop is faster for large views
            // without repeated elements. Still collapse broadcast axes of any size.
            if (a.GetTypeCode == NPTypeCode.Decimal && shape.size >= 512 && unique == shape.size)
                return false;
#endif
            if (runs == 0)
            {
                FlatArgViewRuns++;
                return true;
            }

            int last = runs - 1;
            var plan = new AxisArgPlan
            {
                OuterCount = last, OuterDims = dims, OuterIn = input, OuterOut = logical,
                OuterCoord = coord, OuterTotal = unique / dims[last], SrcBase = shape.offset,
                AxisLength = dims[last], AxisStride = input[last], LaneOutStride = logical[last]
            };
            void* src = a.Address;
            switch (a.GetTypeCode)
            {
                case NPTypeCode.Boolean: index = FlatArg<byte, ArgMaxBoolRule, ArgMinBoolRule>(src, plan, isMax); break;
                case NPTypeCode.Byte: index = FlatArgInt<byte>(src, plan, isMax); break;
                case NPTypeCode.SByte: index = FlatArgInt<sbyte>(src, plan, isMax); break;
                case NPTypeCode.Int16: index = FlatArgInt<short>(src, plan, isMax); break;
                case NPTypeCode.Char:
                case NPTypeCode.UInt16: index = FlatArgInt<ushort>(src, plan, isMax); break;
                case NPTypeCode.Int32: index = FlatArgInt<int>(src, plan, isMax); break;
                case NPTypeCode.UInt32: index = FlatArgInt<uint>(src, plan, isMax); break;
                case NPTypeCode.Int64: index = FlatArgInt<long>(src, plan, isMax); break;
                case NPTypeCode.UInt64: index = FlatArgInt<ulong>(src, plan, isMax); break;
                case NPTypeCode.Half:
                    index = plan.AxisLength < AxisArgRowSimdMin || !Vector128.IsHardwareAccelerated
                        ? FoldShortHalf((ushort*)src + plan.SrcBase, plan, isMax)
                        : FlatArgFloat<Half>(src, plan, isMax);
                    break;
                case NPTypeCode.Single: index = FlatArgFloat<float>(src, plan, isMax); break;
                case NPTypeCode.Double: index = FlatArgFloat<double>(src, plan, isMax); break;
                case NPTypeCode.Decimal: index = FlatArg<decimal, MaxDecimalRow, MinDecimalRow>(src, plan, isMax); break;
                case NPTypeCode.Complex: index = FlatArg<Complex, MaxComplexRow, MinComplexRow>(src, plan, isMax); break;
                default: return false;
            }
            GC.KeepAlive(a);
            FlatArgViewRuns++;
            return true;
        }

        private static unsafe long FlatArgInt<T>(void* src, in AxisArgPlan plan, bool isMax)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
            => FlatArg<T, ArgMaxIntRule<T>, ArgMinIntRule<T>>(src, plan, isMax);

        private static unsafe long FlatArgFloat<T>(void* src, in AxisArgPlan plan, bool isMax)
            where T : unmanaged, IFloatingPointIeee754<T>
            => FlatArg<T, ArgMaxFloatRule<T>, ArgMinFloatRule<T>>(src, plan, isMax);

        private static unsafe long FlatArg<T, TMax, TMin>(void* src, in AxisArgPlan plan, bool isMax)
            where T : unmanaged where TMax : struct, IArgRow<T> where TMin : struct, IArgRow<T>
            => isMax ? FoldFlatArg<T, TMax>((T*)src, plan) : FoldFlatArg<T, TMin>((T*)src, plan);

        /// <summary>
        /// Read unit-stride runs directly. Gather other vectorizable runs into a bounded,
        /// reused buffer. A candidate displaces the earlier winner only on a strict
        /// improvement, including at a row or tile boundary. Stop at the first decisive value.
        /// </summary>
        [SkipLocalsInit]
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldFlatArg<T, TRule>(T* src, in AxisArgPlan p)
            where T : unmanaged where TRule : struct, IArgRow<T>
        {
            src += p.SrcBase;
            T best = *src;
            if (TRule.Decided(best))
                return 0;

            long length = p.AxisLength, stride = p.AxisStride;
            // A per-row winner is wasteful when every row is short. Decimal has no
            // packed compare on arbitrary values. Its dense helper verifies uniform
            // upper words and scale before using a low-word vector comparison.
            if (length < (sizeof(T) == 16 ? 64 : AxisArgRowSimdMin) ||
                (stride != 1 && (typeof(T) == typeof(decimal) || !Vector128.IsHardwareAccelerated)))
                return FoldFlatScalar<T, TRule>(src, p, best);

            bool pack = stride != 1;
            int capacity = pack ? (int)Math.Min(length, 16384 / sizeof(T)) : 0;
            T* buffer = stackalloc T[capacity];
            var cursor = new AxisArgCursor(p);
            long winner = 0;
            for (long r = 0; r < p.OuterTotal; r++)
            {
                T* row = src + cursor.In;
                long start = 0;
                do
                {
                    long n = length - start;
                    T* data = row + start * stride;
                    if (pack)
                    {
                        n = Math.Min(n, capacity);
                        NumPyMinMaxReduce.CopyRun(buffer, 1, data, stride, n);
                        data = buffer;
                    }
                    long i = n >= AxisArgRowSimdMin ? TRule.RowSimd(data, n) : ArgFoldStrided<T, TRule>(data, n, 1);
                    T value = data[i];
                    if (TRule.Better(value, best))
                    {
                        winner = cursor.Out + (start + i) * p.LaneOutStride;
                        if (TRule.Decided(value))
                            return winner;
                        best = value;
                    }
                    start += n;
                } while (start < length);
                cursor.Advance();
            }
            return winner;
        }

        /// <summary>Keep one running winner over the whole walk, including across row boundaries.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldFlatScalar<T, TRule>(T* src, in AxisArgPlan p, T best)
            where T : unmanaged where TRule : struct, IArgRow<T>
        {
            var cursor = new AxisArgCursor(p);
            long winner = 0;
            long length = p.AxisLength, stride = p.AxisStride;
            for (long r = 0; r < p.OuterTotal; r++)
            {
                T* x = src + cursor.In;
                for (long i = 0; i < length; i++, x += stride)
                {
                    T v = *x;
                    if (!TRule.Better(v, best))
                        continue;
                    winner = cursor.Out + i * p.LaneOutStride;
                    if (TRule.Decided(v))
                        return winner;
                    best = v;
                }
                cursor.Advance();
            }
            return winner;
        }

        /// <summary>Compare binary16 order keys directly instead of widening every short-row sample.</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldShortHalf(ushort* src, in AxisArgPlan p, bool isMax)
        {
            var cursor = new AxisArgCursor(p);
            uint invert = isMax ? 0u : 0xffffu;
            uint best = 0;
            long winner = 0;
            for (long r = 0; r < p.OuterTotal; r++)
            {
                ushort* x = src + cursor.In;
                for (long i = 0; i < p.AxisLength; i++, x += p.AxisStride)
                {
                    uint key = DirectILKernelGenerator.HalfPriorityKey(*x, invert, 0xffffu);
                    if (key <= best)
                        continue;
                    winner = cursor.Out + i * p.LaneOutStride;
                    if (key == 0xffffu)
                        return winner;
                    best = key;
                }
                cursor.Advance();
            }
            return winner;
        }

        private readonly unsafe struct MaxDecimalRow : IArgRow<decimal>
        {
            public static bool Better(decimal v, decimal best) => v > best;
            public static bool Decided(decimal best) => false;
            public static long RowSimd(decimal* row, long n)
                => DirectILKernelGenerator.TryDecimalArg(row, n, true, out long i)
                    ? i : ArgFoldStrided<decimal, MaxDecimalRow>(row, n, 1);
        }

        private readonly unsafe struct MinDecimalRow : IArgRow<decimal>
        {
            public static bool Better(decimal v, decimal best) => v < best;
            public static bool Decided(decimal best) => false;
            public static long RowSimd(decimal* row, long n)
                => DirectILKernelGenerator.TryDecimalArg(row, n, false, out long i)
                    ? i : ArgFoldStrided<decimal, MinDecimalRow>(row, n, 1);
        }

        // A constant row contributes just its first element. Keep this check local to
        // view runs. Testing for ties on every iteration slows the shared dense loop.
        private static unsafe bool ConstantComplexRow(Complex* row, long n)
        {
            if (!Vector256.IsHardwareAccelerated || n < 2 || row[0] != row[1])
                return false;
            var pair = Vector256.Load((double*)row);
            for (long i = 2; i < n; i += 2)
                if (!Vector256.EqualsAll(pair, Vector256.Load((double*)(row + Math.Min(i, n - 2)))))
                    return false;
            return true;
        }

        private readonly unsafe struct MaxComplexRow : IArgRow<Complex>
        {
            public static bool Decided(Complex v) => double.IsNaN(v.Real) || double.IsNaN(v.Imaginary);
            public static bool Better(Complex v, Complex best)
                => Decided(v) || v.Real > best.Real || (v.Real == best.Real && v.Imaginary > best.Imaginary);
            public static long RowSimd(Complex* row, long n)
                => ConstantComplexRow(row, n) ? 0 : DirectILKernelGenerator.ArgMaxComplexHelper(row, n);
        }

        private readonly unsafe struct MinComplexRow : IArgRow<Complex>
        {
            public static bool Decided(Complex v) => double.IsNaN(v.Real) || double.IsNaN(v.Imaginary);
            public static bool Better(Complex v, Complex best)
                => Decided(v) || v.Real < best.Real || (v.Real == best.Real && v.Imaginary < best.Imaginary);
            public static long RowSimd(Complex* row, long n)
                => ConstantComplexRow(row, n) ? 0 : DirectILKernelGenerator.ArgMinComplexHelper(row, n);
        }
    }
}
