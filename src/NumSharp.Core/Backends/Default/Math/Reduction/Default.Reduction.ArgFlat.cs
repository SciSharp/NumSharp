using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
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

            // A vector needs no cursor. Its logical index is the stride loop counter.
            if (rank == 1 && shape.strides[0] != 0 &&
                a.GetTypeCode is NPTypeCode.Int64 or NPTypeCode.UInt64)
            {
                long* data = (long*)a.Address + shape.offset;
                long n = shape.size, stride = shape.strides[0];
                index = a.GetTypeCode == NPTypeCode.Int64
                    ? (isMax ? FoldInt64Vector<long, ArgMaxIntRule<long>>(data, n, stride)
                             : FoldInt64Vector<long, ArgMinIntRule<long>>(data, n, stride))
                    : (isMax ? FoldInt64Vector<ulong, ArgMaxIntRule<ulong>>((ulong*)data, n, stride)
                             : FoldInt64Vector<ulong, ArgMinIntRule<ulong>>((ulong*)data, n, stride));
                GC.KeepAlive(a);
                FlatArgViewRuns++;
                return true;
            }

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

            // Keep the existing incremental Decimal loop on large, non-broadcast
            // views. Both runtimes benefit from collapsing repeated axes at any size.
            if (a.GetTypeCode == NPTypeCode.Decimal && shape.size >= 512 && unique == shape.size)
                return false;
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
                case NPTypeCode.Complex:
                    index = plan.AxisLength < 64 && Vector256.IsHardwareAccelerated
                        ? (isMax ? FoldComplexPairs<MaxComplexRow>((Complex*)src + plan.SrcBase, plan)
                                 : FoldComplexPairs<MinComplexRow>((Complex*)src + plan.SrcBase, plan))
                        : FlatArg<Complex, MaxComplexRow, MinComplexRow>(src, plan, isMax);
                    break;
                default: return false;
            }
            GC.KeepAlive(a);
            FlatArgViewRuns++;
            return true;
        }

        // Only a strictly better sample can change an integer winner. Test sixteen
        // logical samples at once. Their vector order is immaterial: any block with
        // a hit is read in logical order to recover the first winning index.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldInt64Vector<T, TRule>(T* src, long n, long stride)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T> where TRule : struct, IArgRule<T>
        {
            if (!Avx2.IsSupported || n < 18)
                return ArgFoldStrided<T, TRule>(src, n, stride);

            T best = *src;
            if (TRule.Decided(best))
                return 0;
            // The last element is always in the scalar tail. Use its predecessor
            // (successor for min) as a bound so an earlier equal value still wins.
            // A strict improvement over the first value makes the adjustment safe.
            T last = src[(n - 1) * stride];
            if (TRule.Better(last, best))
                best = typeof(TRule) == typeof(ArgMaxIntRule<T>) ? last - T.One : last + T.One;
            long winner = 0;
            var target = Vector256.Create(best);
            // Leave both endpoints outside the SIMD loop. The final unused lane
            // for stride two lies between samples, even on a backwards view.
            long step = Math.Abs(stride);
            long width = 4 * step;
            long i = 1;
            T* block = src + (stride < 0 ? 16 * stride : stride);
            for (; i <= n - 17; i += 16, block += 16 * stride)
            {
                var a = TRule.BetterMask(LoadArg64Lanes(block, step), target);
                var b = TRule.BetterMask(LoadArg64Lanes(block + width, step), target);
                var c = TRule.BetterMask(LoadArg64Lanes(block + 2 * width, step), target);
                var d = TRule.BetterMask(LoadArg64Lanes(block + 3 * width, step), target);
                if (((a | b) | (c | d)) == Vector256<T>.Zero)
                    continue;

                T* p = src + i * stride;
                for (int j = 0; j < 16; j++, p += stride)
                {
                    if (!TRule.Better(*p, best))
                        continue;
                    best = *p;
                    winner = i + j;
                    if (TRule.Decided(best))
                        return winner;
                }
                target = Vector256.Create(best);
            }

            for (T* p = src + i * stride; i < n; i++, p += stride)
            {
                if (!TRule.Better(*p, best))
                    continue;
                best = *p;
                winner = i;
            }
            return winner;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe Vector256<T> LoadArg64Lanes<T>(T* p, long step) where T : unmanaged
        {
            if (step > 2)
            {
                long* x = (long*)p;
                return Vector256.Create(x[0], x[step], x[2 * step], x[3 * step]).As<long, T>();
            }

            // UnpackLow selects samples 0, 4, 2, 6 and discards all four gaps.
            var a = Vector256.Load(p);
            return step == 2 ? Avx2.UnpackLow(a.AsInt64(), Vector256.Load(p + 4).AsInt64()).As<long, T>() : a;
        }

        // A pair cannot improve the winner when both real parts strictly lose
        // and the imaginary parts are ordered, or both components independently
        // lose or tie. Either test fails on NaN, leaving it to the scalar rule.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldComplexPairs<TRule>(Complex* src, in AxisArgPlan p)
            where TRule : struct, IArgRow<Complex>
        {
            bool max = typeof(TRule) == typeof(MaxComplexRow);
            double limit = max ? double.PositiveInfinity : double.NegativeInfinity;
            Complex best = *src;
            if (TRule.Decided(best))
                return 0;

            // A strict loss to the final real component also cannot win. This
            // initial bound avoids an update per element on monotone inputs.
            long stride = p.AxisStride;
            long last = (p.AxisLength - 1) * stride;
            for (int d = 0; d < p.OuterCount; d++)
                last += (p.OuterDims[d] - 1) * p.OuterIn[d];
            double end = src[last].Real;
            double bound = (max ? end > best.Real : end < best.Real) ? end : best.Real;

            var real = Vector256.Create(bound, limit, bound, limit);
            var both = Vector256.Create(best.Real, best.Imaginary, best.Real, best.Imaginary);
            long winner = 0;
            var cursor = new AxisArgCursor(p);
            for (long r = 0; r < p.OuterTotal; r++)
            {
                Complex* x = src + cursor.In;
                for (long i = 0; i < p.AxisLength; i++, x += stride)
                {
                    if (i + 1 < p.AxisLength)
                    {
                        var pair = Vector256.Create(Vector128.Load((double*)x), Vector128.Load((double*)(x + stride)));
                        if (max ? Vector256.LessThanAll(pair, real) || Vector256.LessThanOrEqualAll(pair, both)
                                : Vector256.GreaterThanAll(pair, real) || Vector256.GreaterThanOrEqualAll(pair, both))
                        {
                            i++;
                            x += stride;
                            continue;
                        }
                    }

                    Complex v = *x;
                    // The unmatched tail of an odd row must observe the same
                    // bound. An unordered imaginary component always wins.
                    if ((max ? v.Real < bound : v.Real > bound) && !double.IsNaN(v.Imaginary))
                        continue;
                    if (!TRule.Better(v, best))
                        continue;
                    winner = cursor.Out + i * p.LaneOutStride;
                    if (TRule.Decided(v))
                        return winner;
                    best = v;
                    bound = v.Real;
                    real = Vector256.Create(bound, limit, bound, limit);
                    both = Vector256.Create(v.Real, v.Imaginary, v.Real, v.Imaginary);
                }
                cursor.Advance();
            }
            return winner;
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
