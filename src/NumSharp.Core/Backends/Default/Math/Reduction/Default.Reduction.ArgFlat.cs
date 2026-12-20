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
            // Two surviving runs exclude singleton, broadcast and coalesced axes.
            // Only in this case is row * cols + x the original flat index.
            bool matrix = rank == 2 && runs == 2 && Avx2.IsSupported;
            switch (a.GetTypeCode)
            {
                case NPTypeCode.Boolean: index = FlatArg<byte, ArgMaxBoolRule, ArgMinBoolRule>(src, plan, isMax); break;
                case NPTypeCode.Byte: index = FlatArgInt<byte>(src, plan, isMax, matrix); break;
                case NPTypeCode.SByte: index = FlatArgInt<sbyte>(src, plan, isMax, matrix); break;
                case NPTypeCode.Int16: index = FlatArgInt<short>(src, plan, isMax, matrix); break;
                case NPTypeCode.Char:
                case NPTypeCode.UInt16: index = FlatArgInt<ushort>(src, plan, isMax, matrix); break;
                case NPTypeCode.Int32: index = FlatArgInt<int>(src, plan, isMax, matrix); break;
                case NPTypeCode.UInt32: index = FlatArgInt<uint>(src, plan, isMax, matrix); break;
                case NPTypeCode.Int64: index = FlatArgInt<long>(src, plan, isMax, matrix); break;
                case NPTypeCode.UInt64: index = FlatArgInt<ulong>(src, plan, isMax, matrix); break;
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

        private static unsafe long FlatArgInt<T>(void* src, in AxisArgPlan plan, bool isMax, bool matrix)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            if (matrix)
            {
                T* data = (T*)src + plan.SrcBase;
                long rows = plan.OuterTotal, cols = plan.AxisLength;
                long dy = plan.OuterIn[0], dx = plan.AxisStride;
                // Screening pays off across many short rows. Keep the existing
                // one-pass reduction for a few rows or very long inner runs.
                if (rows >= 8 && cols <= 1024 && dx is 1 or -1 or 2 or -2 or 3 or -3)
                    return isMax ? FoldIntegerRows<T, ArgMaxIntRule<T>>(data, rows, cols, dy, dx)
                                 : FoldIntegerRows<T, ArgMinIntRule<T>>(data, rows, cols, dy, dx);
                if (dy is 1 or -1 && rows >= 2 * Vector256<T>.Count && cols <= 1024)
                {
                    // Keep the original column scan for fewer than four columns.
                    if (!isMax && typeof(T) == typeof(sbyte) && cols >= 4)
                        return FoldInt8MinBlocks((sbyte*)data, rows, cols, dy, dx);
                    if (isMax && typeof(T) == typeof(int) && cols >= 16)
                        return FoldInt32MaxColumns((int*)data, rows, cols, dy, dx);
                    return isMax ? FoldIntegerColumns<T, ArgMaxIntRule<T>>(data, rows, cols, dy, dx)
                                 : FoldIntegerColumns<T, ArgMinIntRule<T>>(data, rows, cols, dy, dx);
                }
            }
            return FlatArg<T, ArgMaxIntRule<T>, ArgMinIntRule<T>>(src, plan, isMax);
        }

        // An integer extremum must at least match the best corner. Start one
        // representable value short of it so that the first equal element in
        // logical order wins. A strict improvement over the first sample makes
        // the adjustment safe at either end of the integer range.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe T IntegerCornerBound<T, TRule>(T* p, long lastRow, long lastCol)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T> where TRule : struct, IArgRule<T>
        {
            T bound = p[lastRow + lastCol];
            if (TRule.Better(p[lastRow], bound)) bound = p[lastRow];
            if (TRule.Better(p[lastCol], bound)) bound = p[lastCol];
            if (!TRule.Better(bound, *p)) return *p;
            return typeof(TRule) == typeof(ArgMaxIntRule<T>) ? bound - T.One : bound + T.One;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static unsafe bool ScanIntegerRow<T, TRule>(T* p, long row, long cols, long dx, ref T best, ref long winner)
            where T : unmanaged where TRule : struct, IArgRule<T>
        {
            for (long x = 0; x < cols; x++, p += dx)
            {
                T v = *p;
                if (!TRule.Better(v, best)) continue;
                best = v;
                winner = row * cols + x;
                if (TRule.Decided(best)) return true;
            }
            return false;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldIntegerRows<T, TRule>(T* p, long rows, long cols, long dy, long dx)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T> where TRule : struct, IArgRule<T>
        {
            if (TRule.Decided(*p)) return 0;
            T best = IntegerCornerBound<T, TRule>(p, (rows - 1) * dy, (cols - 1) * dx);
            long winner = 0;
            int lanes = Vector256<T>.Count;
            int step = (int)Math.Abs(dx);
            long span = step * (cols - 1) + 1;
            if (cols <= 3)
                return FoldTinyRows<T, TRule>(p, rows, cols, dy, dx, best);

            // When the bound is one, zero is the only strict improvement.
            // Either the first value is one, or a corner is known to be zero.
            if (typeof(TRule) == typeof(ArgMinIntRule<uint>) && dx == 1 && cols >= 4 * Vector256<uint>.Count && best == T.One)
                return FindZeroInUInt32Rows((uint*)p, rows, cols, dy);

            var target = Vector256.Create(best);
            // Screen in increasing address order. Only a hit needs a scan in
            // logical order to find the first index. Advance by a multiple
            // of the stride so lane zero is always a sample. An end-aligned
            // load must instead select its last lane and count backwards.
            long reverse = dx < 0 ? 1 - span : 0;
            if (sizeof(T) == 8 && step == 3)
            {
                // A four-lane physical window advances just one sample at this
                // stride. Pack four selected values instead. The last group
                // starts at column cols - 4, so even the final read is in range.
                long lastGroup = (cols - 4) * 3;
                for (long y = 0; y < rows; y++, p += dy)
                {
                    T* low = p + reverse;
                    var hits = TRule.BetterMask(LoadArg64Lanes(low + lastGroup, 3), target);
                    for (long at = 0; at < lastGroup; at += 12)
                        hits |= TRule.BetterMask(LoadArg64Lanes(low + at, 3), target);
                    if (hits == Vector256<T>.Zero) continue;
                    if (ScanIntegerRow<T, TRule>(p, y, cols, dx, ref best, ref winner)) return winner;
                    target = Vector256.Create(best);
                }
                return winner;
            }
            uint valid = step == 3 ? 0x49249249u : step == 2 ? 0x55555555u : uint.MaxValue;
            int advance = step == 3 ? lanes - lanes % 3 : lanes;
            long end = span - lanes;
            if (end < 0)
            {
                // Pack overlapping loads from both ends. Four or more logical
                // elements guarantee at least four bytes inside the row.
                int half = span >= Vector128<T>.Count ? Vector128<T>.Count
                    : span >= 8 / sizeof(T) ? 8 / sizeof(T) : 4;
                uint first = (1u << half) - 1;
                uint last = valid << ((half - 1) % step);
                uint selected = (first & valid) | ((first & last) << half);
                for (long y = 0; y < rows; y++, p += dy)
                {
                    T* low = p + reverse;
                    T* high = low + span - half;
                    var pair = half == Vector128<T>.Count
                        ? Vector256.Create(Vector128.Load(low), Vector128.Load(high))
                        : half * sizeof(T) == 8
                            ? Vector128.Create(Unsafe.ReadUnaligned<ulong>(low), Unsafe.ReadUnaligned<ulong>(high))
                                .As<ulong, T>().ToVector256()
                            : Vector256.CreateScalar(Unsafe.ReadUnaligned<uint>(low))
                                .WithElement(1, Unsafe.ReadUnaligned<uint>(high)).As<uint, T>();
                    if ((TRule.BetterMask(pair, target).ExtractMostSignificantBits() & selected) == 0)
                        continue;
                    if (ScanIntegerRow<T, TRule>(p, y, cols, dx, ref best, ref winner)) return winner;
                    target = Vector256.Create(best);
                }
                return winner;
            }
            uint tail = valid << ((lanes - 1) % step);
            for (long y = 0; y < rows; y++, p += dy)
            {
                T* low = p + reverse;
                var hit = Vector256<T>.Zero;
                long at = 0;
                for (; at + 3 * advance < end; at += 4 * advance)
                {
                    var a = TRule.BetterMask(Vector256.Load(low + at), target);
                    var b = TRule.BetterMask(Vector256.Load(low + at + advance), target);
                    var c = TRule.BetterMask(Vector256.Load(low + at + 2 * advance), target);
                    var d = TRule.BetterMask(Vector256.Load(low + at + 3 * advance), target);
                    hit |= (a | b) | (c | d);
                }
                for (; at < end; at += advance)
                    hit |= TRule.BetterMask(Vector256.Load(low + at), target);
                var last = TRule.BetterMask(Vector256.Load(low + end), target);
                if (((hit.ExtractMostSignificantBits() & valid) | (last.ExtractMostSignificantBits() & tail)) == 0)
                    continue;
                if (ScanIntegerRow<T, TRule>(p, y, cols, dx, ref best, ref winner)) return winner;
                target = Vector256.Create(best);
            }
            return winner;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FindZeroInUInt32Rows(uint* p, long rows, long cols, long dy)
        {
            int lanes = Vector256<uint>.Count;
            for (long y = 0; y < rows; y++, p += dy)
            {
                // The end-aligned load may overlap the main loop. It always
                // stays inside the row, excluding zero-filled padding.
                var minima = Vector256.Load(p + cols - lanes);
                long at = 0;
                for (; at + 4 * lanes <= cols; at += 4 * lanes)
                {
                    var a = Vector256.Min(Vector256.Load(p + at), Vector256.Load(p + at + lanes));
                    var b = Vector256.Min(Vector256.Load(p + at + 2 * lanes), Vector256.Load(p + at + 3 * lanes));
                    minima = Vector256.Min(minima, Vector256.Min(a, b));
                }
                for (; at < cols - lanes; at += lanes)
                    minima = Vector256.Min(minima, Vector256.Load(p + at));
                if (Vector256.EqualsAny(minima, Vector256<uint>.Zero))
                    return y * cols + new ReadOnlySpan<uint>(p, (int)cols).IndexOf(0u);
            }
            return 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldTinyRows<T, TRule>(T* p, long rows, long cols, long dy, long dx, T best)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T> where TRule : struct, IArgRule<T>
        {
            long winner = 0;
            for (long y = 0; y < rows; y++, p += dy)
            {
                if (TRule.Better(*p, best)) { best = *p; winner = y * cols; }
                if (TRule.Better(p[dx], best)) { best = p[dx]; winner = y * cols + 1; }
                if (cols == 3 && TRule.Better(p[2 * dx], best)) { best = p[2 * dx]; winner = y * cols + 2; }
                if (TRule.Decided(best)) return winner;
            }
            return winner;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldIntegerColumns<T, TRule>(T* p, long rows, long cols, long dy, long dx)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T> where TRule : struct, IArgRule<T>
        {
            if (TRule.Decided(*p)) return 0;
            T best = IntegerCornerBound<T, TRule>(p, (rows - 1) * dy, (cols - 1) * dx);
            long winner = 0;
            int lanes = Vector256<T>.Count;
            // A whole column block can be expensive when an absolute extremum
            // occurs near the start. Seed the bound with a short C-order prefix.
            if (ScanIntegerRow<T, TRule>(p, 0, Math.Min(cols, lanes), dx, ref best, ref winner)) return winner;
            var target = Vector256.Create(best);
            for (long y = 0; y < rows; y += lanes)
            {
                // A transposed view has adjacent rows. Test all columns of a
                // block together, then resolve hits in C order. The final
                // block can overlap because equal values never replace a winner.
                long at = Math.Min(y, rows - lanes);
                T* q = p + (dy < 0 ? -at - (lanes - 1) : at);
                var mask = Vector256<T>.Zero;
                for (long x = 0; x < cols; x++, q += dx)
                    mask |= TRule.BetterMask(Vector256.Load(q), target);
                if (mask == Vector256<T>.Zero) continue;
                for (long j = at; j < at + lanes; j++)
                    if (ScanIntegerRow<T, TRule>(p + j * dy, j, cols, dx, ref best, ref winner)) return winner;
                target = Vector256.Create(best);
            }
            return winner;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldInt32MaxColumns(int* p, long rows, long cols, long dy, long dx)
        {
            int lanes = Vector256<int>.Count;
            int best = *p;
            if (best == int.MaxValue) return 0;
            long first = 0;
            if (ScanIntegerRow<int, ArgMaxIntRule<int>>(p, 0, lanes, dx, ref best, ref first))
                return first;

            long bestRow = 0;
            for (long y = 0; y < rows; y += lanes)
            {
                // Each lane tracks a row. Anchor the last load inside the view.
                // Revisited rows cannot win twice because improvements are strict.
                long at = Math.Min(y, rows - lanes);
                int* column = p + (dy < 0 ? -at - (lanes - 1) : at);
                var maxima = Vector256.Create(int.MinValue);
                long x = 0;
                for (; x + 3 < cols; x += 4, column += 4 * dx)
                {
                    var a = Vector256.Max(Vector256.Load(column), Vector256.Load(column + dx));
                    var b = Vector256.Max(Vector256.Load(column + 2 * dx), Vector256.Load(column + 3 * dx));
                    maxima = Vector256.Max(maxima, Vector256.Max(a, b));
                }
                for (; x < cols; x++, column += dx)
                    maxima = Vector256.Max(maxima, Vector256.Load(column));

                // Resolve rows in C order, including when row addresses decrease.
                uint hits = Vector256.GreaterThan(maxima, Vector256.Create(best)).ExtractMostSignificantBits();
                while (hits != 0)
                {
                    int bit = dy > 0 ? BitOperations.TrailingZeroCount(hits) : BitOperations.Log2(hits);
                    int value = maxima[bit];
                    if (value > best)
                    {
                        best = value;
                        bestRow = at + (dy > 0 ? bit : lanes - 1 - bit);
                    }
                    hits &= ~(1u << bit);
                }
                if (best == int.MaxValue) break;
            }

            // Only the winning row needs a second pass for its first matching column.
            int* row = p + bestRow * dy;
            for (long x = 0; x < cols; x++, row += dx)
                if (*row == best) return bestRow * cols + x;
            return first;
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe long FoldInt8MinBlocks(sbyte* p, long rows, long cols, long dy, long dx)
        {
            if (*p == sbyte.MinValue) return 0;
            sbyte best = IntegerCornerBound<sbyte, ArgMinIntRule<sbyte>>(p, (rows - 1) * dy, (cols - 1) * dx);
            long winner = 0;
            int lanes = Vector256<sbyte>.Count;
            if (ScanIntegerRow<sbyte, ArgMinIntRule<sbyte>>(p, 0, Math.Min(cols, lanes), dx, ref best, ref winner))
                return winner;
            var target = Vector256.Create(best);
            for (long y = 0; y < rows; y += lanes)
            {
                long at = Math.Min(y, rows - lanes);
                sbyte* column = p + (dy < 0 ? -at - (lanes - 1) : at);
                var minima = Vector256.Create(sbyte.MaxValue);
                long x = 0;
                for (; x + 3 < cols; x += 4, column += 4 * dx)
                {
                    var a = Vector256.Min(Vector256.Load(column), Vector256.Load(column + dx));
                    var b = Vector256.Min(Vector256.Load(column + 2 * dx), Vector256.Load(column + 3 * dx));
                    minima = Vector256.Min(minima, Vector256.Min(a, b));
                }
                for (; x < cols; x++, column += dx)
                    minima = Vector256.Min(minima, Vector256.Load(column));

                // One lane per row. Resolve only rows that could improve the
                // bound. If any row reaches -128, the first such row wins.
                uint possible = Vector256.LessThan(minima, target).ExtractMostSignificantBits();
                if (possible == 0) continue;
                uint absolute = Vector256.Equals(minima, Vector256.Create(sbyte.MinValue)).ExtractMostSignificantBits();
                if (absolute != 0) possible = absolute;
                while (possible != 0)
                {
                    int bit = dy > 0 ? BitOperations.TrailingZeroCount(possible) : BitOperations.Log2(possible);
                    long row = at + (dy > 0 ? bit : lanes - 1 - bit);
                    if (ScanIntegerRow<sbyte, ArgMinIntRule<sbyte>>(p + row * dy, row, cols, dx, ref best, ref winner))
                        return winner;
                    possible &= ~(1u << bit);
                }
                target = Vector256.Create(best);
            }
            return winner;
        }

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
