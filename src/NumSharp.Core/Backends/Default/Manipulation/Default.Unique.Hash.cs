using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Sorting;
using NumSharp.Backends.Unmanaged;
using NumSharp.Backends.Unmanaged.Pooling;
using SysUnsafe = System.Runtime.CompilerServices.Unsafe;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // ============================================================================
        //  HASH fast path for unique_values / unique_counts on INTEGER-FAMILY dtypes.
        //
        //  NumPy's _unique_hash (numpy/_core/src/multiarray/unique.cpp) dedups with a
        //  std::unordered_set for exactly the integer + complex dtypes — plain floats are
        //  NOT in its function map, so they fall through to the sort path. We mirror that
        //  structure: integers dedup through a purpose-built open-addressing table (then a
        //  sort of the typically-small unique set), which is far cheaper than the O(n log n)
        //  sort of the whole array for a small set. One-byte keys can index the table directly.
        //  Complex has its own table below. Floats, half and decimal take the sort path.
        //
        //  Semantics are IDENTICAL to the sort path for integers: the output is the SORTED
        //  set of distinct values (counts aligned to it). Integer bit patterns are a bijection
        //  with their values, so bitwise dedup + numeric sort == the sort-path result.
        // ============================================================================

        /// <summary>
        ///     Sorted unique values for <c>np.unique_values</c>. Integer-family dtypes take the
        ///     hash path; everything else routes through the existing sort path (equal_nan=False).
        /// </summary>
        /// <param name="a">The numeric operand (any layout; only read).</param>
        /// <returns>The sorted distinct values, a fresh 1-D array of <paramref name="a"/>'s dtype (a float's NaNs last,
        ///     each distinct).</returns>
        /// <remarks>NumPy returns its hash set's iteration order for the integer and complex dtypes; this returns them
        ///     sorted (the same set: the documented divergence of <c>np.unique_values</c>).</remarks>
        internal NDArray uniqueValuesFast(NDArray a)
        {
            switch (a.typecode)
            {
                case NPTypeCode.Boolean: return UniqueHashSortedInt<bool>(a, wantCounts: false).values;
                case NPTypeCode.Byte: return UniqueHashSortedInt<byte>(a, wantCounts: false).values;
                case NPTypeCode.SByte: return UniqueHashSortedInt<sbyte>(a, wantCounts: false).values;
                case NPTypeCode.Int16: return UniqueHashSortedInt<short>(a, wantCounts: false).values;
                case NPTypeCode.UInt16: return UniqueHashSortedInt<ushort>(a, wantCounts: false).values;
                case NPTypeCode.Int32: return UniqueHashSortedInt<int>(a, wantCounts: false).values;
                case NPTypeCode.UInt32: return UniqueHashSortedInt<uint>(a, wantCounts: false).values;
                case NPTypeCode.Int64: return UniqueHashSortedInt<long>(a, wantCounts: false).values;
                case NPTypeCode.UInt64: return UniqueHashSortedInt<ulong>(a, wantCounts: false).values;
                case NPTypeCode.Char: return UniqueHashSortedInt<char>(a, wantCounts: false).values;
                case NPTypeCode.Complex: return UniqueHashSortedComplex(a, wantCounts: false).values;
                // Half/Single/Double take the SORT path (NumPy's own choice — floats are NOT in its
                // hash map): NumPy sorts them with SIMD vqsort, and a hash regresses ~2x on all-unique
                // input (insert N + scalar-sort N) with no cheap way to detect that cardinality. Decimal
                // needs value-equality (1.0m != 1.00m by bits), so it sorts too.
                default: return UniqueCompute(a, false, false, false, axis: null, equal_nan: false)[0];
            }
        }

        /// <summary>
        ///     Sorted unique values + counts for <c>np.unique_counts</c>. Integer-family dtypes
        ///     take the hash path; everything else routes through the sort path (equal_nan=False).
        /// </summary>
        /// <param name="a">The numeric operand (any layout; only read).</param>
        /// <returns>[values, counts]: the sorted distinct values and their int64 occurrence counts.</returns>
        internal NDArray[] uniqueCountsFast(NDArray a)
        {
            switch (a.typecode)
            {
                case NPTypeCode.Boolean: { var (v, c) = UniqueHashSortedInt<bool>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.Byte: { var (v, c) = UniqueHashSortedInt<byte>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.SByte: { var (v, c) = UniqueHashSortedInt<sbyte>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.Int16: { var (v, c) = UniqueHashSortedInt<short>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.UInt16: { var (v, c) = UniqueHashSortedInt<ushort>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.Int32: { var (v, c) = UniqueHashSortedInt<int>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.UInt32: { var (v, c) = UniqueHashSortedInt<uint>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.Int64: { var (v, c) = UniqueHashSortedInt<long>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.UInt64: { var (v, c) = UniqueHashSortedInt<ulong>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.Char: { var (v, c) = UniqueHashSortedInt<char>(a, wantCounts: true); return new[] { v, c }; }
                case NPTypeCode.Complex: { var (v, c) = UniqueHashSortedComplex(a, wantCounts: true); return new[] { v, c }; }
                // Half/Single/Double/Decimal take the SORT path — see uniqueValuesFast.
                default: return UniqueCompute(a, false, false, true, axis: null, equal_nan: false);
            }
        }

        /// <summary>
        ///     Open-addressing (linear-probe) dedup of an integer-family array, returning the SORTED
        ///     distinct values and — when <paramref name="wantCounts"/> — the aligned occurrence counts
        ///     (int64). The table grows on demand (load factor ≤ 0.5) so memory stays O(unique), not O(n).
        /// </summary>
        /// <typeparam name="T">The integer-family element type (bool and char included).</typeparam>
        /// <param name="a">The operand (any layout; only read).</param>
        /// <param name="wantCounts">Also count each distinct value's occurrences.</param>
        /// <returns>The sorted values and, when <paramref name="wantCounts"/>, the aligned int64 counts (null
        ///     otherwise).</returns>
        /// <remarks>
        ///     <para>
        ///     When enough distinct values have been seen, an LSD radix sort of the whole line finishes the job.
        ///     Past 2^28 elements the method hands the operand to
        ///     np.unique's flat path; that path's own hash routes stop at the same bound, so the two cannot recurse.
        ///     </para>
        /// </remarks>
        private unsafe (NDArray values, NDArray counts) UniqueHashSortedInt<T>(NDArray a, bool wantCounts)
            where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            long n = a.size;
            if (n == 0)
            {
                var emptyV = NewArray(a.typecode, Shape.Vector(0), false);
                var emptyC = wantCounts
                    ? NewArray(NPTypeCode.Int64, Shape.Vector(0), false)
                    : null;
                return (emptyV, emptyC);
            }

            // The table is int-indexed; for arrays beyond this bound fall back to the sort path
            // (correct, and n this large means the whole-array sort is not the bottleneck anyway).
            if (n > (1L << 28))
            {
                var r = UniqueCompute(a, false, false, wantCounts, axis: null, equal_nan: false);
                return (r[0], wantCounts ? r[1] : null);
            }

            // A direct table can count an integer interval without hashing
            // or sorting. Establish the whole interval before allocating.
            if (sizeof(T) > 1 && n >= 512)
            {
                var small = a.typecode switch
                {
                    NPTypeCode.Int16 => UniqueInterval<short>(a, wantCounts),
                    NPTypeCode.UInt16 or NPTypeCode.Char => UniqueInterval<ushort>(a, wantCounts),
                    NPTypeCode.Int32 => UniqueInterval<int>(a, wantCounts),
                    NPTypeCode.UInt32 => UniqueInterval<uint>(a, wantCounts),
                    NPTypeCode.Int64 => UniqueInterval<long>(a, wantCounts),
                    NPTypeCode.UInt64 => UniqueInterval<ulong>(a, wantCounts),
                    _ => default
                };
                if (small.values is not null) return small;
            }

            // A ravel owns or retains its buffer through the whole scan, including offset views.
            using var flat = a.ravel();
            T* data = (T*)flat.Address + flat.Shape.offset;
            if (sizeof(T) == 1)
                return UniqueByteKeys((byte*)data, (int)n, a.typecode, wantCounts);

            // Stop growing the table when sorting the live entries would itself be a large
            // comparison sort. Use observed distinct keys, with a floor for small sets and
            // the original L2 limit on large arrays. The radix route returns the same sorted set.
            long hashLimit = Math.Clamp(n / 8, 2048, 1L << 17);

            int cap = 1024;
            var table = new T[cap];
            var used = new bool[cap];
            var cnt = wantCounts ? new long[cap] : null;
            int mask = cap - 1;
            int uniqueCount = 0;

            for (int i = 0; i < n; i++)
            {
                // Grow at load factor 0.5, rehashing existing entries into a table twice the size.
                if (uniqueCount >= (cap >> 1))
                {
                    int ncap = cap << 1;
                    var nt = new T[ncap];
                    var nu = new bool[ncap];
                    var nc = wantCounts ? new long[ncap] : null;
                    int nmask = ncap - 1;
                    for (int s = 0; s < cap; s++)
                    {
                        if (!used[s]) continue;
                        int hh = (int)(HashKey(table[s]) & (ulong)nmask);
                        while (nu[hh]) hh = (hh + 1) & nmask;
                        nu[hh] = true;
                        nt[hh] = table[s];
                        if (wantCounts) nc[hh] = cnt[s];
                    }
                    table = nt; used = nu; cnt = nc; cap = ncap; mask = nmask;
                }

                T v = data[i];
                int h = (int)(HashKey(v) & (ulong)mask);
                while (used[h])
                {
                    if (table[h].Equals(v)) { if (wantCounts) cnt[h]++; goto matched; }
                    h = (h + 1) & mask;
                }
                used[h] = true;
                table[h] = v;
                if (wantCounts) cnt[h] = 1;
                uniqueCount++;
                if (uniqueCount >= hashLimit)
                {
                    var sorted = flat.flatten();
                    AxisSort.SortInPlace(sorted, 0);
                    var outputs = EmitOutputs<T>(sorted, null, false, false, wantCounts, false);
                    return (outputs[0], wantCounts ? outputs[1] : null);
                }
                matched: ;
            }

            // Sort the live entries directly in the result, carrying counts along.
            var values = NDArray.ForOverwrite(a.dtype, Shape.Vector(uniqueCount), this);
            var counts = wantCounts ? NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(uniqueCount), this) : null;
            var uv = new Span<T>(values.Address, uniqueCount);
            var uc = wantCounts ? new Span<long>(counts.Address, uniqueCount) : default;
            int j = 0;
            for (int s = 0; s < cap; s++)
            {
                if (!used[s]) continue;
                uv[j] = table[s];
                if (wantCounts) uc[j] = cnt[s];
                j++;
            }
            if (wantCounts) uv.Sort(uc);
            else uv.Sort();
            return (values, counts);
        }

        /// <summary>
        ///     Direct-address table for one-byte keys. Visit the occupied slots in sorted order
        ///     so no sort or copied keys are needed. The hash route is limited to 2^28 inputs.
        /// </summary>
        private unsafe (NDArray values, NDArray counts) UniqueByteKeys(byte* data, int n, NPTypeCode type, bool wantCounts)
        {
            Span<int> freq = stackalloc int[256];
            freq.Clear();
            for (int i = 0; i < n; i++) freq[data[i]]++;
            // A bool view can hold any nonzero byte. NumPy keeps the smallest such byte
            // after sorting and treats every nonzero entry as part of its true run.
            if (type == NPTypeCode.Boolean)
            {
                int first = 1;
                while (first < 256 && freq[first] == 0) first++;
                if (first < 256)
                {
                    freq[first] = n - freq[0];
                    freq[(first + 1)..].Clear();
                }
            }
            int count = 0;
            for (int i = 0; i < 256; i++)
                if (freq[i] != 0) count++;
            var values = NDArray.ForOverwrite(type, Shape.Vector(count), this);
            var counts = wantCounts ? NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(count), this) : null;
            byte* dst = (byte*)values.Address;
            long* sizes = wantCounts ? (long*)counts.Address : null;
            int sign = type == NPTypeCode.SByte ? 128 : 0;
            for (int i = 0, j = 0; i < 256; i++)
            {
                int key = i ^ sign;
                if (freq[key] == 0) continue;
                dst[j] = (byte)key;
                if (wantCounts) sizes[j] = freq[key];
                j++;
            }
            return (values, counts);
        }

        // Count an exact integer interval. The float specializations require
        // an integer at every position and reject negative zero before any
        // conversion, so all accepted keys round-trip to the original bits.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IntervalKey<T>(T value, ulong bias, out ulong key)
            where T : unmanaged, INumber<T>, IMinMaxValue<T>
        {
            if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            {
                double x = double.CreateChecked(value);
                int k = unchecked((int)x);
                key = unchecked((ulong)(long)k - bias);
                return k == x && BitConverter.DoubleToInt64Bits(x) != long.MinValue;
            }
            key = unchecked(ulong.CreateTruncating(value) - bias);
            return true;
        }

        // Sorted values and counts are independent of traversal order.
        // Scan dense F order linearly and count repeated axes just once.
        // Unusual inputs fall back before an output is allocated.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private unsafe (NDArray values, NDArray counts) UniqueInterval<T>(NDArray a, bool wantCounts)
            where T : unmanaged, INumber<T>, IMinMaxValue<T>
        {
            var shape = a.Shape;
            int cols = (int)shape.size, rows = 1, multiple = 1;
            long inner = 1, outer = 0;
            bool multiAxis = false;
            if (!shape.IsContiguous && !shape.IsFContiguous)
            {
                cols = (int)shape.dimensions[^1];
                inner = shape.strides[^1];
                multiAxis = a.ndim > 2;
                if (multiAxis && (cols < 32 || typeof(T) == typeof(float) || typeof(T) == typeof(double)))
                    return default;
                for (int d = 0; d < a.ndim - 1; d++)
                {
                    if (shape.strides[d] == 0) multiple *= (int)shape.dimensions[d];
                    else rows *= (int)shape.dimensions[d];
                }
                if (a.ndim == 2) outer = shape.strides[0];
                if (inner == 0)
                {
                    multiple *= cols;
                    cols = 1;
                }
            }

            T* data = (T*)a.Address + shape.offset;
            bool real = typeof(T) == typeof(double) || typeof(T) == typeof(float);
            ulong bias = real ? 1UL << 63 : ulong.CreateTruncating(T.MinValue);
            if (!IntervalKey(data[0], bias, out ulong low)) return default;
            // Include both ends before committing to a histogram. Prefixes
            // alone underestimate the interval of a sorted or reversed view.
            long end = multiAxis ? IntervalRowOffset(shape, rows - 1) : (rows - 1) * outer;
            if (!IntervalKey(data[end + (cols - 1) * inner], bias, out ulong lastKey)) return default;
            ulong high = System.Math.Max(lastKey, low);
            low = System.Math.Min(lastKey, low);
            int capacity = System.Math.Min(System.Math.Max(rows * cols, 512), 1 << 20);
            if (high - low >= (ulong)capacity) return default;
            for (int i = 1; i < System.Math.Min(64, cols); i++)
            {
                if (!IntervalKey(data[i * inner], bias, out ulong key)) return default;
                low = System.Math.Min(low, key);
                high = System.Math.Max(high, key);
                if (high - low >= (ulong)capacity) return default;
            }

            int bins = high - low < 256 ? 512 : capacity;
            // Prefer a zero origin when the sample is nonnegative and
            // fits. Otherwise center the window on the observed range.
            ulong zero = unchecked(0UL - bias);
            if (low >= zero && high - zero < (ulong)bins)
                low = zero >= 128 && high - zero < 128 ? zero - 128 : zero;
            else
            {
                ulong pad = ((ulong)bins - 1 - (high - low)) >> 1;
                low = System.Math.Min(low - System.Math.Min(pad, low), ulong.MaxValue - ((ulong)bins - 1));
            }

            long bytes = (long)bins * sizeof(int);
            IntPtr buffer = bins <= 512 ? IntPtr.Zero : SizeBucketedBufferPool.Take(bytes);
            try
            {
                Span<int> freq = bins <= 512 ? stackalloc int[bins] : new Span<int>((void*)buffer, bins);
                freq.Clear();
                ulong origin = unchecked(low + bias);
                int last = 0;
                int first = bins;
                for (int row = 0; row < rows; row++)
                {
                    T* ptr = data + (multiAxis ? IntervalRowOffset(shape, row) : row * outer);
                    for (int i = 0; i < cols; i++, ptr += inner)
                    {
                        if (!IntervalKey(*ptr, origin, out ulong key) || key >= (ulong)bins)
                            return default;
                        freq[(int)key]++;
                        if (multiple > 1) first = System.Math.Min(first, (int)key);
                        last = System.Math.Max(last, (int)key);
                    }
                }
                int distinct = 0;
                if (multiple == 1) first = 0;
                for (int i = first; i <= last; i++) distinct += freq[i] != 0 ? 1 : 0;
                var values = NDArray.ForOverwrite(a.typecode, Shape.Vector(distinct), this);
                var counts = wantCounts ? NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(distinct), this) : null;
                T* dst = (T*)values.Address;
                long* sizes = wantCounts ? (long*)counts.Address : null;
                for (int i = first, j = 0; i <= last; i++)
                {
                    if (freq[i] == 0) continue;
                    ulong bits = unchecked(origin + (uint)i);
                    dst[j] = real ? T.CreateTruncating(unchecked((long)bits)) : T.CreateTruncating(bits);
                    if (wantCounts) sizes[j] = (long)freq[i] * multiple;
                    j++;
                }
                return (values, counts);
            }
            finally
            {
                if (buffer != IntPtr.Zero) SizeBucketedBufferPool.Return(buffer, bytes);
            }
        }

        // A zero-stride axis was folded into the multiplicity above,
        // so it contributes neither a coordinate nor an offset here.
        private static long IntervalRowOffset(in Shape shape, int row)
        {
            long offset = 0;
            for (int d = shape.NDim - 2; d >= 0 && row != 0; d--)
            {
                if (shape.strides[d] == 0) continue;
                int extent = (int)shape.dimensions[d];
                offset += (row % extent) * shape.strides[d];
                row /= extent;
            }
            return offset;
        }

        /// <summary>
        ///     Hashes an integer-family value by its raw bits (a bijection with the value, so it is
        ///     consistent with <see cref="IEquatable{T}"/> equality) through the splitmix64 finalizer.
        ///     The <c>SizeOf&lt;T&gt;</c> tests are JIT constants per instantiation, so exactly one
        ///     branch survives per specialized method. A full-avalanche finalizer is REQUIRED (not a
        ///     single Fibonacci multiply): float bit patterns for integer-valued doubles (1.0, 2.0,
        ///     4.0 …) carry their discriminating bits high and have ZERO low bits, so a low-bits table
        ///     index off a single multiply collapsed them all into one bucket (~500 probes/element).
        /// </summary>
        /// <typeparam name="T">The element type (1, 2, 4 or 8 bytes).</typeparam>
        /// <param name="v">The value.</param>
        /// <returns>The 64-bit hash; the table index is its low bits.</returns>
        [MethodImpl(OptimizeAndInline)]
        private static ulong HashKey<T>(T v) where T : unmanaged
        {
            ulong k;
            if (SysUnsafe.SizeOf<T>() == 8) k = SysUnsafe.As<T, ulong>(ref v);
            else if (SysUnsafe.SizeOf<T>() == 4) k = SysUnsafe.As<T, uint>(ref v);
            else if (SysUnsafe.SizeOf<T>() == 2) k = SysUnsafe.As<T, ushort>(ref v);
            else k = SysUnsafe.As<T, byte>(ref v);
            return UniqueSplitmix(k);
        }

        /// <summary>splitmix64 finalizer — avalanches every input bit into the low bits used as the table index.</summary>
        /// <param name="k">The raw key bits.</param>
        /// <returns>The mixed bits.</returns>
        [MethodImpl(OptimizeAndInline)]
        private static ulong UniqueSplitmix(ulong k)
        {
            k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9UL;
            k = (k ^ (k >> 27)) * 0x94D049BB133111EBUL;
            return k ^ (k >> 31);
        }

        // ============================================================================
        //  COMPLEX hash path under equal_nan=False.
        //
        //  NumPy hashes int + COMPLEX (both are in its _unique_hash map) and sorts floats. We match
        //  that selection: complex dedups here (NumPy's scalar lexicographic complex sort is slow, so
        //  the hash is a clean 3-6x win), while Half/Single/Double keep the sort path (NumPy sorts
        //  them with SIMD vqsort, and a hash regresses ~2x on all-unique input — insert N + scalar
        //  sort N — with no cheap way to detect that cardinality up front).
        //
        //  Two rules make the bitwise integer machinery reusable: any-NaN complex is partitioned out
        //  (each is DISTINCT under equal_nan=False — NumPy's equal_complex is false for two of them — and
        //  appended after the sorted finite set in NumPy's complex sort order, SortNaNPartsInNumPyOrder), and
        //  -0.0 is normalized to +0.0 PER COMPONENT for HASHING only — the FIRST-occurrence original
        //  bits are stored (NumPy keeps the first element's signed zero), and equality is Complex `==`
        //  (IEEE per component: -0.0 == +0.0). The finite set is lex-sorted (real, then imaginary).
        // ============================================================================

        /// <summary>The lexicographic complex order (real part, then imaginary part) the finite set is sorted by.</summary>
        private static readonly IComparer<Complex> ComplexLexComparer = Comparer<Complex>.Create((x, y) =>
        {
            int c = x.Real.CompareTo(y.Real);
            return c != 0 ? c : x.Imaginary.CompareTo(y.Imaginary);
        });

        /// <summary>
        ///     NumPy's <c>_unique_hash</c> for complex128 (<c>unique.cpp</c>'s <c>unique_numeric</c> with
        ///     <c>hash_complex</c> / <c>equal_complex</c>), then the sort of the distinct values: each equality class keeps
        ///     its FIRST element in C order (bits included, so the first of <c>+0.0</c> / <c>-0.0</c>).
        /// </summary>
        /// <param name="a">The complex128 operand (any layout; only read).</param>
        /// <param name="wantCounts">Also count each class's elements.</param>
        /// <param name="equalNan">NumPy's <c>equal_nan</c>: true makes every value with a NaN part ONE class (kept as the
        ///     first such value in C order, sorted last); false keeps each NaN distinct, appended in NumPy's complex sort
        ///     order (<see cref="SortNaNPartsInNumPyOrder"/>; equal ones in input order, where NumPy's are in its hash
        ///     table's order).</param>
        /// <returns>The sorted values and, when <paramref name="wantCounts"/>, the aligned int64 counts.</returns>
        /// <remarks>
        ///     With <paramref name="equalNan"/> the caller (np.unique's values-only path) keeps arrays above 2^28 elements on
        ///     the sort path: this method's own large-array bail-out re-enters np.unique, which would come back here.
        /// </remarks>
        private unsafe (NDArray values, NDArray counts) UniqueHashSortedComplex(NDArray a, bool wantCounts, bool equalNan = false)
        {
            long n = a.size;
            if (n == 0)
            {
                var ev = NewArray(NPTypeCode.Complex, Shape.Vector(0), false);
                var ec = wantCounts ? NewArray(NPTypeCode.Int64, Shape.Vector(0), false) : null;
                return (ev, ec);
            }
            if (n > (1L << 28))
            {
                var r = UniqueCompute(a, false, false, wantCounts, axis: null, equal_nan: false);
                return (r[0], wantCounts ? r[1] : null);
            }

            using var flat = a.ravel();
            Complex* data = (Complex*)flat.Address + flat.Shape.offset;
            List<Complex> nans = null;
            // equal_nan: NumPy's hash_complex sends every value with a NaN part to bucket 0 and equal_complex calls two such
            // values equal, so the class keeps the first one inserted; its count is every NaN-part value.
            long nanClassCount = 0;

            int cap = 1024;
            var table = new Complex[cap];
            var used = new bool[cap];
            var cnt = wantCounts ? new long[cap] : null;
            int mask = cap - 1;
            int uniqueCount = 0;
            // One look at the cardinality a sixteenth of the way through a long line (ComplexHashCheckpointMinLength's
            // remarks): more than 90% distinct so far means the argsort route is faster for the whole line.
            long checkpoint = n >= ComplexHashCheckpointMinLength && !DisableComplexHashCheckpoint ? n / 16 : -1;

            // The insert loop runs to the checkpoint, the test runs once, and the loop resumes to the end: the hot loop
            // carries no per-element test (with one inside, the 1,000-element high-cardinality cells ran ~10 µs slower).
            long stop = checkpoint > 0 ? checkpoint : n;
            int i = 0;
            while (true)
            {
                for (; i < stop; i++)
                {
                    Complex c = data[i];
                    if (double.IsNaN(c.Real) || double.IsNaN(c.Imaginary))
                    {
                        // equal_nan: one class, the first NaN-part value kept; otherwise each NaN is distinct.
                        if (!equalNan || nans is null)
                            (nans ??= new List<Complex>()).Add(c);
                        nanClassCount++;
                        continue;
                    }
                    Complex normed = NormalizeZeros(c);                        // -0.0 -> +0.0 per component, for HASHING only

                    if (uniqueCount >= (cap >> 1))
                    {
                        int ncap = cap << 1;
                        var nt = new Complex[ncap]; var nu = new bool[ncap]; var nc = wantCounts ? new long[ncap] : null;
                        int nmask = ncap - 1;
                        for (int s = 0; s < cap; s++)
                        {
                            if (!used[s]) continue;
                            int hh = (int)(HashKeyComplex(NormalizeZeros(table[s])) & (ulong)nmask);
                            while (nu[hh]) hh = (hh + 1) & nmask;
                            nu[hh] = true; nt[hh] = table[s]; if (wantCounts) nc[hh] = cnt[s];
                        }
                        table = nt; used = nu; cnt = nc; cap = ncap; mask = nmask;
                    }

                    int h = (int)(HashKeyComplex(normed) & (ulong)mask);
                    while (used[h])
                    {
                        if (table[h] == c) { if (wantCounts) cnt[h]++; goto matched; }   // Complex ==: -0.0 == +0.0 per component
                        h = (h + 1) & mask;
                    }
                    used[h] = true; table[h] = c; if (wantCounts) cnt[h] = 1; uniqueCount++;   // store FIRST-occurrence bits
                    matched: ;
                }
                if (stop == n)
                    break;
                // At the checkpoint: more than 90% distinct so far hands the line over.
                if (uniqueCount * 10L > checkpoint * 9L)
                {
                    ComplexHashCheckpointHandOffs++;
                    // The same answer, faster from here; the extracted elements go along (no second copy of the line).
                    return ArgsortedHashAnswer(flat, n, wantCounts, equalNan);
                }
                stop = n;
            }

            int total = uniqueCount + (nans?.Count ?? 0);
            var values = NDArray.ForOverwrite(a.dtype, Shape.Vector(total), this);
            var counts = wantCounts ? NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(total), this) : null;
            var dst = new Span<Complex>(values.Address, total);
            var freq = wantCounts ? new Span<long>(counts.Address, total) : default;
            SortDistinctComplex(table, used, cnt, dst[..uniqueCount], wantCounts ? freq[..uniqueCount] : default);

            // NumPy sorts NaN-part values after the finite set. A collapsed class keeps
            // the first input representative, already picked while hashing.
            if (nans is not null)
            {
                if (!equalNan && nans.Count > 1) SortNaNPartsInNumPyOrder(nans);
                for (int j = 0; j < nans.Count; j++) dst[uniqueCount + j] = nans[j];
                if (wantCounts) freq[uniqueCount..].Fill(equalNan ? nanClassCount : 1);
            }
            return (values, counts);
        }

        /// <summary>
        ///     The shortest line the complex hash path checks the cardinality of: a sixteenth of it (the checkpoint) is then
        ///     at least 2,048 elements. Below it the hash runs to the end (a short line's routes differ by microseconds).
        /// </summary>
        /// <remarks>
        ///     <para>
        ///     The rule (the checkpoint test in <see cref="UniqueHashSortedComplex"/>): a sixteenth of the way through a line
        ///     of at least this many elements, more than 90% of the elements seen being distinct hands the line to the stable
        ///     argsort route (<see cref="ArgsortedHashAnswer"/>), which gives the same values and counts.
        ///     </para>
        ///     <para>
        ///     Why there: over 100K and 1M elements drawn uniformly from D values (1% NaN parts, two P-cores) the hash costs
        ///     about 15 ns an element plus about 110 ns per distinct value (an insert that misses the caches, its share of
        ///     the sort), the argsort route about 50-70 ns an element: D/n = 0.001 hash 1.9 / 21 ms, argsort 4.3 / 53 ms;
        ///     D/n = 0.2 hash 4.4 / 53 ms, argsort 5.0 / 61 ms; D/n = 0.9 hash 9.3 / 121 ms, argsort 6.0 / 73 ms. The routes
        ///     break even near D = 0.3 n. For uniformly drawn values, the share of distinct elements among the first n/16 is
        ///     (1 - e^-x) / x with x = n / (16 D): 91% for D = 0.32 n, 79% for D = 0.13 n, 97% for D = 0.9 n. A line that is
        ///     not uniform can be misjudged; both routes give the same answer, and the worse one costs at most about twice
        ///     the better one near the boundary.
        ///     </para>
        /// </remarks>
        private const long ComplexHashCheckpointMinLength = 32768;

        /// <summary>
        ///     Test and benchmark hook: true runs the complex hash path to the end whatever the cardinality (no checkpoint),
        ///     so the two routes can be compared on one line. Per thread, false by default.
        /// </summary>
        [ThreadStatic] internal static bool DisableComplexHashCheckpoint;

        /// <summary>Test hook: how many lines this thread's complex hash path handed to the argsort route at its checkpoint.</summary>
        [ThreadStatic] internal static int ComplexHashCheckpointHandOffs;

        /// <summary>
        ///     The complex hash path's answer computed from the stable argsort instead (what the hash path hands a high-
        ///     cardinality line to, and what <see cref="uniqueValuesOnlyComplex"/> computes above 2^28 elements): the
        ///     argsort statements without an index or an inverse, then, under <paramref name="equalNan"/>, the collapsed NaN
        ///     class represented by its first value in C order as NumPy's hash set keeps it.
        /// </summary>
        /// <param name="a">The complex128 operand (any layout; only read).</param>
        /// <param name="n">Its element count (positive, at most <see cref="Array.MaxLength"/>).</param>
        /// <param name="wantCounts">Also return the counts.</param>
        /// <param name="equalNan">NumPy's <c>equal_nan</c>.</param>
        /// <returns>The sorted values and, when <paramref name="wantCounts"/>, the aligned int64 counts (null otherwise).</returns>
        private (NDArray values, NDArray counts) ArgsortedHashAnswer(NDArray a, long n, bool wantCounts, bool equalNan)
        {
            var r = uniqueFlatArgsorted<Complex>(a, n, false, false, wantCounts, equalNan);
            if (equalNan)
                KeepFirstNaNPartInCOrder(r[0], a);
            return (r[0], wantCounts ? r[1] : null);
        }

        /// <summary>
        ///     From this many distinct values on the hash path sorts them with the radix argsort
        ///     (<see cref="SortDistinctComplex"/>); below it with <see cref="ComplexLexComparer"/>. Measured on distinct
        ///     values (i9-13900K, one core, best of 9): the comparison sort 25 µs for 1,000 values, 179 µs for 2,000, 14.4 ms
        ///     for 80,000; the radix route (an NDArray copy, the argsort, the gather) 40 µs, 91 µs and 4.8 ms.
        /// </summary>
        private const int RadixDistinctComplexMin = 2048;

        /// <summary>
        ///     Sort the NaN-free entries of the complex hash table directly into the output prefix.
        ///     Small sets sort in place. For a large set, gather the radix order into the result,
        ///     using the spent table's count column to carry the corresponding frequencies.
        /// </summary>
        private unsafe void SortDistinctComplex(Complex[] table, bool[] used, long[] counts,
            Span<Complex> dst, Span<long> freq)
        {
            bool radix = dst.Length >= RadixDistinctComplexMin;
            using var keys = radix ? NDArray.ForOverwrite(NPTypeCode.Complex, Shape.Vector(dst.Length), this) : null;
            var live = radix ? new Span<Complex>(keys.Address, dst.Length) : dst;
            Span<long> sizes = radix ? counts.AsSpan() : freq;
            for (int s = 0, j = 0; s < used.Length; s++)
            {
                if (!used[s]) continue;
                live[j] = table[s];
                if (counts != null) sizes[j] = counts[s]; // j <= s, so no unread count is overwritten
                j++;
            }
            if (!radix)
            {
                if (counts != null) dst.Sort(freq, ComplexLexComparer);
                else dst.Sort(ComplexLexComparer);
                return;
            }

            using var order = AxisSort.ArgSort(keys, 0, NPY_SORTKIND.NPY_STABLESORT);
            long* perm = (long*)order.Address;
            for (int i = 0; i < dst.Length; i++)
            {
                int source = (int)perm[i];
                dst[i] = live[source];
                if (counts != null) freq[i] = sizes[source];
            }
        }

        /// <summary>
        ///     Sorts complex values that have a NaN part into NumPy's complex sort order (<c>CDOUBLE_LT</c>): <c>R+nanj</c>
        ///     by R, then <c>nan+Rj</c> by R, then <c>nan+nanj</c>. Equal values (both zeros are equal; every
        ///     <c>nan+nanj</c> is equal) keep their input order: NumPy sorts its hash table's output, so its order of equal
        ///     values is the table's iteration order, which follows the C++ library's bucket layout and is not reproduced.
        /// </summary>
        /// <param name="nans">The values, in input order (each with a NaN part); sorted in place.</param>
        private static void SortNaNPartsInNumPyOrder(List<Complex> nans)
        {
            var keyed = new NaNPartKey[nans.Count];
            for (int i = 0; i < keyed.Length; i++)
                keyed[i] = new NaNPartKey(nans[i], i);
            // A generic span sort over a struct comparer: the comparison is devirtualized, and the position in the key
            // makes the (unstable) introsort's order a total, stable one.
            keyed.AsSpan().Sort(default(NaNPartKeyComparer));
            for (int i = 0; i < keyed.Length; i++)
                nans[i] = keyed[i].Value;
        }

        /// <summary>A complex value with a NaN part and the key NumPy's complex order sorts it by.</summary>
        private readonly struct NaNPartKey
        {
            /// <summary>0 for <c>R+nanj</c>, 1 for <c>nan+Rj</c>, 2 for <c>nan+nanj</c>: the classes' order in <c>CDOUBLE_LT</c>.</summary>
            public readonly int Class;

            /// <summary>R, the part that is not NaN (0 for <c>nan+nanj</c>, whose values are all equal).</summary>
            public readonly double Key;

            /// <summary>The value's position in the input, which breaks ties.</summary>
            public readonly int Position;

            /// <summary>The value itself (its bits are kept).</summary>
            public readonly Complex Value;

            /// <summary>Classifies <paramref name="z"/>.</summary>
            /// <param name="z">A value with a NaN part.</param>
            /// <param name="position">Its position in the input.</param>
            public NaNPartKey(Complex z, int position)
            {
                bool reNaN = double.IsNaN(z.Real);
                Class = !reNaN ? 0 : double.IsNaN(z.Imaginary) ? 2 : 1;
                Key = Class == 0 ? z.Real : Class == 1 ? z.Imaginary : 0.0;
                Position = position;
                Value = z;
            }
        }

        /// <summary>Orders <see cref="NaNPartKey"/>s by class, then key (IEEE: both zeros equal), then position.</summary>
        private readonly struct NaNPartKeyComparer : IComparer<NaNPartKey>
        {
            /// <summary>Compares two keyed values.</summary>
            /// <param name="x">The first.</param>
            /// <param name="y">The second.</param>
            /// <returns>Negative, zero or positive as <paramref name="x"/> sorts before, with or after <paramref name="y"/>
            ///     (zero only for the same position).</returns>
            public int Compare(NaNPartKey x, NaNPartKey y)
            {
                if (x.Class != y.Class) return x.Class < y.Class ? -1 : 1;
                if (x.Key < y.Key) return -1;
                if (x.Key > y.Key) return 1;
                return x.Position.CompareTo(y.Position);
            }
        }

        /// <summary>Collapses signed zeros (-0.0→+0.0) per component so ±0 variants share a hash bucket.</summary>
        /// <param name="c">A complex value without NaN.</param>
        /// <returns>The value with each zero part made <c>+0.0</c> (used for hashing only; the table keeps the original
        ///     bits).</returns>
        [MethodImpl(OptimizeAndInline)]
        private static Complex NormalizeZeros(Complex c)
            => new Complex(c.Real == 0.0 ? 0.0 : c.Real, c.Imaginary == 0.0 ? 0.0 : c.Imaginary);

        /// <summary>Hashes a normalized (-0.0→+0.0, non-NaN) complex value by its two components' raw bits.</summary>
        /// <param name="v">The normalized value.</param>
        /// <returns>The 64-bit hash; the table index is its low bits.</returns>
        [MethodImpl(OptimizeAndInline)]
        private static ulong HashKeyComplex(Complex v)
        {
            ulong r = (ulong)BitConverter.DoubleToInt64Bits(v.Real);
            ulong im = (ulong)BitConverter.DoubleToInt64Bits(v.Imaginary);
            return UniqueSplitmix((r * 0x9E3779B97F4A7C15UL) ^ (im * 0xC2B2AE3D27D4EB4FUL));
        }
    }
}
