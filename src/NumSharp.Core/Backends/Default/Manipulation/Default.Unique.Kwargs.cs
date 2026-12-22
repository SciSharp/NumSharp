using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using SysUnsafe = System.Runtime.CompilerServices.Unsafe;
using NumSharp.Backends;
using NumSharp.Backends.Sorting;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // ============================================================
        //  FLAT (no axis) — sort + mask path (NumPy algorithm)
        //
        //  NumPy's _unique1d (numpy/lib/_arraysetops_impl.py):
        //      if return_index or return_inverse: perm = ar.argsort(kind=...); aux = ar[perm]
        //      else:                              ar.sort(); aux = ar
        //      mask = run starts (aux[1:] != aux[:-1]); equal_nan makes the trailing NaN run one run
        //      ret = aux[mask], perm[mask], inverse (cumsum(mask) - 1 scattered through perm), counts (run lengths)
        //
        //  Routes here:
        //      float16 / float32 / float64 / complex128 with an index or an inverse (and every float16 call, complex128
        //          counts): those statements over NumPy's stable argsort order (uniqueFlatArgsorted).
        //      float32 / float64 values only or counts only: the NaNs partitioned to the tail in the order NumPy's sort
        //          leaves them (x86-simd-sort's swap pass, every NaN's bits kept since NumPy 2.5), the prefix radix-sorted;
        //          complex values only: NumPy's hash path (a high-cardinality line, and above
        //          2^28 elements every line, gets the same answer from the stable argsort).
        //      the integer family, char, bool: the hash paths for values or counts alone (Default.Unique.Hash.cs), a
        //          stable radix argsort and gather for an index or an inverse; decimal: the BCL sort.
        //      above Array.MaxLength elements: the long-indexed fallback (uniqueFlatSortedLong*).
        // ============================================================

        /// <summary>
        ///     The flat (<c>axis=None</c>, or a 1-D input) numeric unique: dispatches on the operand's dtype to the
        ///     sort + mask pipeline of its family (the integer-family generic path, or the NaN-aware Half / Single /
        ///     Double / Complex paths, which are the only ones <paramref name="equal_nan"/> reaches).
        /// </summary>
        /// <param name="a">The numeric operand (any layout; only read).</param>
        /// <param name="return_index">Also return each unique value's first-occurrence index (flat, C order).</param>
        /// <param name="return_inverse">Also return the indices into the values that rebuild the flattened input.</param>
        /// <param name="return_counts">Also return each unique value's occurrence count.</param>
        /// <param name="equal_nan">For the float and complex dtypes: true collapses every NaN into one value, false keeps
        ///     each NaN distinct. Ignored by the other dtypes, which hold no NaN.</param>
        /// <returns>[values, index?, inverse?, counts?] in NumPy's order: the values sorted in <paramref name="a"/>'s dtype,
        ///     the index outputs int64. The inverse has the input's shape for an N-D input; the caller
        ///     (<see cref="UniqueCompute"/>) reshapes it to the input's shape in every case, as NumPy does.</returns>
        /// <exception cref="NotSupportedException">A dtype outside the 15 numeric ones (a text array reaching this route is a
        ///     bug in the caller, which routes text first).</exception>
        private NDArray[] uniqueFlatKwargs(NDArray a, bool return_index, bool return_inverse, bool return_counts, bool equal_nan)
        {
            switch (a.typecode)
            {
                case NPTypeCode.Boolean: return uniqueFlatSorted<bool>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Byte: return uniqueFlatSorted<byte>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.SByte: return uniqueFlatSorted<sbyte>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Int16: return uniqueFlatSorted<short>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.UInt16: return uniqueFlatSorted<ushort>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Int32: return uniqueFlatSorted<int>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.UInt32: return uniqueFlatSorted<uint>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Int64: return uniqueFlatSorted<long>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.UInt64: return uniqueFlatSorted<ulong>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Char: return uniqueFlatSorted<char>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Decimal: return uniqueFlatSorted<decimal>(a, return_index, return_inverse, return_counts);
                case NPTypeCode.Half: return uniqueFlatFloat<Half>(a, return_index, return_inverse, return_counts, equal_nan);
                case NPTypeCode.Single: return uniqueFlatFloat<float>(a, return_index, return_inverse, return_counts, equal_nan);
                case NPTypeCode.Double: return uniqueFlatFloat<double>(a, return_index, return_inverse, return_counts, equal_nan);
                case NPTypeCode.Complex: return uniqueFlatSortedComplex(a, return_index, return_inverse, return_counts, equal_nan);
                default: throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Flat integer, boolean, char and decimal inputs. Keep the small-set hash for values or counts.
        ///     With indices, reuse the stable radix order. Decimal uses an exact fixed-point key
        ///     when possible. Otherwise the emit takes the minimum index per run after a BCL sort.
        /// </summary>
        private unsafe NDArray[] uniqueFlatSorted<T>(NDArray a, bool return_index, bool return_inverse, bool return_counts)
            where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            long n = a.size;
            if (n == 0) return BuildEmptyResults<T>(return_index, return_inverse, return_counts);
            if (!IsManagedSortableLength(n))
                return uniqueFlatSortedLong<T>(a, n, return_index, return_inverse, return_counts, firstNaN: -1);

            bool indexed = return_index || return_inverse;
            if (typeof(T) != typeof(decimal))
            {
                if (indexed)
                    return uniqueFlatArgsorted<T>(a, n, return_index, return_inverse, return_counts, false);
                if (n <= (1L << 28))
                {
                    var (values, counts) = UniqueHashSortedInt<T>(a, return_counts);
                    return return_counts ? new[] { values, counts } : new[] { values };
                }
            }

            var sorted = a.flatten();
            NDArray order = null;
            if (typeof(T) == typeof(decimal))
            {
                if (indexed) order = NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(n), this);
                long* indices = indexed ? (long*)order.Address : null;
                if (n < DecimalUniqueRadixMin || !TrySortUniqueDecimal((decimal*)sorted.Address, indices, (int)n))
                {
                    var keys = new Span<T>(sorted.Address, (int)n);
                    if (indexed)
                    {
                        var perm = new Span<long>(indices, (int)n);
                        for (int i = 0; i < perm.Length; i++) perm[i] = i;
                        keys.Sort(perm);
                    }
                    else keys.Sort();
                }
            }
            else AxisSort.SortInPlace(sorted, 0);
            return EmitOutputs<T>(sorted, order, return_index, return_inverse, return_counts, false);
        }

        /// <summary>
        ///     NumPy's _unique1d sorts a private flat copy for float32/64 values and counts. Its
        ///     default sort and the stable index sort have different NaN and signed-zero tie orders.
        ///     Half always uses the stable gather to retain the original payload and sign bits.
        /// </summary>
        private NDArray[] uniqueFlatFloat<T>(NDArray a, bool return_index, bool return_inverse, bool return_counts, bool equal_nan)
            where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            long n = a.size;
            if (n == 0) return BuildEmptyResults<T>(return_index, return_inverse, return_counts);
            if (!IsManagedSortableLength(n))
                return uniqueFlatSortedLongFloat<T>(a, n, equal_nan, return_index, return_inverse, return_counts);
            if (return_index || return_inverse || typeof(T) == typeof(Half))
                return uniqueFlatArgsorted<T>(a, n, return_index, return_inverse, return_counts, equal_nan);

            if (n >= 512 && n <= 1L << 28)
            {
                var small = typeof(T) == typeof(double)
                    ? UniqueInterval<double>(a, return_counts)
                    : UniqueInterval<float>(a, return_counts);
                if (small.values is not null)
                    return return_counts ? new[] { small.values, small.counts } : new[] { small.values };
            }

            var sorted = a.flatten();
            SortUniqueFloats(sorted);
            return EmitOutputs<T>(sorted, null, false, false, return_counts, equal_nan);
        }

        /// <summary>
        ///     The flat unique of a complex128 operand. A values-only call is NumPy's hash path whatever
        ///     <paramref name="equal_nan"/> is (each equality class keeps its first element in C order; under
        ///     <paramref name="equal_nan"/> every value with a NaN part is one class, otherwise each is a value of its own,
        ///     sorted last in NumPy's complex order); every other call is NumPy's argsort and gather
        ///     (<see cref="uniqueFlatArgsorted{T}"/>), whose argsort orders the NaN classes as NumPy's complex sort does.
        /// </summary>
        /// <param name="a">The operand (any layout; only read).</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <param name="equal_nan">True: every value with a NaN part is one value; false: each is a value of its own.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="uniqueFlatKwargs"/>).</returns>
        private unsafe NDArray[] uniqueFlatSortedComplex(NDArray a, bool return_index, bool return_inverse, bool return_counts, bool equal_nan)
        {
            long n = a.size;
            if (n == 0) return BuildEmptyResults<Complex>(return_index, return_inverse, return_counts);

            // Values only: NumPy's _unique1d takes its C++ hash path for complex (unique.cpp) whatever equal_nan is, and
            // sorts the result. Each equality class is represented by its FIRST element in C order (+0.0 and -0.0 one
            // class); under equal_nan all values with a NaN part are one class (np.unique([nan+0j, 1j, 1+nanj]) is
            // [1j, nan+0j]), otherwise each is a value, in NumPy's complex order (np.unique([1+nanj, nan+2j],
            // equal_nan=False) puts R+nanj first). Above 2^28 elements the hash bails to this method, so those take
            // uniqueValuesOnlyComplex, the same answer from the stable argsort.
            if (!return_index && !return_inverse && !return_counts)
                return new[] { n <= (1L << 28)
                    ? UniqueHashSortedComplex(a, wantCounts: false, equalNan: equal_nan).values
                    : uniqueValuesOnlyComplex(a, n, equal_nan) };

            if (!IsManagedSortableLength(n))
                return uniqueFlatSortedLongComplex(a, n, equal_nan, return_index, return_inverse, return_counts);

            // An index, an inverse or counts: NumPy's argsort-and-gather statements (uniqueFlatArgsorted), whose argsort
            // orders the NaN classes as NumPy's complex sort does. NumPy sorts in place for counts alone; its complex sort
            // keeps the bits, so only the order of equal values could differ.
            return uniqueFlatArgsorted<Complex>(a, n, return_index, return_inverse, return_counts, equal_nan);
        }

        /// <summary>
        ///     The values-only complex128 route above 2^28 elements, where the hash path bails: the hash path's answer from
        ///     the stable argsort (<see cref="ArgsortedHashAnswer"/>: <see cref="uniqueFlatArgsorted{T}"/> without outputs).
        ///     The sorted distinct values, each class represented by its first element in input order (the stable order's
        ///     run start); the values with a NaN part sorted last in NumPy's complex order, each a value without
        ///     <paramref name="equal_nan"/> and one value with it, represented by the first of them in C order as NumPy's
        ///     hash set keeps it (<see cref="KeepFirstNaNPartInCOrder"/>).
        /// </summary>
        /// <param name="a">The complex128 operand (any layout; only read).</param>
        /// <param name="n">Its element count (positive).</param>
        /// <param name="equal_nan">True keeps one value with a NaN part, false every one.</param>
        /// <returns>The sorted distinct values (those with a NaN part last), a fresh 1-D complex128 array.</returns>
        private unsafe NDArray uniqueValuesOnlyComplex(NDArray a, long n, bool equal_nan)
        {
            if (!IsManagedSortableLength(n))
                return uniqueFlatSortedLongComplex(a, n, equal_nan, false, false, false)[0];

            return ArgsortedHashAnswer(a, n, wantCounts: false, equalNan: equal_nan).values;
        }

        /// <summary>
        ///     NumPy's hash-path representative of a collapsed NaN class: when the sorted distinct values end with a value
        ///     that has a NaN part (the run <c>equal_nan</c> collapsed, represented by the first such value in sorted order),
        ///     overwrites it with the first such value of <paramref name="a"/> in C order, the one NumPy's hash set keeps
        ///     (it inserts in C order, keeps the first of an equality class, and makes every value with a NaN part one
        ///     class under <c>equal_nan</c>).
        /// </summary>
        /// <param name="values">The sorted distinct values: a fresh, writeable, C-contiguous 1-D complex128 array.</param>
        /// <param name="a">The operand the values came from (any layout; only read).</param>
        private static unsafe void KeepFirstNaNPartInCOrder(NDArray values, NDArray a)
        {
            long m = values.size;
            Complex* v = (Complex*)values.Address;   // fresh and C-contiguous: its first element is at its base
            if (m == 0 || !IsNaNKey(v[m - 1]))
                return;
            long n = a.size;
            if (a.Shape.IsContiguous)
            {
                // Base address PLUS the shape's offset: a contiguous view may keep the base with a non-zero offset.
                Complex* src = (Complex*)a.Address + a.Shape.offset;
                for (long i = 0; i < n; i++)
                    if (IsNaNKey(src[i])) { v[m - 1] = src[i]; return; }
            }
            else
            {
                using var flat = a.flat;   // the C-order flattening (a copy for this layout)
                Complex* src = (Complex*)flat.Address;
                Func<long, long> getOffset = flat.Shape.GetOffset_1D;
                for (long i = 0; i < n; i++)
                {
                    Complex z = src[getOffset(i)];
                    if (IsNaNKey(z)) { v[m - 1] = z; return; }
                }
            }
        }

        /// <summary>
        ///     NumPy's perm = ar.argsort(...), aux = ar[perm]. Read a single C-order ravel for both
        ///     operations. The permutation and gather are fresh owning arrays, eligible for return
        ///     as indices and values. The engine's boundary scope reclaims unreturned scratch.
        /// </summary>
        [NDAnchored]
        private unsafe NDArray[] uniqueFlatArgsorted<T>(NDArray a, long n, bool return_index, bool return_inverse,
            bool return_counts, bool equal_nan) where T : unmanaged, IEquatable<T>
        {
            using var ravel = a.ndim == 1 && a.Shape.IsContiguous ? null : a.ravel();
            var flat = ravel ?? a;
            T* src = (T*)flat.Address + flat.Shape.offset;
            NDArray order;
            if (typeof(T) == typeof(double) && n <= RadixSort.InsertionThreshold64)
            {
                order = NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(n), this);
                ArgSortShortUniqueDouble((double*)src, (long*)order.Address, (int)n);
            }
            else order = AxisSort.ArgSort(flat, 0, NPY_SORTKIND.NPY_STABLESORT);
            var sorted = NDArray.ForOverwrite(a.dtype, Shape.Vector(n), this);
            long* perm = (long*)order.Address;
            T* aux = (T*)sorted.Address;
            for (int i = 0; i < (int)n; i++) aux[i] = src[perm[i]];
            return EmitOutputs<T>(sorted, order, return_index, return_inverse, return_counts, equal_nan);
        }

        // IEEE != keeps every NaN distinct, unlike IEquatable<T>.Equals. NumPy's equal_nan
        // override is applied to the sorted tail once, before both passes.
        [MethodImpl(OptimizeAndInline)]
        private static bool StartsRun<T>(T x, T y) where T : unmanaged, IEquatable<T>
        {
            if (typeof(T) == typeof(bool)) return (SysUnsafe.As<T, byte>(ref x) == 0) != (SysUnsafe.As<T, byte>(ref y) == 0);
            if (typeof(T) == typeof(double)) return (double)(object)x != (double)(object)y;
            if (typeof(T) == typeof(float)) return (float)(object)x != (float)(object)y;
            if (typeof(T) == typeof(Half)) return (Half)(object)x != (Half)(object)y;
            if (typeof(T) == typeof(Complex)) return (Complex)(object)x != (Complex)(object)y;
            return !x.Equals(y);
        }

        /// <summary>
        ///     Count NumPy's adjacent differences without allocating a mask. A vector compares
        ///     [i-1, i+w-1) with [i, i+w), including the pair across each vector boundary.
        /// </summary>
        private static unsafe int CountRuns<T>(T* keys, int length) where T : unmanaged, IEquatable<T>
        {
            int count = 1, i = 1;
            if (Vector256.IsHardwareAccelerated && Vector256<T>.IsSupported)
            {
                int width = Vector256<T>.Count;
                for (; i <= length - width; i += width)
                {
                    var equal = Vector256.Equals(Vector256.Load(keys + i - 1), Vector256.Load(keys + i));
                    count += width - BitOperations.PopCount(equal.ExtractMostSignificantBits());
                }
            }
            for (; i < length; i++)
                if (StartsRun(keys[i], keys[i - 1])) count++;
            return count;
        }

        /// <summary>
        ///     Emit aux[mask], perm[mask], the scattered ranks and run lengths in NumPy's field order.
        ///     Only fresh, privately sorted storage reaches here. Return it directly when the mask
        ///     is all true. Otherwise gather exact-sized owning outputs together in a single pass.
        ///     The caller reshapes the flat inverse to the operand's shape.
        /// </summary>
        private unsafe NDArray[] EmitOutputs<T>(NDArray sorted, NDArray order, bool return_index, bool return_inverse,
            bool return_counts, bool equal_nan) where T : unmanaged, IEquatable<T>
        {
            int n = (int)sorted.size;
            T* keys = (T*)sorted.Address;
            int length = n;
            // Keep the first sorted NaN (complex: either component). All remaining NaNs
            // still contribute to the last count and scatter to the last rank.
            if (equal_nan && IsNaNKey(keys[n - 1]))
                while (length > 1 && IsNaNKey(keys[length - 2])) length--;

            int count = CountRuns(keys, length);
            var values = count == n ? sorted : NDArray.ForOverwrite(sorted.dtype, Shape.Vector(count), this);
            var indices = !return_index ? null : count == n ? order : NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(count), this);
            var inverse = return_inverse ? NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(n), this) : null;
            var counts = return_counts ? NDArray.ForOverwrite(NPTypeCode.Int64, Shape.Vector(count), this) : null;
            var result = new NDArray[1 + (return_index ? 1 : 0) + (return_inverse ? 1 : 0) + (return_counts ? 1 : 0)];
            result[0] = values;
            int pos = 1;
            if (return_index) result[pos++] = indices;
            if (return_inverse) result[pos++] = inverse;
            if (return_counts) result[pos] = counts;

            long* perm = order is null ? null : (long*)order.Address;
            long* inv = return_inverse ? (long*)inverse.Address : null;
            long* freq = return_counts ? (long*)counts.Address : null;
            if (count == n)
            {
                if (return_inverse)
                    for (int i = 0; i < n; i++) inv[perm[i]] = i;
                if (return_counts) new Span<long>(freq, n).Fill(1);
                return result;
            }

            T* dst = (T*)values.Address;
            long* idx = return_index ? (long*)indices.Address : null;
            int rank = 0, start = 0;
            dst[0] = keys[0];
            if (return_index) idx[0] = perm[0];
            if (return_inverse) inv[perm[0]] = 0;
            for (int i = 1; i < length; i++)
            {
                if (StartsRun(keys[i], keys[i - 1]))
                {
                    if (return_counts) freq[rank] = i - start;
                    start = i;
                    dst[++rank] = keys[i];
                    if (return_index) idx[rank] = perm[i];
                }
                else if (typeof(T) == typeof(decimal) && return_index)
                    idx[rank] = Math.Min(idx[rank], perm[i]); // the BCL pair sort is unstable
                if (return_inverse) inv[perm[i]] = rank;
            }
            if (return_counts) freq[rank] = n - start;
            if (return_inverse)
                for (int i = length; i < n; i++) inv[perm[i]] = rank;
            return result;
        }

        private static bool IsManagedSortableLength(long n) => n <= System.Array.MaxLength;

        /// <summary>
        ///     The outputs of an empty operand: an empty values array of the operand's element type and empty int64 index
        ///     outputs, one per requested flag.
        /// </summary>
        /// <typeparam name="T">The operand's element type.</typeparam>
        /// <param name="return_index">Also return an empty index.</param>
        /// <param name="return_inverse">Also return an empty inverse (1-D: <see cref="UniqueCompute"/> reshapes it to the
        ///     input's shape, e.g. <c>(0, 3)</c>).</param>
        /// <param name="return_counts">Also return empty counts.</param>
        /// <returns>[values, index?, inverse?, counts?], every array of shape <c>(0,)</c>.</returns>
        private NDArray[] BuildEmptyResults<T>(bool return_index, bool return_inverse, bool return_counts) where T : unmanaged
        {
            int outCount = 1 + (return_index ? 1 : 0) + (return_inverse ? 1 : 0) + (return_counts ? 1 : 0);
            var results = new NDArray[outCount];
            results[0] = new NDArray(new ArraySlice<T>(new UnmanagedMemoryBlock<T>(0)), Shape.Vector(0)) { TensorEngine = this };
            int pos = 1;
            if (return_index)
                results[pos++] = new NDArray(new ArraySlice<long>(new UnmanagedMemoryBlock<long>(0)), Shape.Vector(0)) { TensorEngine = this };
            if (return_inverse)
                results[pos++] = new NDArray(new ArraySlice<long>(new UnmanagedMemoryBlock<long>(0)), Shape.Vector(0)) { TensorEngine = this };
            if (return_counts)
                results[pos++] = new NDArray(new ArraySlice<long>(new UnmanagedMemoryBlock<long>(0)), Shape.Vector(0)) { TensorEngine = this };
            return results;
        }

        // ============================================================
        //  AXIS-AWARE unique (slab comparison — unchanged)
        // ============================================================

        /// <summary>
        ///     NumPy's row path of <c>np.unique</c> over a numeric operand (an axis of an N-D input): the axis is moved
        ///     first, each slab (every other axis flattened, C order) is one row, the rows are sorted lexicographically
        ///     with a stable tie-break by input index (NumPy's mergesort of the structured rows), and the distinct rows
        ///     are gathered and moved back to the axis.
        /// </summary>
        /// <param name="a">The operand (two or more dimensions; only read).</param>
        /// <param name="axis">The normalized axis.</param>
        /// <param name="return_index">Also return the first row of each distinct row.</param>
        /// <param name="return_inverse">Also return the reconstruction indices (1-D, as NumPy returns them with an
        ///     axis).</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <param name="equal_nan">Ignored: NumPy's structured rows are not of a float kind, so its NaN branch never runs
        ///     and every NaN row is distinct.</param>
        /// <returns>[values, index?, inverse?, counts?]: the values a view of the gathered rows moved back to the axis
        ///     (<c>flags.owndata</c> False for every axis, as NumPy's <c>reshape_uniq</c> returns), the index outputs fresh
        ///     int64 arrays.</returns>
        /// <exception cref="NotSupportedException">A dtype outside the 15 numeric ones (text takes its own route).</exception>
        /// <remarks>
        ///     <para>
        ///     Rows compare with IEEE <c>&lt;</c> / <c>==</c>, so <c>-0.0</c> and <c>+0.0</c> are equal (the surviving
        ///     row's zeros follow input order) and NaN rows are equal for ordering but distinct for the mask.
        ///     </para>
        ///     <para>
        ///     A numpy.matrix operand is computed as a plain array (the region below). An operand already C-contiguous
        ///     after the move (a view at an offset included: an np.split child) is read in place, NumPy's
        ///     <c>np.ascontiguousarray</c>; the slab helpers read it from its first element, its base address plus its
        ///     offset.
        ///     </para>
        /// </remarks>
        private NDArray[] uniqueAxisKwargs(NDArray a, int axis, bool return_index, bool return_inverse, bool return_counts, bool equal_nan)
        {
            // equal_nan has NO EFFECT on the axis path — NumPy consolidates each slab into a
            // structured scalar whose dtype.kind is 'V', so _unique1d's equal_nan branch (guarded by
            // kind in "cfmM") is skipped and the mask is a plain structured `!=`, under which every
            // NaN slab is DISTINCT (nan != nan) regardless of equal_nan. Accepted for API symmetry.
            _ = equal_nan;
            var moved = axis == 0 ? a : a.TensorEngine.MoveAxis(a, new[] { axis }, new[] { 0 });   // np.moveaxis(a, axis, 0)
            long n = moved.Shape.dimensions[0];

            long slabSize = 1;
            for (int d = 1; d < moved.ndim; d++) slabSize *= moved.Shape.dimensions[d];

            var orig = new int[n];
            for (int i = 0; i < n; i++) orig[i] = i;

            var movedCopy = moved.Shape.IsContiguous ? moved : moved.copy();
            // Stable tie-break by original index: identical slabs (in particular NaN slabs, which
            // compare EQUAL for ordering but are kept DISTINCT by the != mask below) keep input
            // order — reproducing NumPy's mergesort argsort in the axis path.
            System.Array.Sort(orig, (x, y) =>
            {
                int c = CompareSlabs(movedCopy, x, y, slabSize);
                return c != 0 ? c : x.CompareTo(y);
            });

            var sortedKeepIdx = new List<int>();
            var sortedFirstOrig = new List<long>();
            var sortedCounts = new List<long>();
            int prev = -1;
            for (int i = 0; i < n; i++)
            {
                int cur = orig[i];
                if (prev == -1 || !SlabsEqual(movedCopy, prev, cur, slabSize))
                {
                    sortedKeepIdx.Add(cur);
                    sortedFirstOrig.Add(cur);
                    sortedCounts.Add(1);
                }
                else
                {
                    long lastIdx = sortedFirstOrig.Count - 1;
                    if (cur < sortedFirstOrig[(int)lastIdx])
                        sortedFirstOrig[(int)lastIdx] = cur;
                    sortedCounts[(int)lastIdx]++;
                }
                prev = cur;
            }

            int outN = sortedKeepIdx.Count;

            var resultShapeDims = new long[moved.ndim];
            resultShapeDims[0] = outN;
            for (int d = 1; d < moved.ndim; d++)
                resultShapeDims[d] = moved.Shape.dimensions[d];

            var values = GatherSlabs(movedCopy, sortedKeepIdx.ToArray(), slabSize, new Shape(resultShapeDims, copy: false));

            // NumPy's reshape_uniq: `np.moveaxis(uniq, 0, axis)` for every axis, axis 0 included, so the values are always
            // a VIEW of the gathered rows' buffer (flags.owndata False). The gathered owner is left to the caller's scope
            // (np.unique's boundary scope), its buffer kept alive by the view.
            values = values.TensorEngine.MoveAxis(values, new[] { 0 }, new[] { axis });   // np.moveaxis(values, 0, axis)

            var results = new List<NDArray> { values };

            if (return_index)
            {
                var idxBlock = new UnmanagedMemoryBlock<long>(outN);
                var idxSlice = new ArraySlice<long>(idxBlock);
                unsafe
                {
                    long* p = idxBlock.Address;
                    for (int i = 0; i < outN; i++)
                        p[i] = sortedFirstOrig[i];
                }
                results.Add(new NDArray(idxSlice, Shape.Vector(outN)) { TensorEngine = this });
            }

            if (return_inverse)
            {
                var invBlock = new UnmanagedMemoryBlock<long>(n);
                var invSlice = new ArraySlice<long>(invBlock);
                unsafe
                {
                    long* p = invBlock.Address;
                    int keptSlot = -1;
                    int prevSorted = -1;
                    for (int i = 0; i < n; i++)
                    {
                        int cur = orig[i];
                        if (prevSorted == -1 || !SlabsEqual(movedCopy, prevSorted, cur, slabSize))
                            keptSlot++;
                        p[cur] = keptSlot;
                        prevSorted = cur;
                    }
                }
                results.Add(new NDArray(invSlice, Shape.Vector(n)) { TensorEngine = this });
            }

            if (return_counts)
            {
                var cntBlock = new UnmanagedMemoryBlock<long>(outN);
                var cntSlice = new ArraySlice<long>(cntBlock);
                unsafe
                {
                    long* p = cntBlock.Address;
                    for (int i = 0; i < outN; i++)
                        p[i] = sortedCounts[i];
                }
                results.Add(new NDArray(cntSlice, Shape.Vector(outN)) { TensorEngine = this });
            }

            return results.ToArray();
        }

        /// <summary>
        ///     The lexicographic order of two slabs (rows) of a C-contiguous array, dispatched on its dtype: the integer
        ///     family and decimal by <c>CompareTo</c>, the float and complex dtypes by IEEE compares with NaN last.
        /// </summary>
        /// <param name="src">The C-contiguous array whose rows are compared, read from its first element (base address plus
        ///     offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>Negative, zero or positive as row <paramref name="a"/> orders before, with or after row
        ///     <paramref name="b"/>.</returns>
        /// <exception cref="NotSupportedException">A dtype outside the 15 numeric ones.</exception>
        private static int CompareSlabs(NDArray src, int a, int b, long slabSize)
        {
            switch (src.typecode)
            {
                case NPTypeCode.Boolean: return CompareSlabsT<bool>(src, a, b, slabSize);
                case NPTypeCode.Byte: return CompareSlabsT<byte>(src, a, b, slabSize);
                case NPTypeCode.SByte: return CompareSlabsT<sbyte>(src, a, b, slabSize);
                case NPTypeCode.Int16: return CompareSlabsT<short>(src, a, b, slabSize);
                case NPTypeCode.UInt16: return CompareSlabsT<ushort>(src, a, b, slabSize);
                case NPTypeCode.Int32: return CompareSlabsT<int>(src, a, b, slabSize);
                case NPTypeCode.UInt32: return CompareSlabsT<uint>(src, a, b, slabSize);
                case NPTypeCode.Int64: return CompareSlabsT<long>(src, a, b, slabSize);
                case NPTypeCode.UInt64: return CompareSlabsT<ulong>(src, a, b, slabSize);
                case NPTypeCode.Char: return CompareSlabsT<char>(src, a, b, slabSize);
                case NPTypeCode.Half: return CompareSlabsHalf(src, a, b, slabSize);
                case NPTypeCode.Single: return CompareSlabsFloat(src, a, b, slabSize);
                case NPTypeCode.Double: return CompareSlabsDouble(src, a, b, slabSize);
                case NPTypeCode.Decimal: return CompareSlabsT<decimal>(src, a, b, slabSize);
                case NPTypeCode.Complex: return CompareSlabsComplex(src, a, b, slabSize);
                default: throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     The lexicographic order of two rows of a dtype without NaN, element by element with <c>CompareTo</c>.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="src">The C-contiguous array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>The first nonzero element comparison, or 0 for equal rows.</returns>
        private static unsafe int CompareSlabsT<T>(NDArray src, int a, int b, long slabSize)
            where T : unmanaged, IComparable<T>
        {
            T* ptr = (T*)src.Address + src.Shape.offset;
            long aBase = a * slabSize;
            long bBase = b * slabSize;
            for (long k = 0; k < slabSize; k++)
            {
                int c = ptr[aBase + k].CompareTo(ptr[bBase + k]);
                if (c != 0) return c;
            }
            return 0;
        }

        // The CompareSlabs* float/complex orderings use IEEE compares (`<`/`>`), NOT CompareTo, so
        // that -0.0 and +0.0 compare EQUAL (CompareTo would order -0.0 < +0.0) — matching NumPy's
        // structured sort, where the surviving zero's sign follows input order. NaN sorts to the end
        // (all NaN equivalent); the stable tie-break then keeps identical NaN slabs in input order.

        /// <summary>
        ///     The lexicographic order of two float64 rows: IEEE compares (<c>-0.0</c> equals <c>+0.0</c>), a NaN after
        ///     every number, two NaNs equal.
        /// </summary>
        /// <param name="src">The C-contiguous float64 array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>Negative, zero or positive as row <paramref name="a"/> orders before, with or after row
        ///     <paramref name="b"/>.</returns>
        private static unsafe int CompareSlabsDouble(NDArray src, int a, int b, long slabSize)
        {
            double* ptr = (double*)src.Address + src.Shape.offset;
            long aBase = a * slabSize, bBase = b * slabSize;
            for (long k = 0; k < slabSize; k++)
            {
                double x = ptr[aBase + k], y = ptr[bBase + k];
                bool xn = double.IsNaN(x), yn = double.IsNaN(y);
                if (xn || yn) { if (xn && yn) continue; return xn ? 1 : -1; }
                if (x < y) return -1;
                if (x > y) return 1;
            }
            return 0;
        }

        /// <summary>
        ///     <see cref="CompareSlabsDouble"/> for float32 rows.
        /// </summary>
        /// <param name="src">The C-contiguous float32 array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>Negative, zero or positive as row <paramref name="a"/> orders before, with or after row
        ///     <paramref name="b"/>.</returns>
        private static unsafe int CompareSlabsFloat(NDArray src, int a, int b, long slabSize)
        {
            float* ptr = (float*)src.Address + src.Shape.offset;
            long aBase = a * slabSize, bBase = b * slabSize;
            for (long k = 0; k < slabSize; k++)
            {
                float x = ptr[aBase + k], y = ptr[bBase + k];
                bool xn = float.IsNaN(x), yn = float.IsNaN(y);
                if (xn || yn) { if (xn && yn) continue; return xn ? 1 : -1; }
                if (x < y) return -1;
                if (x > y) return 1;
            }
            return 0;
        }

        /// <summary>
        ///     <see cref="CompareSlabsDouble"/> for float16 rows.
        /// </summary>
        /// <param name="src">The C-contiguous float16 array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>Negative, zero or positive as row <paramref name="a"/> orders before, with or after row
        ///     <paramref name="b"/>.</returns>
        private static unsafe int CompareSlabsHalf(NDArray src, int a, int b, long slabSize)
        {
            Half* ptr = (Half*)src.Address + src.Shape.offset;
            long aBase = a * slabSize, bBase = b * slabSize;
            for (long k = 0; k < slabSize; k++)
            {
                Half x = ptr[aBase + k], y = ptr[bBase + k];
                bool xn = Half.IsNaN(x), yn = Half.IsNaN(y);
                if (xn || yn) { if (xn && yn) continue; return xn ? 1 : -1; }
                if (x < y) return -1;
                if (x > y) return 1;
            }
            return 0;
        }

        /// <summary>
        ///     The lexicographic order of two complex128 rows: each element by real part, then imaginary part, with IEEE
        ///     compares; an element with a NaN part after every other, two such elements equal.
        /// </summary>
        /// <param name="src">The C-contiguous complex128 array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>Negative, zero or positive as row <paramref name="a"/> orders before, with or after row
        ///     <paramref name="b"/>.</returns>
        private static unsafe int CompareSlabsComplex(NDArray src, int a, int b, long slabSize)
        {
            Complex* ptr = (Complex*)src.Address + src.Shape.offset;
            long aBase = a * slabSize, bBase = b * slabSize;
            for (long k = 0; k < slabSize; k++)
            {
                Complex x = ptr[aBase + k], y = ptr[bBase + k];
                bool xn = double.IsNaN(x.Real) || double.IsNaN(x.Imaginary);
                bool yn = double.IsNaN(y.Real) || double.IsNaN(y.Imaginary);
                if (xn || yn) { if (xn && yn) continue; return xn ? 1 : -1; }
                if (x.Real < y.Real) return -1;
                if (x.Real > y.Real) return 1;
                if (x.Imaginary < y.Imaginary) return -1;
                if (x.Imaginary > y.Imaginary) return 1;
            }
            return 0;
        }

        // Slab EQUALITY uses IEEE `==` (via `!=`), matching NumPy's structured `!=` mask: NaN != NaN,
        // so every NaN slab is DISTINCT (independent of equal_nan — see uniqueAxisKwargs), while
        // -0.0 == +0.0 collapses signed-zero slabs. Integer/decimal/char have no NaN/-0 so the
        // generic .Equals path (SlabsEqualT) is exact for them.

        /// <summary>
        ///     Whether two rows are equal by NumPy's structured <c>!=</c>: element-wise IEEE equality, so a row with a NaN
        ///     never equals any row (itself included) and <c>-0.0</c> equals <c>+0.0</c>.
        /// </summary>
        /// <param name="src">The C-contiguous array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>True when every element pair is equal.</returns>
        /// <exception cref="NotSupportedException">A dtype outside the 15 numeric ones.</exception>
        private static unsafe bool SlabsEqual(NDArray src, int a, int b, long slabSize)
        {
            switch (src.typecode)
            {
                case NPTypeCode.Boolean: return SlabsEqualT<bool>(src, a, b, slabSize);
                case NPTypeCode.Byte: return SlabsEqualT<byte>(src, a, b, slabSize);
                case NPTypeCode.SByte: return SlabsEqualT<sbyte>(src, a, b, slabSize);
                case NPTypeCode.Int16: return SlabsEqualT<short>(src, a, b, slabSize);
                case NPTypeCode.UInt16: return SlabsEqualT<ushort>(src, a, b, slabSize);
                case NPTypeCode.Int32: return SlabsEqualT<int>(src, a, b, slabSize);
                case NPTypeCode.UInt32: return SlabsEqualT<uint>(src, a, b, slabSize);
                case NPTypeCode.Int64: return SlabsEqualT<long>(src, a, b, slabSize);
                case NPTypeCode.UInt64: return SlabsEqualT<ulong>(src, a, b, slabSize);
                case NPTypeCode.Char: return SlabsEqualT<char>(src, a, b, slabSize);
                case NPTypeCode.Decimal: return SlabsEqualT<decimal>(src, a, b, slabSize);
                case NPTypeCode.Half:
                {
                    Half* ptr = (Half*)src.Address + src.Shape.offset;
                    long aBase = a * slabSize, bBase = b * slabSize;
                    for (long k = 0; k < slabSize; k++)
                        if (ptr[aBase + k] != ptr[bBase + k]) return false;
                    return true;
                }
                case NPTypeCode.Single:
                {
                    float* ptr = (float*)src.Address + src.Shape.offset;
                    long aBase = a * slabSize, bBase = b * slabSize;
                    for (long k = 0; k < slabSize; k++)
                        if (ptr[aBase + k] != ptr[bBase + k]) return false;
                    return true;
                }
                case NPTypeCode.Double:
                {
                    double* ptr = (double*)src.Address + src.Shape.offset;
                    long aBase = a * slabSize, bBase = b * slabSize;
                    for (long k = 0; k < slabSize; k++)
                        if (ptr[aBase + k] != ptr[bBase + k]) return false;
                    return true;
                }
                case NPTypeCode.Complex:
                {
                    Complex* ptr = (Complex*)src.Address + src.Shape.offset;
                    long aBase = a * slabSize, bBase = b * slabSize;
                    for (long k = 0; k < slabSize; k++)
                    {
                        Complex x = ptr[aBase + k], y = ptr[bBase + k];
                        if (x.Real != y.Real || x.Imaginary != y.Imaginary) return false;
                    }
                    return true;
                }
                default: throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Row equality for a dtype without NaN or signed zeros (bool, the integers, char, decimal): element-wise
        ///     <c>Equals</c>, which for decimal is value equality (<c>1.0m</c> equals <c>1.00m</c>).
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="src">The C-contiguous array, read from its first element (base address plus offset).</param>
        /// <param name="a">The first row's index.</param>
        /// <param name="b">The second row's index.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <returns>True when every element pair is equal.</returns>
        private static unsafe bool SlabsEqualT<T>(NDArray src, int a, int b, long slabSize)
            where T : unmanaged, IEquatable<T>
        {
            T* ptr = (T*)src.Address + src.Shape.offset;
            long aBase = a * slabSize, bBase = b * slabSize;
            for (long k = 0; k < slabSize; k++)
            {
                if (!ptr[aBase + k].Equals(ptr[bBase + k])) return false;
            }
            return true;
        }

        /// <summary>
        ///     Gathers the chosen rows of a C-contiguous array into a fresh array, dispatched on its dtype.
        /// </summary>
        /// <param name="src">The C-contiguous array, read from its first element (base address plus offset).</param>
        /// <param name="indices">The rows to copy, in output order.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <param name="outShape">The result's shape (<c>indices.Length</c> rows of the source's other dimensions).</param>
        /// <returns>A fresh C-contiguous array of <paramref name="src"/>'s dtype.</returns>
        /// <exception cref="NotSupportedException">A dtype outside the 15 numeric ones.</exception>
        private unsafe NDArray GatherSlabs(NDArray src, int[] indices, long slabSize, Shape outShape)
        {
            switch (src.typecode)
            {
                case NPTypeCode.Boolean: return GatherSlabsT<bool>(src, indices, slabSize, outShape);
                case NPTypeCode.Byte: return GatherSlabsT<byte>(src, indices, slabSize, outShape);
                case NPTypeCode.SByte: return GatherSlabsT<sbyte>(src, indices, slabSize, outShape);
                case NPTypeCode.Int16: return GatherSlabsT<short>(src, indices, slabSize, outShape);
                case NPTypeCode.UInt16: return GatherSlabsT<ushort>(src, indices, slabSize, outShape);
                case NPTypeCode.Int32: return GatherSlabsT<int>(src, indices, slabSize, outShape);
                case NPTypeCode.UInt32: return GatherSlabsT<uint>(src, indices, slabSize, outShape);
                case NPTypeCode.Int64: return GatherSlabsT<long>(src, indices, slabSize, outShape);
                case NPTypeCode.UInt64: return GatherSlabsT<ulong>(src, indices, slabSize, outShape);
                case NPTypeCode.Char: return GatherSlabsT<char>(src, indices, slabSize, outShape);
                case NPTypeCode.Half: return GatherSlabsT<Half>(src, indices, slabSize, outShape);
                case NPTypeCode.Single: return GatherSlabsT<float>(src, indices, slabSize, outShape);
                case NPTypeCode.Double: return GatherSlabsT<double>(src, indices, slabSize, outShape);
                case NPTypeCode.Decimal: return GatherSlabsT<decimal>(src, indices, slabSize, outShape);
                case NPTypeCode.Complex: return GatherSlabsT<Complex>(src, indices, slabSize, outShape);
                default: throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Copies the rows <paramref name="indices"/> of a C-contiguous array, element by element, into a fresh buffer.
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="src">The C-contiguous array, read from its first element (base address plus offset).</param>
        /// <param name="indices">The rows to copy, in output order.</param>
        /// <param name="slabSize">The elements per row.</param>
        /// <param name="outShape">The result's shape.</param>
        /// <returns>A fresh array that owns its buffer.</returns>
        private unsafe NDArray GatherSlabsT<T>(NDArray src, int[] indices, long slabSize, Shape outShape)
            where T : unmanaged
        {
            long outN = indices.Length;
            var block = new UnmanagedMemoryBlock<T>(outN * slabSize);
            var slice = new ArraySlice<T>(block);
            T* dst = block.Address;
            T* srcPtr = (T*)src.Address + src.Shape.offset;
            for (long i = 0; i < outN; i++)
            {
                long srcBase = (long)indices[i] * slabSize;
                long dstBase = i * slabSize;
                for (long k = 0; k < slabSize; k++)
                    dst[dstBase + k] = srcPtr[srcBase + k];
            }
            return new NDArray(slice, outShape) { TensorEngine = this };
        }

        // ============================================================
        //  LONG-INDEXED FALLBACK (n > Array.MaxLength ~ 2.1B)
        //
        //  Uses UnmanagedMemoryBlock<KeyPerm<T>> + LongIntroSort. Packs key+perm
        //  into a 16-byte struct so we can reuse the existing single-array sort
        //  utility without writing a parallel-array sort.
        //
        //  Trade-offs vs the managed fast path:
        //  - ~30-50% slower (.NET's introsort > our LongIntroSort port)
        //  - 2× memory for the keys+perm pair (16 bytes packed vs 8+8 separate;
        //    same total but worse alignment in cache)
        //  - Worth it: this path is only reached when n > Array.MaxLength,
        //    which requires 16+ GB just for the input array.
        // ============================================================

        /// <summary>
        ///     A key and its input position, sorted as one 16-byte record by the long-indexed fallback (one array to sort
        ///     where the managed path co-sorts two).
        /// </summary>
        /// <typeparam name="T">The key type.</typeparam>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        private struct KeyPerm<T> : IComparable<KeyPerm<T>>
            where T : unmanaged, IComparable<T>
        {
            /// <summary>The element's value.</summary>
            public T Key;

            /// <summary>The element's flat position in the input (C order).</summary>
            public long Perm;

            /// <summary>Orders by key only, so equal keys keep whatever order the (unstable) introsort leaves.</summary>
            /// <param name="other">The record to compare with.</param>
            /// <returns>The keys' <c>CompareTo</c>.</returns>
            [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
            public int CompareTo(KeyPerm<T> other) => Key.CompareTo(other.Key);
        }

        /// <summary>
        ///     Long-indexed unique for non-NaN-capable types (or types where the
        ///     <c>Comparer&lt;T&gt;.Default</c> works correctly: bool/byte/short/int/long/decimal/char/etc).
        /// </summary>
        /// <typeparam name="T">The operand's element type.</typeparam>
        /// <param name="a">The operand (any layout; only read).</param>
        /// <param name="n">Its element count.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <param name="firstNaN">-1 to sort every record; otherwise the length of an already partitioned non-NaN prefix,
        ///     the only part sorted.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="EmitOutputsLong{T}"/>).</returns>
        /// <remarks>Reached only above <see cref="Array.MaxLength"/> elements (and by reflection from the tests). The
        ///     record block is released once the outputs are built (parity QA-52: a raw pointer does not root it, so the
        ///     finally keeps it reachable through the emit and hands its buffer back to the pool at once).</remarks>
        private unsafe NDArray[] uniqueFlatSortedLong<T>(NDArray a, long n,
            bool return_index, bool return_inverse, bool return_counts,
            long firstNaN) where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            var block = new UnmanagedMemoryBlock<KeyPerm<T>>(n);
            try
            {
                KeyPerm<T>* kp = block.Address;
                PopulateKeyPerm(a, kp, n);

                if (firstNaN < 0)
                {
                    // Sort entire range with default compare
                    Utilities.LongIntroSort.Sort(kp, n);
                }
                else
                {
                    // Sort only the non-NaN prefix (caller already partitioned)
                    Utilities.LongIntroSort.Sort(kp, firstNaN);
                }

                return BuildMaskAndEmitLong<T>(a, kp, n, firstNaN, equal_nan: true,
                                                return_index, return_inverse, return_counts);
            }
            finally
            {
                // A raw pointer does not root the record block: this use keeps it reachable until the outputs are built
                // (parity QA-52), and the 0 -> 1 -> 0 reference transition of a bare block hands its buffer back to the pool.
                block.TryAddRef();
                block.Release();
            }
        }

        /// <summary>
        ///     Long-indexed unique for NaN-capable types Single/Double/Half (not Complex), by the managed routes' split: a
        ///     call with an index or an inverse, and every float16 call, is NumPy's argsort and gather
        ///     (<see cref="uniqueFlatArgsortedLong{T}"/>); a float32 / float64 values-only or counts-only call is NumPy's
        ///     in-place sort, here the NaNs partitioned to the tail in the order NumPy's sort leaves them (the partition is
        ///     x86-simd-sort's swap pass, every NaN's bits kept) and the non-NaN portion sorted with the default compare.
        /// </summary>
        /// <typeparam name="T">The operand's element type (Half, float or double).</typeparam>
        /// <param name="a">The operand (any layout; only read).</param>
        /// <param name="n">Its element count.</param>
        /// <param name="equal_nan">True: every NaN is one value; false: each NaN is a value of its own.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="EmitOutputsLong{T}"/>).</returns>
        /// <remarks>Reached only above <see cref="Array.MaxLength"/> elements (and by reflection from the tests).</remarks>
        private unsafe NDArray[] uniqueFlatSortedLongFloat<T>(NDArray a, long n, bool equal_nan,
            bool return_index, bool return_inverse, bool return_counts)
            where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            // An index, an inverse, or float16: the statements the managed route runs (uniqueFlatArgsorted).
            if (return_index || return_inverse || typeof(T) == typeof(Half))
                return uniqueFlatArgsortedLong<T>(a, n, equal_nan, return_index, return_inverse, return_counts);

            var block = new UnmanagedMemoryBlock<KeyPerm<T>>(n);
            try
            {
                KeyPerm<T>* kp = block.Address;
                PopulateKeyPerm(a, kp, n);

                // NumPy's values-only and counts-only routes sort in place: the partition leaves the NaN tail in that
                // sort's order (x86-simd-sort's swap pass), each NaN with its bits; the prefix is sorted by value.
                long firstNaN = PartitionNaN_Long<T>(kp, n);
                Utilities.LongIntroSort.Sort(kp, firstNaN);

                return BuildMaskAndEmitLong<T>(a, kp, n, firstNaN, equal_nan,
                                                return_index, return_inverse, return_counts);
            }
            finally
            {
                // A raw pointer does not root the record block: this use keeps it reachable until the outputs are built
                // (parity QA-52), and the 0 -> 1 -> 0 reference transition of a bare block hands its buffer back to the pool.
                block.TryAddRef();
                block.Release();
            }
        }

        /// <summary>
        ///     The long-indexed form of <see cref="uniqueFlatArgsorted{T}"/> for float16 / float32 / float64: NumPy's
        ///     argsort-and-gather statements over unmanaged records. <c>perm = ar.argsort()</c> is NumSharp's stable argsort
        ///     (its radix scratch is unmanaged, so a line of any length), <c>aux = ar[perm]</c> fills the records (every
        ///     value keeps its bits), the NaNs sorted last are the tail, and <see cref="BuildMaskAndEmitLong{T}"/> builds the
        ///     outputs.
        /// </summary>
        /// <typeparam name="T">Half, float or double (the operand's element type).</typeparam>
        /// <param name="a">The operand (any layout; only read).</param>
        /// <param name="n">Its element count (positive).</param>
        /// <param name="equal_nan">True: the NaNs are one run from the first of them in sorted order; false: a run each.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="EmitOutputsLong{T}"/>).</returns>
        /// <remarks>
        ///     <see cref="EmitOutputsLong{T}"/>'s index is each run's smallest position. Under the stable order that is the
        ///     position at the run's start, NumPy's <c>perm[mask]</c>: equal values keep their input order, and so do the
        ///     NaNs of a collapsed run. Reached only above <see cref="Array.MaxLength"/> elements (and by reflection from the
        ///     tests); the record block is released once the outputs are built (parity QA-52: a raw pointer does not root it,
        ///     so the finally keeps it reachable through the emit and hands its buffer back to the pool at once).
        /// </remarks>
        private unsafe NDArray[] uniqueFlatArgsortedLong<T>(NDArray a, long n, bool equal_nan,
            bool return_index, bool return_inverse, bool return_counts)
            where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            var block = new UnmanagedMemoryBlock<KeyPerm<T>>(n);
            try
            {
                KeyPerm<T>* kp = block.Address;
                using (var order = AxisSort.ArgSort(a, null, NPY_SORTKIND.NPY_STABLESORT))
                {
                    long* perm = (long*)order.Address;   // a fresh C-contiguous int64 array: its first element is at its base
                    if (a.Shape.IsContiguous)
                    {
                        // Base address PLUS the shape's offset: a contiguous view may keep the base with a non-zero offset.
                        T* src = (T*)a.Address + a.Shape.offset;
                        for (long j = 0; j < n; j++) { long p = perm[j]; kp[j].Key = src[p]; kp[j].Perm = p; }
                    }
                    else
                    {
                        // perm indexes the C-order flattening; a.flat is that flattening (a copy for this layout).
                        using var flat = a.flat;
                        T* src = (T*)flat.Address;
                        Func<long, long> getOffset = flat.Shape.GetOffset_1D;
                        for (long j = 0; j < n; j++) { long p = perm[j]; kp[j].Key = src[getOffset(p)]; kp[j].Perm = p; }
                    }
                }
                long firstNaN = n;
                while (firstNaN > 0 && IsNaNKey(kp[firstNaN - 1].Key)) firstNaN--;
                return BuildMaskAndEmitLong<T>(a, kp, n, firstNaN, equal_nan, return_index, return_inverse, return_counts);
            }
            finally
            {
                // A raw pointer does not root the record block: this use keeps it reachable until the outputs are built
                // (parity QA-52), and the 0 -> 1 -> 0 reference transition of a bare block hands its buffer back to the pool.
                block.TryAddRef();
                block.Release();
            }
        }

        /// <summary>
        ///     The long-indexed form of <see cref="uniqueFlatArgsorted{T}"/> for complex128: the stable argsort (NumPy's
        ///     complex order: the NaN classes <c>R+nanj</c>, <c>nan+Rj</c>, <c>nan+nanj</c> after the other values), the
        ///     gather into <see cref="ComplexKeyPerm"/> records, and <see cref="BuildMaskAndEmitLongComplex"/> with the
        ///     index at each run's start (NumPy's <c>perm[mask]</c>: a collapsed run of values with a NaN part is
        ///     represented by the first of them in sorted order, not by the first in input order).
        /// </summary>
        /// <param name="a">The complex128 operand (any layout; only read).</param>
        /// <param name="n">Its element count (positive).</param>
        /// <param name="equal_nan">True: the values with a NaN part are one run; false: a run each.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="BuildMaskAndEmitLongComplex"/>).</returns>
        /// <remarks>Reached only above <see cref="Array.MaxLength"/> elements (and by reflection from the tests); the record
        ///     block is released once the outputs are built (parity QA-52: a raw pointer does not root it, so the
        ///     finally keeps it reachable through the emit and hands its buffer back to the pool at once).</remarks>
        private unsafe NDArray[] uniqueFlatArgsortedLongComplex(NDArray a, long n, bool equal_nan,
            bool return_index, bool return_inverse, bool return_counts)
        {
            var block = new UnmanagedMemoryBlock<ComplexKeyPerm>(n);
            try
            {
                ComplexKeyPerm* kp = block.Address;
                using (var order = AxisSort.ArgSort(a, null, NPY_SORTKIND.NPY_STABLESORT))
                {
                    long* perm = (long*)order.Address;
                    if (a.Shape.IsContiguous)
                    {
                        Complex* src = (Complex*)a.Address + a.Shape.offset;
                        for (long j = 0; j < n; j++) { long p = perm[j]; kp[j].Key = src[p]; kp[j].Perm = p; }
                    }
                    else
                    {
                        using var flat = a.flat;
                        Complex* src = (Complex*)flat.Address;
                        Func<long, long> getOffset = flat.Shape.GetOffset_1D;
                        for (long j = 0; j < n; j++) { long p = perm[j]; kp[j].Key = src[getOffset(p)]; kp[j].Perm = p; }
                    }
                }
                long firstNaN = n;
                while (firstNaN > 0 && IsNaNKey(kp[firstNaN - 1].Key)) firstNaN--;
                return BuildMaskAndEmitLongComplex(a, kp, n, firstNaN, equal_nan, return_index, return_inverse, return_counts);
            }
            finally
            {
                // A raw pointer does not root the record block: this use keeps it reachable until the outputs are built
                // (parity QA-52), and the 0 -> 1 -> 0 reference transition of a bare block hands its buffer back to the pool.
                block.TryAddRef();
                block.Release();
            }
        }

        /// <summary>
        ///     Long-indexed unique for Complex, the managed routes' answers over unmanaged records: a call with an index, an
        ///     inverse or counts is NumPy's argsort and gather (<see cref="uniqueFlatArgsortedLongComplex"/>); a values-only
        ///     call is the hash path's answer from the same stable argsort, a collapsed NaN class represented by its first
        ///     value in C order (as <see cref="uniqueValuesOnlyComplex"/> gives it).
        /// </summary>
        /// <param name="a">The complex128 operand (any layout; only read).</param>
        /// <param name="n">Its element count.</param>
        /// <param name="equal_nan">True: every value with a NaN part is one value; false: each is a value of its own.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="BuildMaskAndEmitLongComplex"/>).</returns>
        /// <remarks>Reached only above <see cref="Array.MaxLength"/> elements (and by reflection from the tests).</remarks>
        private unsafe NDArray[] uniqueFlatSortedLongComplex(NDArray a, long n, bool equal_nan,
            bool return_index, bool return_inverse, bool return_counts)
        {
            // An index, an inverse or counts: the statements the managed route runs (uniqueFlatArgsorted).
            if (return_index || return_inverse || return_counts)
                return uniqueFlatArgsortedLongComplex(a, n, equal_nan, return_index, return_inverse, return_counts);

            // Values only: the hash path's answer (see uniqueValuesOnlyComplex).
            var r = uniqueFlatArgsortedLongComplex(a, n, equal_nan, false, false, false);
            if (equal_nan)
                KeepFirstNaNPartInCOrder(r[0], a);
            return r;
        }

        /// <summary>A complex128 key and its input position: the long-indexed complex path's sort record.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        private struct ComplexKeyPerm
        {
            /// <summary>The element's value.</summary>
            public Complex Key;

            /// <summary>The element's flat position in the input (C order).</summary>
            public long Perm;
        }

        /// <summary>
        ///     The mask and the outputs of the long-indexed complex path (<see cref="BuildMaskAndEmitLong{T}"/> and
        ///     <see cref="EmitOutputsLong{T}"/> in one, reading <see cref="ComplexKeyPerm"/> records).
        /// </summary>
        /// <param name="a">The operand: for more than one dimension the inverse takes its dimensions.</param>
        /// <param name="kp">The records: the sorted prefix, then the tail of values with a NaN part.</param>
        /// <param name="n">The number of records (positive).</param>
        /// <param name="firstNaN">The index where the NaN tail starts.</param>
        /// <param name="equal_nan">True starts one run at the tail; false a run at every tail record.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?]: fresh arrays, the index outputs int64. Each index is the position
        ///     at its run's start, NumPy's <c>perm[mask]</c>: the records are in NumPy's argsort order, and a collapsed run
        ///     of values with a NaN part, which holds different values, is represented by the first of them in that
        ///     order.</returns>
        /// <remarks>The mask block is released once the outputs are built (parity QA-52: a raw pointer does not root
        ///     it, so the finally keeps it reachable through the emit and hands its buffer back to the pool at
        ///     once).</remarks>
        private unsafe NDArray[] BuildMaskAndEmitLongComplex(
            NDArray a, ComplexKeyPerm* kp, long n, long firstNaN, bool equal_nan,
            bool return_index, bool return_inverse, bool return_counts)
        {
            long nanStart = firstNaN;

            var maskBlock = new UnmanagedMemoryBlock<byte>(n);
            try
            {
                byte* mask = maskBlock.Address;
                for (long i = 0; i < n; i++) mask[i] = 0;
                mask[0] = 1;
                long uniqueCount = 1;

                for (long i = 1; i < nanStart; i++)
                {
                    if (!kp[i].Key.Equals(kp[i - 1].Key)) { mask[i] = 1; uniqueCount++; }
                }

                if (nanStart < n)
                {
                    mask[nanStart] = 1;
                    if (nanStart > 0) uniqueCount++;
                    if (!equal_nan)
                    {
                        for (long i = nanStart + 1; i < n; i++)
                        {
                            mask[i] = 1;
                            uniqueCount++;
                        }
                    }
                }

                // Inline emit (same pattern as EmitOutputsLong but reads from ComplexKeyPerm)
                int outCount = 1 + (return_index ? 1 : 0) + (return_inverse ? 1 : 0) + (return_counts ? 1 : 0);
                var results = new NDArray[outCount];

                var valuesBlock = new UnmanagedMemoryBlock<Complex>(uniqueCount);
                var valuesSlice = new ArraySlice<Complex>(valuesBlock);
                Complex* vDst = valuesBlock.Address;
                long vIdx = 0;
                for (long i = 0; i < n; i++) if (mask[i] != 0) vDst[vIdx++] = kp[i].Key;
                results[0] = new NDArray(valuesSlice, Shape.Vector(uniqueCount)) { TensorEngine = this };
                int outPos = 1;

                if (return_index)
                {
                    // perm[mask]: the position of each run's first record.
                    var idxBlock = new UnmanagedMemoryBlock<long>(uniqueCount);
                    long* iDst = idxBlock.Address;
                    long oIdx = 0;
                    for (long i = 0; i < n; i++)
                        if (mask[i] != 0) iDst[oIdx++] = kp[i].Perm;
                    results[outPos++] = new NDArray(new ArraySlice<long>(idxBlock), Shape.Vector(uniqueCount)) { TensorEngine = this };
                }

                if (return_inverse)
                {
                    var invBlock = new UnmanagedMemoryBlock<long>(n);
                    var invSlice = new ArraySlice<long>(invBlock);
                    long* invDst = invBlock.Address;
                    long rank = -1;
                    for (long i = 0; i < n; i++)
                    {
                        if (mask[i] != 0) rank++;
                        invDst[kp[i].Perm] = rank;
                    }
                    var invShape = a.ndim <= 1 ? Shape.Vector(n) : new Shape(a.Storage.Shape.dimensions, copy: false);
                    results[outPos++] = new NDArray(invSlice, invShape) { TensorEngine = this };
                }

                if (return_counts)
                {
                    var cntBlock = new UnmanagedMemoryBlock<long>(uniqueCount);
                    var cntSlice = new ArraySlice<long>(cntBlock);
                    long* cDst = cntBlock.Address;
                    long prevPos = 0, cIdx = 0;
                    for (long i = 1; i < n; i++)
                    {
                        if (mask[i] != 0) { cDst[cIdx++] = i - prevPos; prevPos = i; }
                    }
                    cDst[cIdx++] = n - prevPos;
                    results[outPos++] = new NDArray(cntSlice, Shape.Vector(uniqueCount)) { TensorEngine = this };
                }

                return results;
            }
            finally
            {
                // A raw pointer does not root the mask block: this use keeps it reachable until the outputs are built
                // (parity QA-52), and the 0 -> 1 -> 0 reference transition of a bare block hands its buffer back to the pool.
                maskBlock.TryAddRef();
                maskBlock.Release();
            }
        }

        /// <summary>
        ///     Fills the long-indexed sort records with the operand's elements in C order and their positions: a
        ///     C-contiguous operand from its first element (base address plus offset), any other through its strides.
        /// </summary>
        /// <typeparam name="T">The operand's element type.</typeparam>
        /// <param name="a">The operand (any layout; only read).</param>
        /// <param name="kp">The record block to fill (<paramref name="n"/> records).</param>
        /// <param name="n">The element count.</param>
        private static unsafe void PopulateKeyPerm<T>(NDArray a, KeyPerm<T>* kp, long n) where T : unmanaged, IComparable<T>
        {
            if (a.Shape.IsContiguous)
            {
                // Base address PLUS the shape's offset: a contiguous view may keep the base with a non-zero offset.
                T* src = (T*)a.Address + a.Shape.offset;
                for (long i = 0; i < n; i++) { kp[i].Key = src[i]; kp[i].Perm = i; }
            }
            else
            {
                var flat = a.flat;
                T* src = (T*)flat.Address;
                Func<long, long> getOffset = flat.Shape.GetOffset_1D;
                for (long i = 0; i < n; i++) { kp[i].Key = src[getOffset(i)]; kp[i].Perm = i; }
            }
        }

        /// <summary>
        ///     NumPy's <c>np.isnan</c> of a key (a NaN part, for complex): the <c>typeof(T)</c> tests are JIT constants, so
        ///     one branch survives per instantiation, and a type without NaN folds to false. Shared by the long-indexed
        ///     path and <see cref="uniqueFlatArgsorted{T}"/>.
        /// </summary>
        /// <typeparam name="T">The key type.</typeparam>
        /// <param name="key">The key.</param>
        /// <returns>True for a NaN key.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static unsafe bool IsNaNKey<T>(T key) where T : unmanaged
        {
            if (typeof(T) == typeof(double)) return double.IsNaN((double)(object)key);
            if (typeof(T) == typeof(float)) return float.IsNaN((float)(object)key);
            if (typeof(T) == typeof(Half)) return Half.IsNaN((Half)(object)key);
            if (typeof(T) == typeof(Complex))
            {
                var c = (Complex)(object)key;
                return double.IsNaN(c.Real) || double.IsNaN(c.Imaginary);
            }
            return false;
        }

        /// <summary>
        ///     Moves every NaN record to the tail of the long-indexed record block (two-pointer swap, unstable).
        /// </summary>
        /// <typeparam name="T">The key type.</typeparam>
        /// <param name="kp">The records, partitioned in place.</param>
        /// <param name="n">The number of records.</param>
        /// <returns>The index of the first NaN record (<paramref name="n"/> when there is none).</returns>
        private static unsafe long PartitionNaN_Long<T>(KeyPerm<T>* kp, long n)
            where T : unmanaged, IComparable<T>
        {
            long hi = n;
            long i = 0;
            while (i < hi)
            {
                if (IsNaNKey(kp[i].Key))
                {
                    hi--;
                    (kp[i], kp[hi]) = (kp[hi], kp[i]);
                }
                else i++;
            }
            return hi;
        }

        /// <summary>
        ///     Long-indexed mask + emit: the run starts of the sorted records (IEEE equality on the non-NaN prefix; the NaN
        ///     tail one run under <paramref name="equal_nan"/>, else a run per record) in an
        ///     UnmanagedMemoryBlock&lt;byte&gt;, then <see cref="EmitOutputsLong{T}"/>.
        /// </summary>
        /// <typeparam name="T">The key type.</typeparam>
        /// <param name="a">The operand: for more than one dimension the inverse takes its dimensions.</param>
        /// <param name="kp">The sorted records (a NaN tail after <paramref name="firstNaN"/> when it is not -1).</param>
        /// <param name="n">The number of records (positive).</param>
        /// <param name="firstNaN">The index where the NaN tail starts, or -1 for a type without NaN.</param>
        /// <param name="equal_nan">True starts one run at the tail; false a run at every tail record.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?] (see <see cref="EmitOutputsLong{T}"/>).</returns>
        /// <remarks>The mask block is released once the outputs are built (parity QA-52: a raw pointer does not root
        ///     it, so the finally keeps it reachable through the emit and hands its buffer back to the pool at
        ///     once).</remarks>
        private unsafe NDArray[] BuildMaskAndEmitLong<T>(
            NDArray a, KeyPerm<T>* kp, long n, long firstNaN, bool equal_nan,
            bool return_index, bool return_inverse, bool return_counts)
            where T : unmanaged, IComparable<T>, IEquatable<T>
        {
            // For non-float (firstNaN == -1), treat as "no NaN section at all" → firstNaN = n.
            long nanStart = firstNaN >= 0 ? firstNaN : n;

            var maskBlock = new UnmanagedMemoryBlock<byte>(n);
            try
            {
                byte* mask = maskBlock.Address;
                // Zero-init isn't guaranteed; clear explicitly.
                for (long i = 0; i < n; i++) mask[i] = 0;
                mask[0] = 1;
                long uniqueCount = 1;

                for (long i = 1; i < nanStart; i++)
                {
                    if (!kp[i].Key.Equals(kp[i - 1].Key)) { mask[i] = 1; uniqueCount++; }
                }

                if (nanStart < n)
                {
                    mask[nanStart] = 1;
                    if (nanStart > 0) uniqueCount++;
                    if (!equal_nan)
                    {
                        for (long i = nanStart + 1; i < n; i++)
                        {
                            mask[i] = 1;
                            uniqueCount++;
                        }
                    }
                }

                return EmitOutputsLong<T>(a, kp, mask, n, uniqueCount, return_index, return_inverse, return_counts);
            }
            finally
            {
                // A raw pointer does not root the mask block: this use keeps it reachable until the outputs are built
                // (parity QA-52), and the 0 -> 1 -> 0 reference transition of a bare block hands its buffer back to the pool.
                maskBlock.TryAddRef();
                maskBlock.Release();
            }
        }

        /// <summary>
        ///     The long-indexed form of <see cref="EmitOutputs{T}"/>: the values, the index (smallest position of each run),
        ///     the inverse and the counts, read from the sorted records and the byte mask.
        /// </summary>
        /// <typeparam name="T">The key type.</typeparam>
        /// <param name="a">The operand: for more than one dimension the inverse takes its dimensions.</param>
        /// <param name="kp">The sorted records.</param>
        /// <param name="mask">Nonzero where a run starts (<c>mask[0]</c> nonzero).</param>
        /// <param name="n">The number of records (positive).</param>
        /// <param name="uniqueCount">The number of nonzero mask entries.</param>
        /// <param name="return_index">Also return the first-occurrence indices.</param>
        /// <param name="return_inverse">Also return the reconstruction indices.</param>
        /// <param name="return_counts">Also return the counts.</param>
        /// <returns>[values, index?, inverse?, counts?]: fresh arrays, the index outputs int64.</returns>
        private unsafe NDArray[] EmitOutputsLong<T>(
            NDArray a, KeyPerm<T>* kp, byte* mask, long n, long uniqueCount,
            bool return_index, bool return_inverse, bool return_counts)
            where T : unmanaged, IComparable<T>
        {
            int outCount = 1 + (return_index ? 1 : 0) + (return_inverse ? 1 : 0) + (return_counts ? 1 : 0);
            var results = new NDArray[outCount];

            // values
            var valuesBlock = new UnmanagedMemoryBlock<T>(uniqueCount);
            var valuesSlice = new ArraySlice<T>(valuesBlock);
            T* vDst = valuesBlock.Address;
            long vIdx = 0;
            for (long i = 0; i < n; i++)
                if (mask[i] != 0) vDst[vIdx++] = kp[i].Key;
            results[0] = new NDArray(valuesSlice, Shape.Vector(uniqueCount)) { TensorEngine = this };
            int outPos = 1;

            // index — min(perm) within each run of equal keys
            if (return_index)
            {
                var idxBlock = new UnmanagedMemoryBlock<long>(uniqueCount);
                var idxSlice = new ArraySlice<long>(idxBlock);
                long* iDst = idxBlock.Address;
                long oIdx = 0;
                long currentMin = kp[0].Perm;
                for (long i = 1; i < n; i++)
                {
                    if (mask[i] != 0)
                    {
                        iDst[oIdx++] = currentMin;
                        currentMin = kp[i].Perm;
                    }
                    else if (kp[i].Perm < currentMin)
                    {
                        currentMin = kp[i].Perm;
                    }
                }
                iDst[oIdx++] = currentMin;
                results[outPos++] = new NDArray(idxSlice, Shape.Vector(uniqueCount)) { TensorEngine = this };
            }

            // inverse — inv[perm[i]] = cumsum(mask)[i] - 1
            if (return_inverse)
            {
                var invBlock = new UnmanagedMemoryBlock<long>(n);
                var invSlice = new ArraySlice<long>(invBlock);
                long* invDst = invBlock.Address;
                long rank = -1;
                for (long i = 0; i < n; i++)
                {
                    if (mask[i] != 0) rank++;
                    invDst[kp[i].Perm] = rank;
                }
                var invShape = a.ndim <= 1 ? Shape.Vector(n) : new Shape(a.Storage.Shape.dimensions, copy: false);
                results[outPos++] = new NDArray(invSlice, invShape) { TensorEngine = this };
            }

            // counts
            if (return_counts)
            {
                var cntBlock = new UnmanagedMemoryBlock<long>(uniqueCount);
                var cntSlice = new ArraySlice<long>(cntBlock);
                long* cDst = cntBlock.Address;
                long prevPos = 0;
                long cIdx = 0;
                for (long i = 1; i < n; i++)
                {
                    if (mask[i] != 0)
                    {
                        cDst[cIdx++] = i - prevPos;
                        prevPos = i;
                    }
                }
                cDst[cIdx++] = n - prevPos;
                results[outPos++] = new NDArray(cntSlice, Shape.Vector(uniqueCount)) { TensorEngine = this };
            }

            return results;
        }
    }
}
