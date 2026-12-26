using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged.Pooling;
using NumSharp.Utilities;

namespace NumSharp.Backends.Sorting
{
    /// <summary>
    /// Along-axis partition / argpartition, structured exactly like NumPy's
    /// <c>PyArray_Partition</c> / <c>PyArray_ArgPartition</c> (item_selection.c): each call hands one
    /// 1-D line (via <see cref="AxisSort.DriveAllButAxis"/> for ranks above two) to an
    /// introselect kernel (<see cref="QuickSelect"/> — the primitive already backing
    /// median/percentile/quantile), around the caller's pre-validated, pre-sorted kth list.
    ///
    /// Validation is the port of <c>partition_prep_kth_array</c> + <c>PyArray_Partition</c>'s own
    /// checks, in NumPy's probed order: kind → order → axis → writeable → kth (kth bounds are
    /// SKIPPED for a size-0 array, negative kth wraps once and the error reports the post-wrap
    /// value, and the kth list is sorted so successive partitions cannot trample each other).
    ///
    /// Several kth run NumPy's introselect_ over each whole line in place, as NumPy does on every host
    /// (<see cref="QuickSelect"/>'s exact port): a float line holding NaN under NumPy's NaN-aware order (the NaNs take
    /// part in the swaps and end the line with their own bits), a complex line under CDOUBLE_LT, so ties and NaNs land
    /// where NumPy puts them. A single kth (x86-simd-sort's in NumPy for the 32- and 64-bit types, an arrangement no
    /// select reproduces) uses the edge selection, the packed and block single-kth select
    /// (<see cref="QuickSelect.SelectSingleKth{T}(T*, long, long)"/>), and for the floats the NaN compaction (original
    /// NaN bit patterns preserved in the tail, in encounter order — the same policy as <see cref="AxisSort"/>'s argsort
    /// NaN tail); complex keeps its CDOUBLE_LT comparator select, whose NaN ordering is NOT a compactable "any-NaN-part
    /// last" — (1, NaN) orders before (NaN, 1).
    /// </summary>
    internal static unsafe class AxisPartition
    {
        private static NDArray PartitionCopy(NDArray a, int axis, long[] kth)
        {
            if (AxisSort.HasRepeatedLines(a, axis))
            {
                using var first = AxisSort.CopyLine(a, axis);
                PartitionInPlaceCore(first, 0, kth);
                return AxisSort.RepeatLine(a, axis, first, indices: false);
            }
            var result = a.copy('K');
            PartitionInPlaceCore(result, axis, kth);
            return result;
        }

        private static NDArray PartitionIndices(NDArray a, int axis, long[] kth)
        {
            if (AxisSort.HasRepeatedLines(a, axis))
            {
                using var first = AxisSort.CopyLine(a, axis);
                using var indices = new NDArray(NPTypeCode.Int64, Shape.Vector(first.size), false);
                ArgPartitionInto(first, indices, 0, kth);
                return AxisSort.RepeatLine(a, axis, indices, indices: true);
            }
            // The line kernel already gathers by the source stride. A full
            // contiguous temporary would copy each element a second time.
            var ret = new NDArray(NPTypeCode.Int64, new Shape(a.Shape.dimensions, copy: false), false);
            ArgPartitionInto(a, ret, axis, kth);
            return ret;
        }

        // ============================ public entry points ============================

        /// <summary>np.partition: fresh keep-order copy (axis=null flattens in C order first).</summary>
        /// <param name="a">The array.</param>
        /// <param name="kth">The element index (or indices) to put in sorted position.</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kind">The selection algorithm (only <c>introselect</c>).</param>
        /// <param name="order">Field names (no NumSharp dtype has fields: any value refuses).</param>
        /// <returns>The partitioned copy.</returns>
        /// <exception cref="ValueError">An unknown <paramref name="kind"/>, an <paramref name="order"/>, or a kth out of
        ///     bounds (and NumPy's kth dtype errors for an array kth).</exception>
        /// <exception cref="AxisError">A string array with an out-of-bounds axis.</exception>
        public static NDArray Partition(NDArray a, int[] kth, int? axis, string kind, string order)
        {
            ValidateKindOrder(kind, order);
            // Text: NumPy checks the axis and the kth bounds, then (a string having no partition function) sorts every
            // line with npy_quicksort, so the partition IS the sorted copy (StringDType first: IsString refuses it).
            if (Strings.NDStringUfuncs.IsVString(a) || Strings.NDStringUfuncs.IsString(a))
            {
                TextChecks("partition", a, axis, () => WidenKth(kth));
                return Strings.NDStringUfuncs.IsVString(a) ? AxisSort.SortVString(a, axis, stable: false) : AxisSort.SortText(a, axis);
            }
            if (axis == null)
            {
                var flat = a.flatten();
                PartitionInPlaceCore(flat, 0, WidenKth(kth));
                return flat;
            }
            int ax = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            // NumPy partition = copy(order='K') + in-place (fromnumeric.partition verbatim):
            // an F input keeps F layout, strided/negative come back C (probed 2.4.2).
            return PartitionCopy(a, ax, WidenKth(kth));
        }

        /// <summary>np.partition with an NDArray kth — NumPy's array form, which is what makes its
        /// kth-dtype rejections REACHABLE (a typed C# int[] cannot be bool/float/2-D). Validation is
        /// NumPy's probed STAGING: kind → order → too-deep (before axis!) → axis → bool/integer dtype
        /// → wrap/bounds — a bool kth with a bad axis reports the AXIS, a 2-D kth reports too-deep.</summary>
        /// <param name="a">The array.</param>
        /// <param name="kth">The element index (or indices) to put in sorted position.</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kind">The selection algorithm (only <c>introselect</c>).</param>
        /// <param name="order">Field names (no NumSharp dtype has fields: any value refuses).</param>
        /// <returns>The partitioned copy.</returns>
        /// <exception cref="ValueError">An unknown <paramref name="kind"/>, an <paramref name="order"/>, or a kth out of
        ///     bounds (and NumPy's kth dtype errors for an array kth).</exception>
        /// <exception cref="AxisError">A string array with an out-of-bounds axis.</exception>
        public static NDArray Partition(NDArray a, NDArray kth, int? axis, string kind, string order)
        {
            ValidateKindOrder(kind, order);
            KthTooDeepCheck(kth);
            // Text: the axis, then the kth dtype and bounds, then the sort NumPy partitions a string with.
            if (Strings.NDStringUfuncs.IsVString(a) || Strings.NDStringUfuncs.IsString(a))
            {
                TextChecks("partition", a, axis, () => ExtractKthValues(kth));
                return Strings.NDStringUfuncs.IsVString(a) ? AxisSort.SortVString(a, axis, stable: false) : AxisSort.SortText(a, axis);
            }
            if (axis == null)
            {
                var flat = a.flatten();
                PartitionInPlaceCore(flat, 0, ExtractKthValues(kth));
                return flat;
            }
            int ax = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            // NumPy partition = copy(order='K') + in-place — same rule as the scalar-kth overload.
            return PartitionCopy(a, ax, ExtractKthValues(kth));
        }

        /// <summary>ndarray.partition: partitions <paramref name="a"/> in place along the axis
        /// (null flattens in place — the NumSharp extension ndarray.sort already carries).</summary>
        /// <param name="a">The array.</param>
        /// <param name="kth">The element index (or indices) to put in sorted position.</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kind">The selection algorithm (only <c>introselect</c>).</param>
        /// <param name="order">Field names (no NumSharp dtype has fields: any value refuses).</param>
        /// <exception cref="ValueError">An unknown <paramref name="kind"/>, an <paramref name="order"/>, or a kth out of
        ///     bounds (and NumPy's kth dtype errors for an array kth).</exception>
        /// <exception cref="AxisError">A string array with an out-of-bounds axis.</exception>
        public static void PartitionInPlace(NDArray a, int[] kth, int? axis, string kind, string order)
        {
            ValidateKindOrder(kind, order);
            // Text: the axis, writeability and the kth bounds, then NumPy sorts every line in place.
            if (Strings.NDStringUfuncs.IsVString(a) || Strings.NDStringUfuncs.IsString(a))
            {
                TextPartitionInPlace(a, axis, () => WidenKth(kth));
                return;
            }
            if (axis == null)
            {
                // In-place flatten-partition only well-defined for contiguous (ndarray.sort house rule).
                if (!a.Shape.IsWriteable)
                    throw new ValueError("partition array is read-only");
                PartitionInPlaceCore(a.reshape(a.size), 0, WidenKth(kth));
                return;
            }
            int ax = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            if (!a.Shape.IsWriteable)
                throw new ValueError("partition array is read-only");
            PartitionInPlaceCore(a, ax, WidenKth(kth));
        }

        /// <summary>ndarray.partition with an NDArray kth (staged validation — see the np.partition form).</summary>
        /// <param name="a">The array.</param>
        /// <param name="kth">The element index (or indices) to put in sorted position.</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kind">The selection algorithm (only <c>introselect</c>).</param>
        /// <param name="order">Field names (no NumSharp dtype has fields: any value refuses).</param>
        /// <exception cref="ValueError">An unknown <paramref name="kind"/>, an <paramref name="order"/>, or a kth out of
        ///     bounds (and NumPy's kth dtype errors for an array kth).</exception>
        /// <exception cref="AxisError">A string array with an out-of-bounds axis.</exception>
        public static void PartitionInPlace(NDArray a, NDArray kth, int? axis, string kind, string order)
        {
            ValidateKindOrder(kind, order);
            KthTooDeepCheck(kth);
            // Text: the axis, writeability, then the kth dtype and bounds, then the in-place sort of every line.
            if (Strings.NDStringUfuncs.IsVString(a) || Strings.NDStringUfuncs.IsString(a))
            {
                TextPartitionInPlace(a, axis, () => ExtractKthValues(kth));
                return;
            }
            if (axis == null)
            {
                if (!a.Shape.IsWriteable)
                    throw new ValueError("partition array is read-only");
                PartitionInPlaceCore(a.reshape(a.size), 0, ExtractKthValues(kth));
                return;
            }
            int ax = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            if (!a.Shape.IsWriteable)
                throw new ValueError("partition array is read-only");
            PartitionInPlaceCore(a, ax, ExtractKthValues(kth));
        }

        /// <summary>np.argpartition: int64 indices that would partition <paramref name="a"/>
        /// (axis=null flattens; the input is only read). A 0-d input ravels to (1,) first —
        /// NumPy's arg-side PyArray_CheckAxis quirk, so kth/axis errors report dimension 1.</summary>
        /// <param name="a">The array.</param>
        /// <param name="kth">The element index (or indices) to put in sorted position.</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kind">The selection algorithm (only <c>introselect</c>).</param>
        /// <param name="order">Field names (no NumSharp dtype has fields: any value refuses).</param>
        /// <returns>The int64 indices.</returns>
        /// <exception cref="ValueError">An unknown <paramref name="kind"/>, an <paramref name="order"/>, or a kth out of
        ///     bounds (and NumPy's kth dtype errors for an array kth).</exception>
        /// <exception cref="AxisError">A string array with an out-of-bounds axis.</exception>
        public static NDArray ArgPartition(NDArray a, int[] kth, int? axis, string kind, string order)
        {
            ValidateKindOrder(kind, order);
            if (a.ndim == 0)
                a = a.reshape(1);
            // Text: the axis (a 0-d input ravelled above), then the kth bounds, then NumPy's generic introsort fallback
            // (npy_aquicksort), which compares as the string introsort does: argpartition is the default argsort. Over
            // StringDType that fallback receives the real array, so where the argsort loop crashes NumPy (its heapsort
            // fallback) argpartition still answers — with the port's heapsort.
            if (Strings.NDStringUfuncs.IsVString(a) || Strings.NDStringUfuncs.IsString(a))
            {
                TextChecks("argpartition", a, axis, () => WidenKth(kth));
                return Strings.NDStringUfuncs.IsVString(a)
                    ? AxisSort.ArgSortVString(a, axis, stable: false)
                    : AxisSort.ArgSortText(a, axis, stable: false);
            }
            if (axis == null)
            {
                using var flat = a.ravel();
                var outFlat = new NDArray(NPTypeCode.Int64, Shape.Vector(a.size), false);
                ArgPartitionInto(flat, outFlat, 0, WidenKth(kth));
                return outFlat;
            }
            int ax = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            return PartitionIndices(a, ax, WidenKth(kth));
        }

        /// <summary>np.argpartition with an NDArray kth (staged validation — see the np.partition form).</summary>
        /// <param name="a">The array.</param>
        /// <param name="kth">The element index (or indices) to put in sorted position.</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kind">The selection algorithm (only <c>introselect</c>).</param>
        /// <param name="order">Field names (no NumSharp dtype has fields: any value refuses).</param>
        /// <returns>The int64 indices.</returns>
        /// <exception cref="ValueError">An unknown <paramref name="kind"/>, an <paramref name="order"/>, or a kth out of
        ///     bounds (and NumPy's kth dtype errors for an array kth).</exception>
        /// <exception cref="AxisError">A string array with an out-of-bounds axis.</exception>
        public static NDArray ArgPartition(NDArray a, NDArray kth, int? axis, string kind, string order)
        {
            ValidateKindOrder(kind, order);
            KthTooDeepCheck(kth);
            if (a.ndim == 0)
                a = a.reshape(1);
            // Text: the axis, then the kth dtype and bounds, then the default argsort (NumPy's generic introsort fallback).
            if (Strings.NDStringUfuncs.IsVString(a) || Strings.NDStringUfuncs.IsString(a))
            {
                TextChecks("argpartition", a, axis, () => ExtractKthValues(kth));
                return Strings.NDStringUfuncs.IsVString(a)
                    ? AxisSort.ArgSortVString(a, axis, stable: false)
                    : AxisSort.ArgSortText(a, axis, stable: false);
            }
            if (axis == null)
            {
                using var flat = a.ravel();
                var outFlat = new NDArray(NPTypeCode.Int64, Shape.Vector(a.size), false);
                ArgPartitionInto(flat, outFlat, 0, ExtractKthValues(kth));
                return outFlat;
            }
            int ax = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            return PartitionIndices(a, ax, ExtractKthValues(kth));
        }

        // ============================ validation (NumPy's order) ============================

        private static void ValidateKindOrder(string kind, string order)
        {
            // NumPy converts `kind` while parsing arguments, so it fires before order/axis/kth.
            if (kind is not null && kind != "introselect")
                throw new ValueError($"select kind must be 'introselect' (got '{kind}')");
            // `order` exists for structured dtypes only, which NumSharp does not have.
            if (order is not null)
                throw new ValueError("Cannot specify order when the array has no fields.");
        }

        /// <summary>
        ///     The checks NumPy makes before <c>np.partition</c> / <c>np.argpartition</c> touch text: the axis (<c>axis=None</c>
        ///     flattens), the kth values (an array kth's dtype checks run here, after the axis) and their bounds against the
        ///     partitioned length (<c>partition_prep_kth_array</c> runs "even if using sorting"). The caller then sorts: a
        ///     string has no partition function, so NumPy sorts every line (<c>npy_quicksort</c> / <c>npy_aquicksort</c>).
        /// </summary>
        /// <param name="op">The NumPy function name.</param>
        /// <param name="a">The string array (a 0-d argpartition input already ravelled).</param>
        /// <param name="axis">The axis, or null for the flattened array.</param>
        /// <param name="kth">Produces the kth values (raising NumPy's kth dtype errors).</param>
        /// <exception cref="AxisError">The axis is out of bounds.</exception>
        /// <exception cref="ValueError">A kth is out of bounds, or a bool kth array.</exception>
        /// <exception cref="TypeError">A non-integer kth array.</exception>
        private static void TextChecks(string op, NDArray a, int? axis, Func<long[]> kth)
        {
            // NumPy's AxisError (the numeric path's NormalizeAxis keeps its house ArgumentException).
            Strings.NDStringUfuncs.ValidateReduceAxis(op, a.ndim, axis);
            long n = axis is not { } ax ? a.size : a.Shape.dimensions[ax < 0 ? ax + a.ndim : ax];
            PrepKth(kth(), n, a.size);
        }

        /// <summary>
        ///     The in-place <c>ndarray.partition</c> over text, in NumPy's <c>PyArray_Partition</c> order: the axis
        ///     (<c>check_and_adjust_axis</c>), the array's writeability (<c>partition array is read-only</c>), the kth values
        ///     and their bounds; then (a string having no partition function) the in-place sort of every line, which leaves
        ///     a line of at most one element, or an empty array, as it is.
        /// </summary>
        /// <param name="a">The string array partitioned in place.</param>
        /// <param name="axis">The axis, or null (NumSharp's flatten-in-place extension: no axis check).</param>
        /// <param name="kth">Produces the kth values (raising NumPy's kth dtype errors).</param>
        /// <exception cref="AxisError">The axis is out of bounds.</exception>
        /// <exception cref="ValueError">The array is read-only, a kth is out of bounds, or a bool kth array.</exception>
        /// <exception cref="TypeError">A non-integer kth array.</exception>
        private static void TextPartitionInPlace(NDArray a, int? axis, Func<long[]> kth)
        {
            Strings.NDStringUfuncs.ValidateReduceAxis("partition", a.ndim, axis);
            if (!a.Shape.IsWriteable)
                throw new ValueError("partition array is read-only");
            long n = axis is not { } ax ? a.size : a.Shape.dimensions[ax < 0 ? ax + a.ndim : ax];
            PrepKth(kth(), n, a.size);
            if (a.size == 0 || n <= 1)
                return;
            bool vstring = Strings.NDStringUfuncs.IsVString(a);
            if (axis == null)
            {
                // NumSharp's flatten-in-place extension: one line over the whole (contiguous) buffer.
                if (vstring)
                    VStringSort.SortLinesInPlace(a.reshape(a.size), 0, stable: false);
                else
                    TextSort.SortLines(a.reshape(a.size), 0);
                return;
            }
            int line = AxisSort.NormalizeAxis(axis.Value, a.ndim);
            if (vstring)
                VStringSort.SortLinesInPlace(a, line, stable: false);
            else
                TextSort.SortLines(a, line);
        }

        /// <summary>Widen an int[] kth to the long[] the cores take (NumPy's kth is intp).
        /// Null rides through so the ArgumentNullException still fires at the kth-validation stage.</summary>
        private static long[] WidenKth(int[] kth)
        {
            if (kth is null)
                return null;
            var k64 = new long[kth.Length];
            for (int i = 0; i < kth.Length; i++)
                k64[i] = kth[i];
            return k64;
        }

        /// <summary>The pre-axis stage of NumPy's array-kth conversion: a &gt;1-D kth is rejected
        /// with the verbatim conversion error BEFORE the axis is even looked at (probed:
        /// <c>np.partition(a, [[1]], axis=9)</c> reports too-deep, not the axis). A null kth
        /// passes: it rides through to the kth stage (<see cref="ExtractKthValues"/> hands it on,
        /// <see cref="PrepKth"/> refuses it), where NumPy refuses kth=None ("Partition index must be
        /// integer", after the axis), as the int[] form's null already did.</summary>
        /// <param name="kth">The kth index array, or null.</param>
        /// <exception cref="ValueError"><paramref name="kth"/> has more than one dimension.</exception>
        private static void KthTooDeepCheck(NDArray kth)
        {
            // A null is not refused here: NumPy converts None to a 0-d object array, which passes this stage, and
            // checks the axis before it refuses the dtype.
            if (kth is null)
                return;
            if (kth.ndim > 1)
                throw new ValueError("object too deep for desired array");
        }

        /// <summary>The kth-stage of NumPy's <c>partition_prep_kth_array</c> for an array kth:
        /// bool rejects first ("Booleans unacceptable as partition index"), any non-integer dtype
        /// next ("Partition index must be integer" — TypeError), then the values cast to intp with
        /// NumPy's MODULAR wrap (a uint64 2^63 becomes a negative kth and its bounds error reports
        /// the wrapped value — probed: <c>kth(=-9223372036854775804) out of bounds (4)</c>, while
        /// uint64 2^64-1 wraps to -1 and is a LEGAL last-element kth). Char (no NumPy dtype) is
        /// integer-family, so it rides the same route (house call). Any layout/0-d is normalized
        /// by the astype+ravel.</summary>
        /// <param name="kth">The kth index array, or null.</param>
        /// <returns>The positions as int64 values in C order (wrapped modularly), or null for a null
        ///     <paramref name="kth"/>, which <see cref="PrepKth"/> then refuses.</returns>
        /// <exception cref="ValueError">A bool index array.</exception>
        /// <exception cref="TypeError">An index array of a non-integer dtype.</exception>
        private static long[] ExtractKthValues(NDArray kth)
        {
            // Null rides through, as WidenKth's does for the int[] form, so PrepKth's ArgumentNullException fires at the
            // kth stage, after the axis.
            if (kth is null)
                return null;
            if (kth.typecode == NPTypeCode.Boolean)
                throw new ValueError("Booleans unacceptable as partition index");
            switch (kth.typecode)
            {
                case NPTypeCode.Byte:
                case NPTypeCode.SByte:
                case NPTypeCode.Int16:
                case NPTypeCode.UInt16:
                case NPTypeCode.Char:
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32:
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64:
                    break;
                default:
                    throw new TypeError("Partition index must be integer");
            }

            // The int64 conversion (a copy unless kth already is int64) and its flat view are this method's own
            // intermediates, both disposed here — never the caller's kth (ravel always returns a new array object, and a
            // view's Dispose releases only its own reference). The conversion used to be left to the finalizer: one pooled
            // buffer per call whose kth has another integer dtype (a C# int literal converts to an int32 kth).
            var wide = kth.typecode == NPTypeCode.Int64 ? kth : kth.astype(NPTypeCode.Int64);
            try
            {
                using var k64 = wide.ravel();
                var result = new long[k64.size];
                for (int i = 0; i < result.Length; i++)
                    result[i] = k64.GetValue<long>(i);
                return result;
            }
            finally
            {
                if (!ReferenceEquals(wide, kth))
                    wide.Dispose();
            }
        }

        /// <summary>
        ///     Port of <c>partition_prep_kth_array</c>: wrap negatives once, bounds-check against
        ///     the axis length UNLESS the array is empty (NumPy's <c>PyArray_SIZE(op) != 0</c> guard),
        ///     report the post-wrap value verbatim, and sort ascending so the partitions compose.
        ///     An empty kth is NumPy's <c>np.array([], dtype=intp)</c> — a valid no-op (Python's
        ///     bare <c>[]</c> is float64 and raises; a typed C# int[] carries no such ambiguity).
        /// </summary>
        private static long[] PrepKth(long[] kth, long axisLength, long size)
        {
            // NumPy's np.partition(a, None) is a TypeError; a null C# array is the same caller bug
            // (house ArgumentNullException precedent: fill_diagonal/lexsort). Guarded HERE so it
            // fires at NumPy's kth-validation stage — after kind/order/axis, like every kth error.
            if (kth is null)
                throw new ArgumentNullException(nameof(kth));
            var ks = new long[kth.Length];
            for (int i = 0; i < kth.Length; i++)
            {
                long k = kth[i];
                if (k < 0)
                    k += axisLength;
                if (size != 0 && (k < 0 || k >= axisLength))
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"kth(={k}) out of bounds ({axisLength})"));
                ks[i] = k; // a kth position can exceed int.MaxValue for an axis longer than 2^31
            }
            if (ks.Length > 1)
                Array.Sort(ks);
            return ks;
        }

        // ============================ drive ============================

        private static void PartitionInPlaceCore(NDArray target, int axis, long[] kth)
        {
            long N = target.Shape.dimensions[axis];
            var ks = PrepKth(kth, N, target.size);
            if (target.size == 0 || N <= 1 || ks.Length == 0)
                return;

            var tc = target.GetTypeCode;
            int elsize = tc.SizeOf();
            var ctx = new PartCtx
            {
                n = N,
                inStride = (long)target.Shape.strides[axis] * elsize,
                outStride = 0,
                nKth = ks.Length,
            };

            // Strided lines gather values. A long Decimal line uses the
            // same space for its keys and payload. Float lines rent a NaN
            // stash lazily, only if single-kth compaction needs one.
            long lineBytes = N * elsize;
            try
            {
                if (ctx.inStride != elsize || (tc == NPTypeCode.Decimal && N >= DecimalKeyMin))
                    ctx.scratch = (byte*)SizeBucketedBufferPool.Take(lineBytes);
                fixed (long* pk = ks)
                {
                    ctx.kth = pk;
                    Drive(target, null, axis, elsize, GetPartitionKernel(tc), &ctx);
                }
            }
            finally
            {
                if (ctx.scratch != null) SizeBucketedBufferPool.Return((IntPtr)ctx.scratch, lineBytes);
                if (ctx.nanTail != null) SizeBucketedBufferPool.Return((IntPtr)ctx.nanTail, lineBytes);
            }
        }

        private static void ArgPartitionInto(NDArray src, NDArray dst, int axis, long[] kth)
        {
            long N = src.Shape.dimensions[axis];
            var ks = PrepKth(kth, N, src.size);
            if (src.size == 0)
                return;

            var tc = src.GetTypeCode;
            int elsize = tc.SizeOf();
            var ctx = new PartCtx
            {
                n = N,
                inStride = (long)src.Shape.strides[axis] * elsize,
                outStride = (long)dst.Shape.strides[axis] * sizeof(long),
                nKth = ks.Length,
            };

            // The input is read-only. Its private work column holds values
            // or exact keys. A unit-stride result is itself the index column.
            long lineBytes = N * elsize, idxBytes = N * sizeof(long);
            try
            {
                ctx.scratch = (byte*)SizeBucketedBufferPool.Take(lineBytes);
                if (ctx.outStride != sizeof(long))
                    ctx.idx = (long*)SizeBucketedBufferPool.Take(idxBytes);
                fixed (long* pk = ks)
                {
                    ctx.kth = pk;
                    Drive(src, dst, axis, elsize, GetArgPartitionKernel(tc), &ctx);
                }
            }
            finally
            {
                if (ctx.scratch != null) SizeBucketedBufferPool.Return((IntPtr)ctx.scratch, lineBytes);
                if (ctx.idx != null) SizeBucketedBufferPool.Return((IntPtr)ctx.idx, idxBytes);
            }
        }

        private static void Drive(NDArray src, NDArray dst, int axis, int width, NDInnerLoopFunc kernel, PartCtx* ctx)
        {
            // A vector is one line. A matrix has just one outer stride.
            // The line kernels use the byte strides in ctx even for reversed views.
            if (src.ndim <= 2)
            {
                int outer = 1 - axis;
                long count = src.ndim == 1 ? 1 : src.Shape.dimensions[outer];
                long step = count == 1 ? 0 : src.Shape.strides[outer] * width;
                long outStep = count == 1 || dst is null ? 0 : dst.Shape.strides[outer] * sizeof(long);
                byte* a = (byte*)src.Address + src.Shape.offset * width;
                byte* b = dst is null ? null : (byte*)dst.Address + dst.Shape.offset * sizeof(long);
                void** line = stackalloc void*[2];
                for (long i = 0; i < count; i++)
                {
                    line[0] = a + i * step;
                    line[1] = b + i * outStep;
                    kernel(line, null, 1, ctx);
                }
                GC.KeepAlive(src);
                GC.KeepAlive(dst);
            }
            else if (dst is null)
                AxisSort.DriveAllButAxis(new[] { src }, new[] { NDIterPerOpFlags.READWRITE }, axis, kernel, ctx);
            else
                AxisSort.DriveAllButAxis(new[] { src, dst },
                    new[] { NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY }, axis, kernel, ctx);
        }

        // line-partition context carried via NDIter auxdata (no per-call captures/allocations)
        private struct PartCtx
        {
            public byte* scratch;   // N-element value gather buffer
            public byte* nanTail;   // N-element NaN stash (float dtypes only)
            public long* idx;       // N-element original-index column (argpartition only)
            public long* kth;       // wrapped, validated, sorted ascending (a position can exceed int.MaxValue)
            public int nKth;
            public long inStride;   // byte stride along the partition axis
            public long outStride;  // byte stride of the int64 output line (argpartition only)
            public long n;
        }

        /// <summary>NumPy's CDOUBLE_LT as a <see cref="Comparison{T}"/>, for the single-kth complex select (the comparator
        /// path of <see cref="QuickSelect"/>); several kth use <see cref="QuickSelect.PartitionAtManyComplex(Complex*, long,
        /// long*, int)"/>, whose comparison is the same order inlined.</summary>
        private static readonly Comparison<Complex> ComplexLess =
            static (a, b) => default(AxisSort.ComplexCmp).Compare(a, b);

        // ============================ partition line kernels ============================

        /// <summary>Raw-compare dtypes (ints/bool/char/decimal — no NaN representation): partition the
        /// line in place when it is contiguous, else gather → introselect → scatter. Several kth run NumPy's
        /// introselect_ (<see cref="QuickSelect.PartitionAtMany{T}(T*, long, long*, int)"/>); a single kth keeps the edge
        /// selection and the single-kth select (<see cref="QuickSelect.SelectSingleKth{T}(T*, long, long)"/>).</summary>
        /// <param name="line">The line's first element.</param>
        /// <param name="c">The call's context.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void PartLine<T>(byte* line, PartCtx* c) where T : unmanaged, IComparable<T>
        {
            long n = c->n;
            long s = c->inStride;
            if (typeof(T) == typeof(decimal) && n >= DecimalKeyMin && SelectDecimal(line, null, c))
                return;
            if (s == sizeof(T))
            {
                // A single kth near an end of a long line: one read finds that side's elements and O(m) writes place them
                // (QuickSelect.TryEdgePartition); every other line, or one it declines, takes the quickselect.
                if (c->nKth == 1 && QuickSelect.TryEdgePartition((T*)line, n, c->kth[0]))
                    return;
                SelectLine((T*)line, c);
                return;
            }
            T* buf = (T*)c->scratch;
            for (long i = 0; i < n; i++) buf[i] = *(T*)(line + i * s);
            SelectLine(buf, c);
            for (long i = 0; i < n; i++) *(T*)(line + i * s) = buf[i];
        }

        /// <summary>
        ///     The select of one contiguous NaN-free line: NumPy's introselect_ for several kth (its arrangement on every
        ///     host), the single-kth select for one (NumPy's x86-simd-sort arrangement is not reproducible; see
        ///     <c>QuickSelect.SingleKth.cs</c>).
        /// </summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="p">The line, partitioned in place.</param>
        /// <param name="c">The call's context (the kth list and the line's length).</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SelectLine<T>(T* p, PartCtx* c) where T : unmanaged, IComparable<T>
        {
            if (c->nKth == 1)
                QuickSelect.SelectSingleKth(p, c->n, c->kth[0]);
            else
                QuickSelect.PartitionAtMany(p, c->n, c->kth, c->nKth);
        }

        // Floats with a single kth have a stable NaN tail. The finite
        // prefix can compact in place because its write cursor never leads
        // the read cursor. Multiple kth selections keep NaNs in the swaps.
        private static void PartLineFloat<T>(byte* line, PartCtx* c) where T : unmanaged, IFloatingPointIeee754<T>
        {
            long n = c->n;
            bool contiguous = c->inStride == sizeof(T);
            if (contiguous && c->nKth == 1 && QuickSelect.TryEdgePartition((T*)line, n, c->kth[0]))
                return;
            T* p = Gather<T>(line, c, contiguous);
            if (!HasNaN(p, n))
                SelectLine(p, c);
            else if (c->nKth > 1)
                QuickSelect.PartitionAtManyNaN(p, n, c->kth, c->nKth);
            else
            {
                if (c->nanTail == null)
                    c->nanTail = (byte*)SizeBucketedBufferPool.Take(n * sizeof(T));
                T* tail = (T*)c->nanTail;
                long m = 0, q = 0;
                for (long i = 0; i < n; i++)
                {
                    T value = p[i];
                    if (T.IsNaN(value)) tail[q++] = value;
                    else p[m++] = value;
                }
                QuickSelect.SelectSingleKth(p, m, c->kth[0]);
                Buffer.MemoryCopy(tail, p + m, q * sizeof(T), q * sizeof(T));
            }
            if (!contiguous)
                for (long i = 0; i < n; i++) *(T*)(line + i * c->inStride) = p[i];
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static bool HasNaN<T>(T* p, long n) where T : unmanaged, IFloatingPointIeee754<T>
        {
            long i = 0;
            if (typeof(T) == typeof(double) && Avx.IsSupported)
            {
                for (; i <= n - 16; i += 16)
                {
                    double* start = (double*)p + i;
                    var a = Avx.LoadVector256(start);
                    var b = Avx.LoadVector256(start + 4);
                    var c = Avx.LoadVector256(start + 8);
                    var d = Avx.LoadVector256(start + 12);
                    var left = Avx.CompareUnordered(a, b);
                    var right = Avx.CompareUnordered(c, d);
                    if (Avx.MoveMask(Avx.Or(left, right)) != 0) return true;
                }
            }
            if (Vector256.IsHardwareAccelerated)
            {
                if (typeof(T) == typeof(Half))
                {
                    var mag = Vector256.Create((short)0x7fff);
                    var inf = Vector256.Create((short)0x7c00);
                    for (; i <= n - 16; i += 16)
                        if (Vector256.GreaterThanAny(Vector256.Load((short*)p + i) & mag, inf))
                            return true;
                }
                else
                    for (; i <= n - Vector256<T>.Count; i += Vector256<T>.Count)
                    {
                        var x = Vector256.Load(p + i);
                        if (!Vector256.EqualsAll(x, x)) return true;
                    }
            }
            for (; i < n; i++) if (T.IsNaN(p[i])) return true;
            return false;
        }

        /// <summary>Complex: several kth run NumPy's introselect_ under CDOUBLE_LT
        /// (<see cref="QuickSelect.PartitionAtManyComplex(Complex*, long, long*, int)"/>) in place; a single kth keeps the
        /// comparator select it always ran. Its NaN ordering ((1,NaN) before (NaN,1)) is positional, not a compactable
        /// any-NaN-last.</summary>
        /// <param name="line">The line's first element.</param>
        /// <param name="c">The call's context.</param>
        private static void PartLineComplex(byte* line, PartCtx* c)
        {
            long n = c->n; long s = c->inStride;
            if (s == sizeof(Complex))
            {
                SelectComplexLine((Complex*)line, c);
                return;
            }
            Complex* buf = (Complex*)c->scratch;
            for (long i = 0; i < n; i++) buf[i] = *(Complex*)(line + i * s);
            SelectComplexLine(buf, c);
            for (long i = 0; i < n; i++) *(Complex*)(line + i * s) = buf[i];
        }

        /// <summary>The select of one contiguous complex line: NumPy's introselect_ for several kth, the comparator select
        /// for one (left as it was, with the other dtypes' single kth).</summary>
        /// <param name="p">The line, partitioned in place.</param>
        /// <param name="c">The call's context.</param>
        private static void SelectComplexLine(Complex* p, PartCtx* c)
        {
            if (c->nKth == 1)
                QuickSelect.SelectComplex(p, null, c->n, c->kth[0], ComplexLess);
            else
                QuickSelect.PartitionAtManyComplex(p, c->n, c->kth, c->nKth);
        }

        private const int DecimalKeyMin = 256;

        // One Decimal slot holds the 64-bit key plus the 32-bit coefficient
        // and flags. Carry those bits through the swaps instead of following
        // random permutation cycles. The index form carries positions instead.
        // No write reaches the input until every value has qualified.
        private static bool SelectDecimal(byte* line, long* indices, PartCtx* c)
        {
            ulong* keys = (ulong*)c->scratch;
            long* payload = indices != null ? indices : (long*)(keys + c->n);
            if (!AxisSort.TryDecimalKeys(line, c->inStride, c->n, keys, payload,
                    canonicalOnly: false, keepBits: indices == null))
                return false;
            if (c->nKth == 1)
                QuickSelect.SelectSingleKth(keys, payload, c->n, c->kth[0]);
            else
                QuickSelect.PartitionAtMany(keys, payload, c->n, c->kth, c->nKth);
            if (indices == null)
            {
                for (long i = 0; i < c->n; i++)
                {
                    long bits = payload[i];
                    *(decimal*)(line + i * c->inStride) = new decimal(unchecked((int)bits), 0, 0,
                        bits < 0, (byte)((bits >> 48) & 255));
                }
            }
            return true;
        }

        private static T* Gather<T>(byte* line, PartCtx* c, bool inPlace = false) where T : unmanaged
        {
            if (inPlace) return (T*)line;
            T* p = (T*)c->scratch;
            long stride = c->inStride;
            if (stride == sizeof(T))
                Buffer.MemoryCopy(line, p, c->n * sizeof(T), c->n * sizeof(T));
            else
                for (long i = 0; i < c->n; i++) p[i] = *(T*)(line + i * stride);
            return p;
        }

        private static long* Indices(byte* output, PartCtx* c)
        {
            long* idx = c->idx != null ? c->idx : (long*)output;
            QuickSelect.FillIota((byte*)idx, sizeof(long), 0, 0, c->n);
            return idx;
        }

        private static void ScatterIndices(byte* output, PartCtx* c)
        {
            if (c->idx != null)
                for (long i = 0; i < c->n; i++) *(long*)(output + i * c->outStride) = c->idx[i];
        }

        private static void ArgPartLine<T>(byte* inLine, byte* outLine, PartCtx* c) where T : unmanaged, IComparable<T>
        {
            if (typeof(T) == typeof(decimal) && c->nKth != 0 && c->n >= DecimalKeyMin &&
                SelectDecimal(inLine, c->idx != null ? c->idx : (long*)outLine, c))
            {
                ScatterIndices(outLine, c);
                return;
            }
            if (c->inStride == sizeof(T) && c->nKth == 1 &&
                QuickSelect.TryEdgeArgPartition((T*)inLine, c->n, c->kth[0], outLine, c->outStride))
                return;

            T* buf = Gather<T>(inLine, c);
            if (c->inStride != sizeof(T) && c->nKth == 1 &&
                QuickSelect.TryEdgeArgPartition(buf, c->n, c->kth[0], outLine, c->outStride))
                return;
            long* idx = Indices(outLine, c);
            if (c->nKth == 1)
                QuickSelect.SelectSingleKth(buf, idx, c->n, c->kth[0]);
            else
                QuickSelect.PartitionAtMany(buf, idx, c->n, c->kth, c->nKth);
            ScatterIndices(outLine, c);
        }

        private static void ArgPartLineFloat<T>(byte* inLine, byte* outLine, PartCtx* c)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            long n = c->n;
            if (c->inStride == sizeof(T) && c->nKth == 1 &&
                QuickSelect.TryEdgeArgPartition((T*)inLine, n, c->kth[0], outLine, c->outStride))
                return;

            T* p = Gather<T>(inLine, c);
            if (c->inStride != sizeof(T) && c->nKth == 1 &&
                QuickSelect.TryEdgeArgPartition(p, n, c->kth[0], outLine, c->outStride))
                return;
            bool nan = HasNaN(p, n);
            if (c->nKth == 1 && nan)
            {
                // Build both halves of the index column while compacting
                // the values. Reverse just the NaN tail to restore encounter
                // order. This avoids a second read of a possibly strided view.
                long* idx = c->idx != null ? c->idx : (long*)outLine;
                long m = 0, q = n;
                for (long i = 0; i < n; i++)
                {
                    T value = p[i];
                    if (T.IsNaN(value))
                        idx[--q] = i;
                    else
                    {
                        p[m] = value;
                        idx[m++] = i;
                    }
                }
                for (long lo = q, hi = n - 1; lo < hi; lo++, hi--)
                    (idx[lo], idx[hi]) = (idx[hi], idx[lo]);
                QuickSelect.SelectSingleKth(p, idx, m, c->kth[0]);
            }
            else
            {
                long* idx = Indices(outLine, c);
                if (c->nKth == 1)
                    QuickSelect.SelectSingleKth(p, idx, n, c->kth[0]);
                else if (nan)
                    QuickSelect.PartitionAtManyNaN(p, idx, n, c->kth, c->nKth);
                else
                    QuickSelect.PartitionAtMany(p, idx, n, c->kth, c->nKth);
            }
            ScatterIndices(outLine, c);
        }

        private static void ArgPartLineComplex(byte* inLine, byte* outLine, PartCtx* c)
        {
            Complex* buf = Gather<Complex>(inLine, c);
            long* idx = Indices(outLine, c);
            if (c->nKth == 1)
                QuickSelect.SelectComplex(buf, idx, c->n, c->kth[0], ComplexLess);
            else
                QuickSelect.PartitionAtManyComplex(buf, idx, c->n, c->kth, c->nKth);
            ScatterIndices(outLine, c);
        }

        private static NDInnerLoopFunc GetPartitionKernel(NPTypeCode tc) => tc switch
        {
            NPTypeCode.Boolean => static (p, s, c, a) => PartLine<bool>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Byte => static (p, s, c, a) => PartLine<byte>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.SByte => static (p, s, c, a) => PartLine<sbyte>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Int16 => static (p, s, c, a) => PartLine<short>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.UInt16 => static (p, s, c, a) => PartLine<ushort>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Char => static (p, s, c, a) => PartLine<char>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Int32 => static (p, s, c, a) => PartLine<int>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.UInt32 => static (p, s, c, a) => PartLine<uint>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Int64 => static (p, s, c, a) => PartLine<long>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.UInt64 => static (p, s, c, a) => PartLine<ulong>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Single => static (p, s, c, a) => PartLineFloat<float>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Double => static (p, s, c, a) => PartLineFloat<double>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Half => static (p, s, c, a) => PartLineFloat<Half>((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Complex => static (p, s, c, a) => PartLineComplex((byte*)p[0], (PartCtx*)a),
            NPTypeCode.Decimal => static (p, s, c, a) => PartLine<decimal>((byte*)p[0], (PartCtx*)a),
            _ => throw new NotSupportedException($"partition not supported for dtype {tc}"),
        };

        private static NDInnerLoopFunc GetArgPartitionKernel(NPTypeCode tc) => tc switch
        {
            NPTypeCode.Boolean => static (p, s, c, a) => ArgPartLine<bool>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Byte => static (p, s, c, a) => ArgPartLine<byte>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.SByte => static (p, s, c, a) => ArgPartLine<sbyte>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Int16 => static (p, s, c, a) => ArgPartLine<short>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.UInt16 => static (p, s, c, a) => ArgPartLine<ushort>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Char => static (p, s, c, a) => ArgPartLine<char>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Int32 => static (p, s, c, a) => ArgPartLine<int>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.UInt32 => static (p, s, c, a) => ArgPartLine<uint>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Int64 => static (p, s, c, a) => ArgPartLine<long>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.UInt64 => static (p, s, c, a) => ArgPartLine<ulong>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Single => static (p, s, c, a) => ArgPartLineFloat<float>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Double => static (p, s, c, a) => ArgPartLineFloat<double>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Half => static (p, s, c, a) => ArgPartLineFloat<Half>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Complex => static (p, s, c, a) => ArgPartLineComplex((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            NPTypeCode.Decimal => static (p, s, c, a) => ArgPartLine<decimal>((byte*)p[0], (byte*)p[1], (PartCtx*)a),
            _ => throw new NotSupportedException($"argpartition not supported for dtype {tc}"),
        };
    }
}
