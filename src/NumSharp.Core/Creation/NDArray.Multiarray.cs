using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Unmanaged;
using NumSharp.Utilities;

namespace NumSharp
{
    // ---------------------------------------------------------------------------------------------------------------------
    // The C functions of NumPy's multiarray module over arrays (Appendix D's NDArray.Multiarray.cs): np.concatenate's
    // PyArray_ConcatenateInto with its copy paths and its fixed-width string route, and _array_fromobject_generic, the body
    // of np.array / np.asarray / np.asanyarray, by operand kind (an array, a C# array, any C# value). They are the array
    // object's own members (the np-layer dtype plan's D1: functions that create and join arrays), and the np.* functions
    // are facades over them.
    //
    // The file sits beside its facades (Creation/) rather than under Backends/ because its statements still call np.*
    // functions (np.result_type, np.can_cast), which ratchet R2 forbids under Backends/ (plan C3).
    // ---------------------------------------------------------------------------------------------------------------------
    public partial class NDArray
    {
        /// <summary>
        ///     NumPy's <c>PyArray_ConcatenateInto</c> (<c>multiarraymodule.c</c>) with <c>PyArray_ConcatenateArrays</c> and, for
        ///     <c>axis=None</c>, <c>PyArray_ConcatenateFlattenedArrays</c>: the array count, the casting name, the
        ///     <c>out</c> / <c>dtype</c> exclusion, the 0-d check, the ranks and extents, the result descriptor
        ///     (<paramref name="dtype"/>, else <paramref name="out"/>'s, else the inputs' <c>result_type</c>), each input's
        ///     cast check, the result's allocation in NumPy's layout, and the copy of every input into its slab (a memcpy, a
        ///     cast kernel, or the general copy). A fixed-width string anywhere takes the descriptor route
        ///     (<see cref="ConcatenateStrings"/>). The body of <see cref="np.concatenate(NDArray[], int?, NDArray, DType, string)"/>
        ///     on its plain views, once its null check has run.
        /// </summary>
        /// <param name="arrays">The inputs, not null (an element may be: it is reported).</param>
        /// <param name="axis">The axis to join along, or null to join the flattened inputs.</param>
        /// <param name="out">The destination, or null to allocate the result.</param>
        /// <param name="dtype">The result dtype, or null.</param>
        /// <param name="casting">The casting rule's name.</param>
        /// <returns>The joined array: <paramref name="out"/> itself when given.</returns>
        /// <exception cref="ArgumentNullException">An element of <paramref name="arrays"/> is null.</exception>
        /// <exception cref="ArgumentException">An unknown <paramref name="casting"/> name; both <paramref name="out"/> and
        ///     <paramref name="dtype"/>.</exception>
        /// <exception cref="ValueError">No arrays, or a 0-d FIRST array with an axis (NumPy checks only the first array's
        ///     rank there).</exception>
        /// <exception cref="AxisError"><paramref name="axis"/> is out of bounds for the inputs' rank.</exception>
        /// <exception cref="IncorrectShapeException">The inputs' ranks (a later 0-d array included: NumPy's "all the input
        ///     arrays must have same number of dimensions" text) or non-axis extents differ, or <paramref name="out"/> has
        ///     the wrong rank or shape.</exception>
        /// <exception cref="InvalidCastException">An input does not cast to the result dtype under
        ///     <paramref name="casting"/>.</exception>
        /// <remarks>
        ///     The <c>axis=None</c> ravels are disposed here, exceptions included; a result this call allocated is returned or,
        ///     on a string input's error, disposed by the string route.
        /// </remarks>
        [GetSubType("arrays")]
        internal static NDArray concatenate(NDArray[] arrays, int? axis, NDArray @out, DType dtype, string casting)
        {
            // PyArray_ConcatenateInto: "need at least one array to concatenate", NumPy's ValueError.
            if (arrays.Length == 0)
                throw new ValueError("need at least one array to concatenate");

            // Validate casting name up-front. NumPy raises ValueError on invalid
            // casting strings regardless of whether any cast actually occurs.
            switch ((casting ?? string.Empty).ToLowerInvariant())
            {
                case "no":
                case "equiv":
                case "safe":
                case "same_kind":
                case "unsafe":
                    break;
                default:
                    throw new ArgumentException(
                        $"casting must be one of 'no', 'equiv', 'safe', 'same_kind', or 'unsafe', got '{casting}'",
                        nameof(casting));
            }

            // NumPy: out and dtype are mutually exclusive (raises TypeError).
            if (@out is not null && dtype is not null)
                throw new ArgumentException(
                    "concatenate() only takes `out` or `dtype` as an argument, but both were provided.");

            // A null operand is refused before anything reads the operands.
            for (int k = 0; k < arrays.Length; k++)
            {
                if (arrays[k] is null)
                    throw new ArgumentNullException(string.Create(CultureInfo.InvariantCulture, $"{nameof(arrays)}[{k}]"));
            }

            // PyArray_ConcatenateArrays checks the FIRST array's rank only ("zero-dimensional arrays cannot be
            // concatenated"); a later 0-d array meets the per-array rank check below, NumPy's "all the input arrays must
            // have same number of dimensions, ... the array at index 1 has 0 dimension(s)". axis=None ravels every input
            // first (PyArray_ConcatenateFlattenedArrays), so a 0-d input is one element there
            // (np.concatenate((np.array(1), np.array(2)), axis=None) is [1, 2]).
            if (arrays.Length > 0 && arrays[0].ndim == 0 && axis is not null)
                throw new ValueError(
                    "zero-dimensional arrays cannot be concatenated");

            // axis=None: flatten every input to 1-D, then concatenate along axis 0.
            // ravel() allocates a fresh NDArray wrapper per input (even when it returns a
            // view of the caller's storage). Without explicit cleanup those wrappers sit
            // on the finalizer queue, each holding an ARC ref to the caller's buffer.
            // We track the owning array in `disposableWorkArrays` and release in finally.
            NDArray[] workArrays = arrays;
            NDArray[] disposableWorkArrays = null;
            int effectiveAxis;
            if (axis is null)
            {
                disposableWorkArrays = new NDArray[arrays.Length];
                for (int k = 0; k < arrays.Length; k++)
                    disposableWorkArrays[k] = arrays[k].ravel();
                workArrays = disposableWorkArrays;
                effectiveAxis = 0;
            }
            else
            {
                effectiveAxis = axis.Value;
            }

            try
            {
            var first = workArrays[0];
            int ndim = first.ndim;

            // check_and_adjust_axis(&axis, ndim) of PyArray_ConcatenateArrays: NumPy's AxisError for an axis out of range,
            // the axis as given (axis=None ravels first, so its effective axis 0 always fits).
            effectiveAxis = Shape.check_and_adjust_axis(ndim, effectiveAxis);

            // Shape validation: all inputs must have same ndim and match on
            // non-axis dimensions. Accumulate axis size for the result.
            long axisSize = 0;
            bool allC = true;
            var firstShape = (long[])first.Shape.dimensions.Clone();
            for (int k = 0; k < workArrays.Length; k++)
            {
                var src = workArrays[k];
                if (src.ndim != ndim)
                    throw new IncorrectShapeException(
                        string.Create(CultureInfo.InvariantCulture, $"all the input arrays must have same number of dimensions, " +
                        $"but the array at index 0 has {ndim} dimension(s) and the array at index {k} has {src.ndim} dimension(s)"));

                var srcShape = src.Shape.dimensions;
                for (int j = 0; j < ndim; j++)
                {
                    if (j == effectiveAxis) continue;
                    if (srcShape[j] != firstShape[j])
                        throw new IncorrectShapeException(
                            string.Create(CultureInfo.InvariantCulture, $"all the input array dimensions except for the concatenation axis must match exactly, " +
                            $"but along dimension {j}, the array at index 0 has size {firstShape[j]} and the array at index {k} has size {srcShape[j]}"));
                }

                allC &= src.Shape.IsContiguous;
                axisSize += srcShape[effectiveAxis];
            }

            // Fixed-width strings resolve a DESCRIPTOR (the result's width is the widest input's) and copy through the
            // string route: np.concatenate.Strings.cs. The type-code fast paths below would treat a <U1 and a <U5 input as
            // one dtype.
            if (ConcatenateTouchesStrings(workArrays, @out, dtype))
            {
                firstShape[effectiveAxis] = axisSize;
                return ConcatenateStrings(workArrays, effectiveAxis, ndim, firstShape, @out, dtype, casting);
            }

            // Resolve result dtype: dtype= wins, then out=, then NEP50 promotion. The descriptor is kept beside the lane: a
            // lane-sharing C-type class (np.longdouble, Windows' np.intc) is not a storage code, and NumPy's
            // PyArray_ResultType names it for a fresh output (concatenate of longdouble arrays is longdouble).
            NPTypeCode resultType;
            DType resultDescr = null;
            if (dtype is not null)
            {
                resultType = dtype.GetTypeCode();
                resultDescr = dtype;
            }
            else if (@out is not null)
            {
                resultType = @out.GetTypeCode;
            }
            else
            {
                // np.result_type's computation: an operand may be a subclass object (np.bmat's blocks, np.r_'s matrix
                // entries), which the public function would take its subclass path for.
                // Two identical numeric descriptors already identify
                // the common DType. Keep the class (including a
                // lane-sharing C type) instead of round-tripping a code.
                var descriptor = first.dtype;
                resultDescr = workArrays.Length == 2 && ReferenceEquals(descriptor, workArrays[1].dtype) &&
                              !descriptor.Meta._parametric
                    ? descriptor.Meta.default_descr()
                    : np.ResultTypeOf(workArrays);
                resultType = resultDescr.GetTypeCode();
            }

            // Casting rule check: each input must cast to resultType under
            // the requested casting mode. NumPy raises TypeError; we raise
            // InvalidCastException with the NumPy-style message.
            for (int k = 0; k < workArrays.Length; k++)
            {
                var srcType = workArrays[k].GetTypeCode;
                if (srcType == resultType) continue;
                if (!np.can_cast(srcType, resultType, casting))
                    throw new InvalidCastException(
                        $"Cannot cast array data from dtype('{srcType.AsNumpyDtypeName()}') " +
                        $"to dtype('{resultType.AsNumpyDtypeName()}') according to the rule '{casting}'");
            }

            // Compute the output shape.
            firstShape[effectiveAxis] = axisSize;

            // Allocate or validate output.
            NDArray dst;
            if (@out is not null)
            {
                if (@out.ndim != ndim)
                    throw new IncorrectShapeException(
                        "Output array has wrong dimensionality");
                for (int j = 0; j < ndim; j++)
                {
                    if (@out.Shape.dimensions[j] != firstShape[j])
                        throw new IncorrectShapeException(
                            "Output array is the wrong shape");
                }
                dst = @out;
            }
            else
            {
                // NumPy lays the fresh output out along the multi-operand KEEPORDER stride
                // vote (PyArray_CreateMultiSortedStridePerm, ported on Shape): all-C
                // inputs give C; all-F inputs that are not also C give F (both-C&F operands,
                // e.g. (N,1)/(1,N) views, never vote through their size-1 axis and resolve to
                // C); and voting through size-1 axes is what makes np.stack of F-contiguous
                // (3,4) operands allocate the NEITHER-contiguous byte strides (96,8,24) —
                // probed NumPy 2.4.2. The general copy path below writes through dst slice
                // views, so any perm layout fills correctly; the memcpy/cast fast paths gate
                // on contiguity and simply decline the exotic ones.
                Shape retShape;
                if (allC || ndim == 1)
                {
                    // Already in the identity permutation. firstShape
                    // is the private dimensions array created above.
                    retShape = new Shape(firstShape, copy: false);
                }
                else
                {
                    var inputShapes = new Shape[workArrays.Length];
                    for (int k = 0; k < workArrays.Length; k++)
                        inputShapes[k] = workArrays[k].Shape;
                    retShape = Shape.ConcatOutputShape(firstShape, inputShapes);
                }
                // fillZeros: false — every byte is overwritten below.
                dst = new NDArray(resultType, retShape, fillZeros: false);
                // The fresh output takes the result's lane-sharing C-type class, if it is one (a no-op otherwise).
                dst.Storage.AdoptLaneSharingDescr(resultDescr);
            }

            // Layered fast paths:
            // 1. TryDirectMemcpyConcat -- all sources same dtype as dst and
            //    matching layout (C/F): direct Buffer.MemoryCopy per outer
            //    slab, no slice/state construction.
            // 2. TryDirectCastConcat -- all sources contig, dst contig,
            //    mixed dtypes: drive the IL contig cast kernel per source
            //    with computed offsets.
            // 3. General path via NDIter.Copy -- broadcasted sources,
            //    exotic dtype pairs, mixed C/F layouts. NDIter's K-order
            //    axis permutation (added to CreateCopyState) ensures the
            //    unit-stride axis ends up innermost so the IL strided
            //    cast kernel's inner-contig branch fires even for F-contig
            //    sliced dsts. Without that, the strided path took ~17x
            //    longer than the fast paths on 1M F-contig inputs.
            //
            // The fast paths still win ~50-90% on workloads they cover
            // because they skip the dst[axis_range] slice creation and
            // the per-source NDIter state construction -- savings that
            // amortize over many small calls (count_1024) or compound
            // across many copy operations.
            if (TryDirectMemcpyConcat(dst, workArrays, effectiveAxis, ndim, resultType))
                return dst;

            if (@out is null && (TryInterleaveViews(dst, workArrays, effectiveAxis, ndim, resultType) ||
                                  TryJoinMatrices(dst, workArrays, effectiveAxis, ndim, resultType)))
                return dst;

            if (TryDirectCastConcat(dst, workArrays, effectiveAxis, ndim, resultType))
                return dst;

            // General path: NDIter.Copy for anything the fast paths skip.
            var dstAccessor = new Slice[ndim];
            for (int i = 0; i < ndim; i++)
                dstAccessor[i] = Slice.All;

            long dstAxisPos = 0;
            for (int k = 0; k < workArrays.Length; k++)
            {
                var src = workArrays[k];
                var len = src.Shape.dimensions[effectiveAxis];
                if (len == 0) continue; // skip empty inputs along the concat axis

                dstAccessor[effectiveAxis] = new Slice(dstAxisPos, dstAxisPos + len);
                // dstSlice is an owning intermediate (sliced view of dst — a fresh NDArray
                // wrapper sharing storage). Releasing each iteration's wrapper atomically
                // keeps N-source loops from queueing N dead wrappers per concatenate call.
                using var dstSlice = dst[dstAccessor];
                NDIter.Copy(dstSlice, src);

                dstAxisPos += len;
            }

            return dst;
            }
            finally
            {
                if (disposableWorkArrays != null)
                {
                    for (int k = 0; k < disposableWorkArrays.Length; k++)
                        disposableWorkArrays[k]?.Dispose();
                }
            }
        }

        /// <summary>
        ///     Same-dtype fast path: when all sources match the destination
        ///     dtype and every operand (sources + dst) is C-contiguous (or
        ///     all F-contiguous), perform a direct <see cref="Buffer.MemoryCopy(void*, void*, long, long)"/>
        ///     per outer block. Skips the <c>dst[axis_range]</c> slice which
        ///     would produce a non-contig view for F-contig dst (see the
        ///     justification block in <see cref="concatenate"/>).
        /// </summary>
        /// <returns>True if the fast path applied and the copy was performed.</returns>
        private static unsafe bool TryDirectMemcpyConcat(
            NDArray dst, NDArray[] sources, int axis, int ndim, NPTypeCode resultType)
        {
            if (!dst.Shape.IsWriteable)
                return false;

            // Try matching layouts: C-contig sources + C-contig dst, or
            // F-contig sources + F-contig dst. Mixed layouts go through the
            // general path.
            bool cPath = dst.Shape.IsContiguous;
            bool fPath = !cPath && dst.Shape.IsFContiguous;

            if (!cPath && !fPath)
                return false;

            for (int k = 0; k < sources.Length; k++)
            {
                var s = sources[k];
                if (s.GetTypeCode != resultType) return false;
                if (s.Shape.IsBroadcasted) return false;
                if (cPath)
                {
                    if (!s.Shape.IsContiguous) return false;
                }
                else // fPath
                {
                    if (!s.Shape.IsFContiguous) return false;
                }
            }

            int elemSize = resultType.SizeOf();

            // For C-contig:
            //   outerCount = product of dims [0..axis-1]   (slower-varying axes)
            //   innerStride = product of dims [axis+1..ndim-1] (faster-varying axes)
            // For F-contig (mirror image):
            //   outerCount = product of dims [axis+1..ndim-1]  (slower-varying axes in F-order)
            //   innerStride = product of dims [0..axis-1]      (faster-varying axes in F-order)
            long outerCount = 1, innerStride = 1;
            if (cPath)
            {
                for (int i = 0; i < axis; i++) outerCount *= dst.Shape.dimensions[i];
                for (int i = axis + 1; i < ndim; i++) innerStride *= dst.Shape.dimensions[i];
            }
            else
            {
                for (int i = axis + 1; i < ndim; i++) outerCount *= dst.Shape.dimensions[i];
                for (int i = 0; i < axis; i++) innerStride *= dst.Shape.dimensions[i];
            }

            // Per-outer dst row size in elements = sum of src.shape[axis] * innerStride.
            // Equivalent to dst.shape[axis] * innerStride.
            long dstRowSize = dst.Shape.dimensions[axis] * innerStride;
            long dstRowBytes = dstRowSize * elemSize;

            // Degenerate-slab specialization: (N,1)-style concats (column_stack
            // of 1-D inputs) shrink each per-outer slab to a handful of bytes —
            // the generic loop below would issue outerCount*nsrc dynamic-size
            // Buffer.MemoryCopy calls (~4.5ns each through Memmove dispatch;
            // 2M of them for two 1M columns). When every slab is the same tiny
            // size, an interleave loop with CONSTANT-size stores runs ~10-20x
            // faster (~0.2ns/copy) because the JIT reduces each copy to a
            // single fixed-width load/store pair. No setup cost beyond the
            // O(nsrc) uniformity check, so it applies at every outerCount.
            if (TryUniformTinySlabInterleave(
                    dst, sources, axis, innerStride, elemSize, outerCount, dstRowBytes))
                return true;

            byte* dstBase = dst.Storage.Address;
            // Account for sliced/aliased output via Shape.offset (offset is in elements for unmanaged storage).
            long dstOffsetBytes = dst.Shape.Offset * elemSize;

            // The common two-input case needs only the two source
            // pointers and slab widths. Preserve the row-major copy
            // order for explicit outputs, including overlapping views.
            if (sources.Length == 2)
            {
                var a = sources[0];
                var b = sources[1];
                long left = a.Shape.dimensions[axis] * innerStride * elemSize;
                long right = dstRowBytes - left;
                byte* pa = a.Storage.Address + a.Shape.offset * elemSize;
                byte* pb = b.Storage.Address + b.Shape.offset * elemSize;
                byte* dstRow = dstBase + dstOffsetBytes;
                for (long row = 0; row < outerCount; row++, dstRow += dstRowBytes, pa += left, pb += right)
                {
                    if (left != 0) Buffer.MemoryCopy(pa, dstRow, left, left);
                    if (right != 0) Buffer.MemoryCopy(pb, dstRow + left, right, right);
                }
                GC.KeepAlive(sources);
                GC.KeepAlive(dst);
                return true;
            }

            // Pre-compute each source's per-outer slab size in bytes.
            // For axis=0, outerCount==1 so this is the entire source.
            // For axis=last, slabBytes is one element-row worth.
            long[] slabBytes = new long[sources.Length];
            byte*[] srcBases = new byte*[sources.Length];
            long[] srcOffsetBytes = new long[sources.Length];
            for (int k = 0; k < sources.Length; k++)
            {
                slabBytes[k] = sources[k].Shape.dimensions[axis] * innerStride * elemSize;
                srcBases[k] = sources[k].Storage.Address;
                srcOffsetBytes[k] = sources[k].Shape.Offset * elemSize;
            }

            // Walk outer iterations, copying each source's slab into the dst row.
            for (long outer = 0; outer < outerCount; outer++)
            {
                long dstRowStart = dstOffsetBytes + outer * dstRowBytes;
                long dstWritePos = 0;
                for (int k = 0; k < sources.Length; k++)
                {
                    long bytes = slabBytes[k];
                    if (bytes == 0) continue;
                    Buffer.MemoryCopy(
                        source: srcBases[k] + srcOffsetBytes[k] + outer * bytes,
                        destination: dstBase + dstRowStart + dstWritePos,
                        destinationSizeInBytes: bytes,
                        sourceBytesToCopy: bytes);
                    dstWritePos += bytes;
                }
            }

            return true;
        }

        /// <summary>
        ///     Interleave specialization for <see cref="TryDirectMemcpyConcat"/>:
        ///     when every source contributes the SAME tiny per-outer slab
        ///     (1/2/4/8/16 bytes — the (N,1) column pattern), copy via
        ///     constant-size loads/stores instead of dynamic-size
        ///     <see cref="Buffer.MemoryCopy(void*, void*, long, long)"/>. The o-outer order keeps dst
        ///     writes sequential (write-combining friendly).
        /// </summary>
        /// <returns>True if the specialization applied and copied everything.</returns>
        private static unsafe bool TryUniformTinySlabInterleave(
            NDArray dst, NDArray[] sources, int axis, long innerStride,
            int elemSize, long outerCount, long dstRowBytes)
        {
            int nsrc = sources.Length;

            long slab = sources[0].Shape.dimensions[axis] * innerStride * elemSize;
            if (slab != 1 && slab != 2 && slab != 4 && slab != 8 && slab != 16)
                return false;
            for (int k = 1; k < nsrc; k++)
                if (sources[k].Shape.dimensions[axis] * innerStride * elemSize != slab)
                    return false;

            byte* dRow = dst.Storage.Address + dst.Shape.Offset * elemSize;
            byte** srcPtrs = stackalloc byte*[nsrc];
            for (int k = 0; k < nsrc; k++)
                srcPtrs[k] = sources[k].Storage.Address + sources[k].Shape.Offset * elemSize;

            if (nsrc == 2 && outerCount >= 32)
            {
                // An explicit out can overlap a source. Preserve the existing
                // scalar traversal in that case, including partial overlaps.
                long bytes = outerCount * slab;
                byte* end = dRow + 2 * bytes;
                if ((srcPtrs[0] + bytes <= dRow || end <= srcPtrs[0]) &&
                    (srcPtrs[1] + bytes <= dRow || end <= srcPtrs[1]))
                {
                    switch (slab)
                    {
                        case 1: InterleavePair<byte>(srcPtrs[0], srcPtrs[1], dRow, outerCount); break;
                        case 2: InterleavePair<ushort>(srcPtrs[0], srcPtrs[1], dRow, outerCount); break;
                        case 4: InterleavePair<uint>(srcPtrs[0], srcPtrs[1], dRow, outerCount); break;
                        case 8: InterleavePair<ulong>(srcPtrs[0], srcPtrs[1], dRow, outerCount); break;
                        case 16: InterleavePair<Vector128<byte>>(srcPtrs[0], srcPtrs[1], dRow, outerCount); break;
                    }
                    return true;
                }
            }

            switch (slab)
            {
                case 1:
                    for (long o = 0; o < outerCount; o++)
                    {
                        byte* d = dRow + o * dstRowBytes;
                        for (int k = 0; k < nsrc; k++)
                            d[k] = srcPtrs[k][o];
                    }

                    break;
                case 2:
                    for (long o = 0; o < outerCount; o++)
                    {
                        byte* d = dRow + o * dstRowBytes;
                        for (int k = 0; k < nsrc; k++)
                            *(ushort*)(d + k * 2) = *(ushort*)(srcPtrs[k] + o * 2);
                    }

                    break;
                case 4:
                    for (long o = 0; o < outerCount; o++)
                    {
                        byte* d = dRow + o * dstRowBytes;
                        for (int k = 0; k < nsrc; k++)
                            *(uint*)(d + k * 4) = *(uint*)(srcPtrs[k] + o * 4);
                    }

                    break;
                case 8:
                    for (long o = 0; o < outerCount; o++)
                    {
                        byte* d = dRow + o * dstRowBytes;
                        for (int k = 0; k < nsrc; k++)
                            *(ulong*)(d + k * 8) = *(ulong*)(srcPtrs[k] + o * 8);
                    }

                    break;
                case 16:
                    for (long o = 0; o < outerCount; o++)
                    {
                        byte* d = dRow + o * dstRowBytes;
                        for (int k = 0; k < nsrc; k++)
                        {
                            var s = (ulong*)(srcPtrs[k] + o * 16);
                            var t = (ulong*)(d + k * 16);
                            t[0] = s[0];
                            t[1] = s[1];
                        }
                    }

                    break;
            }

            return true;
        }

        // Concatenating two matrices either stacks their rows or
        // places them side by side. Inserting an axis of length one
        // for stack leaves the same two-dimensional source traversals.
        private static unsafe bool TryJoinMatrices(
            NDArray dst, NDArray[] sources, int axis, int ndim, NPTypeCode type)
        {
            if (sources.Length != 2 || ndim is not (2 or 3) || axis > 1 || dst.size < 512 ||
                !dst.Shape.IsContiguous || sources[0].typecode != type || sources[1].typecode != type ||
                !Backends.Kernels.DirectILKernelGenerator.Enabled) return false;
            if (ndim == 3 && (sources[0].Shape.dimensions[axis] != 1 || sources[1].Shape.dimensions[axis] != 1))
                return false;

            int size = type.SizeOf();
            int row = ndim == 2 || axis == 1 ? 0 : 1;
            long pitch = dst.Shape.strides[row];
            long advance = dst.Shape.strides[axis] * size;
            byte* target = (byte*)dst.Address;
            foreach (var src in sources)
            {
                var s = src.Shape;
                Backends.Kernels.MatrixCopy.Copy((byte*)src.Address + s.offset * size, s.strides[row], s.strides[^1],
                    target, pitch, s.dimensions[row], s.dimensions[^1], type);
                target += advance * s.dimensions[axis];
            }
            GC.KeepAlive(sources);
            return true;
        }

        // A pair of (n,1) or (m,n,1) views concatenated along the
        // last axis forms adjacent pairs. Writing both outputs at once
        // avoids strided stores and two walks over each destination row.
        // This route is only for fresh outputs, never explicit aliases.
        private static unsafe bool TryInterleaveViews(
            NDArray dst, NDArray[] sources, int axis, int ndim, NPTypeCode type)
        {
            if (sources.Length != 2 || ndim is not (2 or 3) || axis != ndim - 1 ||
                !dst.Shape.IsContiguous || dst.size < 64 ||
                sources[0].typecode != type || sources[1].typecode != type ||
                sources[0].Shape.dimensions[axis] != 1 || sources[1].Shape.dimensions[axis] != 1)
                return false;
            switch (type.SizeOf())
            {
                case 1: InterleaveRows<byte>(sources[0], sources[1], dst); break;
                case 2: InterleaveRows<ushort>(sources[0], sources[1], dst); break;
                case 4: InterleaveRows<uint>(sources[0], sources[1], dst); break;
                case 8: InterleaveRows<ulong>(sources[0], sources[1], dst); break;
                case 16: InterleaveRows<Vector128<byte>>(sources[0], sources[1], dst); break;
                default: return false;
            }
            GC.KeepAlive(sources);
            return true;
        }

        private static unsafe void InterleaveRows<T>(NDArray a, NDArray b, NDArray dst) where T : unmanaged
        {
            var sa = a.Shape;
            var sb = b.Shape;
            var x = (T*)a.Address + sa.offset;
            var y = (T*)b.Address + sb.offset;
            var p = (T*)dst.Address;
            long n = sa.dimensions[^2], rows = dst.size / 2 / n;
            long sx = sa.strides[^2], sy = sb.strides[^2];
            for (long row = 0; row < rows; row++)
            {
                T* left = x + row * sa.strides[0];
                T* right = y + row * sb.strides[0];
                if (sx == 1 && sy == 1)
                    InterleavePair<T>((byte*)left, (byte*)right, (byte*)p, n);
                else
                {
                    for (long i = 0; i < n; i++, left += sx, right += sy)
                    {
                        System.Runtime.CompilerServices.Unsafe.WriteUnaligned(p + i * 2, System.Runtime.CompilerServices.Unsafe.ReadUnaligned<T>(left));
                        System.Runtime.CompilerServices.Unsafe.WriteUnaligned(p + i * 2 + 1, System.Runtime.CompilerServices.Unsafe.ReadUnaligned<T>(right));
                    }
                }
                p += n * 2;
            }
        }

        // NumPy's two sliding destination views together form a dense
        // stream. Unpack within both register halves and put the pairs
        // back in physical order. T describes the slab, not the dtype.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void InterleavePair<T>(byte* a, byte* b, byte* dst, long n) where T : unmanaged
        {
            long i = 0;
            if (Avx2.IsSupported && sizeof(T) <= 8)
            {
                const int bytes = 32;
                int width = bytes / sizeof(T);
                for (; i <= n - width; i += width)
                {
                    var x = Vector256.Load(a + i * sizeof(T));
                    var y = Vector256.Load(b + i * sizeof(T));
                    Vector256<byte> lo, hi;
                    if (sizeof(T) == 1)
                    {
                        lo = Avx2.UnpackLow(x, y);
                        hi = Avx2.UnpackHigh(x, y);
                    }
                    else if (sizeof(T) == 2)
                    {
                        lo = Avx2.UnpackLow(x.AsUInt16(), y.AsUInt16()).AsByte();
                        hi = Avx2.UnpackHigh(x.AsUInt16(), y.AsUInt16()).AsByte();
                    }
                    else if (sizeof(T) == 4)
                    {
                        lo = Avx2.UnpackLow(x.AsUInt32(), y.AsUInt32()).AsByte();
                        hi = Avx2.UnpackHigh(x.AsUInt32(), y.AsUInt32()).AsByte();
                    }
                    else
                    {
                        lo = Avx2.UnpackLow(x.AsUInt64(), y.AsUInt64()).AsByte();
                        hi = Avx2.UnpackHigh(x.AsUInt64(), y.AsUInt64()).AsByte();
                    }
                    byte* target = dst + 2 * i * sizeof(T);
                    Avx2.Permute2x128(lo, hi, 0x20).Store(target);
                    Avx2.Permute2x128(lo, hi, 0x31).Store(target + bytes);
                }
            }
            for (; i < n; i++)
            {
                var p = dst + 2 * i * sizeof(T);
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(p,
                    System.Runtime.CompilerServices.Unsafe.ReadUnaligned<T>(a + i * sizeof(T)));
                System.Runtime.CompilerServices.Unsafe.WriteUnaligned(p + sizeof(T),
                    System.Runtime.CompilerServices.Unsafe.ReadUnaligned<T>(b + i * sizeof(T)));
            }
        }

        /// <summary>
        ///     Cross-dtype fast path: same shape/layout assumptions as
        ///     <see cref="TryDirectMemcpyConcat"/>, but drives the IL-generated
        ///     contig cast kernel per source instead of <see cref="Buffer.MemoryCopy(void*, void*, long, long)"/>.
        ///     Avoids the slice-then-NDIter detour for the same F-contig
        ///     reason (slice produces non-contig view, NDIter falls into
        ///     strided cast path, ~17x slower for F-contig).
        /// </summary>
        private static unsafe bool TryDirectCastConcat(
            NDArray dst, NDArray[] sources, int axis, int ndim, NPTypeCode resultType)
        {
            if (!dst.Shape.IsWriteable)
                return false;

            bool cPath = dst.Shape.IsContiguous;
            bool fPath = !cPath && dst.Shape.IsFContiguous;
            if (!cPath && !fPath)
                return false;

            for (int k = 0; k < sources.Length; k++)
            {
                if (sources[k].Shape.IsBroadcasted) return false;
                if (cPath)
                {
                    if (!sources[k].Shape.IsContiguous) return false;
                }
                else
                {
                    if (!sources[k].Shape.IsFContiguous) return false;
                }
            }

            // Resolve a cast kernel for every distinct (src dtype → resultType).
            // Bail to the general path if any pair is unsupported.
            var kernels = new Backends.Kernels.DirectILKernelGenerator.CastKernel[sources.Length];
            for (int k = 0; k < sources.Length; k++)
            {
                if (sources[k].GetTypeCode == resultType)
                {
                    kernels[k] = null; // sentinel for "use memcpy"
                }
                else
                {
                    var kk = Backends.Kernels.DirectILKernelGenerator
                        .TryGetCastKernel(sources[k].GetTypeCode, resultType);
                    if (kk is null) return false;
                    kernels[k] = kk;
                }
            }

            int dstElemSize = resultType.SizeOf();

            long outerCount = 1, innerStride = 1;
            if (cPath)
            {
                for (int i = 0; i < axis; i++) outerCount *= dst.Shape.dimensions[i];
                for (int i = axis + 1; i < ndim; i++) innerStride *= dst.Shape.dimensions[i];
            }
            else
            {
                for (int i = axis + 1; i < ndim; i++) outerCount *= dst.Shape.dimensions[i];
                for (int i = 0; i < axis; i++) innerStride *= dst.Shape.dimensions[i];
            }

            // Same degenerate-slab guard as TryDirectMemcpyConcat: tiny per-outer
            // slabs across many rows lose to the general strided-kernel path.
            if (outerCount >= 1024)
            {
                long maxSlabBytes = 0;
                for (int k = 0; k < sources.Length; k++)
                {
                    long sb = sources[k].Shape.dimensions[axis] * innerStride * dstElemSize;
                    if (sb > maxSlabBytes)
                        maxSlabBytes = sb;
                }

                if (maxSlabBytes <= 16)
                    return false;
            }

            long dstRowElems = dst.Shape.dimensions[axis] * innerStride;
            long dstRowBytes = dstRowElems * dstElemSize;

            byte* dstBase = dst.Storage.Address;
            long dstOffsetBytes = dst.Shape.Offset * dstElemSize;

            // Per-source: element count per outer slab + base/byte offsets.
            long[] slabElems = new long[sources.Length];
            long[] slabBytesDst = new long[sources.Length];
            int[] srcElemSize = new int[sources.Length];
            byte*[] srcBases = new byte*[sources.Length];
            long[] srcOffsetBytes = new long[sources.Length];
            for (int k = 0; k < sources.Length; k++)
            {
                slabElems[k] = sources[k].Shape.dimensions[axis] * innerStride;
                srcElemSize[k] = sources[k].GetTypeCode.SizeOf();
                slabBytesDst[k] = slabElems[k] * dstElemSize;
                srcBases[k] = sources[k].Storage.Address;
                srcOffsetBytes[k] = sources[k].Shape.Offset * srcElemSize[k];
            }

            for (long outer = 0; outer < outerCount; outer++)
            {
                long dstRowStart = dstOffsetBytes + outer * dstRowBytes;
                long dstWritePos = 0;
                for (int k = 0; k < sources.Length; k++)
                {
                    long elems = slabElems[k];
                    if (elems == 0) continue;

                    byte* srcPtr = srcBases[k] + srcOffsetBytes[k] + outer * elems * srcElemSize[k];
                    byte* dstPtr = dstBase + dstRowStart + dstWritePos;

                    var kernel = kernels[k];
                    if (kernel is null)
                    {
                        Buffer.MemoryCopy(
                            source: srcPtr,
                            destination: dstPtr,
                            destinationSizeInBytes: slabBytesDst[k],
                            sourceBytesToCopy: slabBytesDst[k]);
                    }
                    else
                    {
                        kernel(srcPtr, dstPtr, elems);
                    }

                    dstWritePos += slabBytesDst[k];
                }
            }

            return true;
        }

        /// <summary>
        ///     Whether a concatenation involves a fixed-width string dtype — an input, the <c>out</c> array or the requested
        ///     <c>dtype</c> — and so must resolve its result by DESCRIPTOR.
        /// </summary>
        /// <param name="arrays">The (validated) inputs.</param>
        /// <param name="out">The output array, or null.</param>
        /// <param name="dtype">The requested dtype, or null.</param>
        /// <returns>True when the string route applies.</returns>
        private static bool ConcatenateTouchesStrings(NDArray[] arrays, NDArray @out, DType dtype)
        {
            if (dtype?.Meta is StringDTypeMeta || @out?.typecode == NPTypeCode.String)
                return true;
            foreach (var a in arrays)
                if (a.typecode == NPTypeCode.String)
                    return true;
            return false;
        }

        /// <summary>
        ///     <c>np.concatenate</c> when a string dtype is involved — NumPy's <c>PyArray_ConcatenateInto</c> over
        ///     descriptors: the result descriptor is <paramref name="dtype"/> adapted to the inputs
        ///     (<c>PyArray_FindConcatenationDescriptor</c>: an unsized <c>'U'</c> takes the widest input's length), else
        ///     <paramref name="out"/>'s, else the inputs' <c>result_type</c> (<c>U3 + S5 → &lt;U5</c>); every input must cast
        ///     to it under <paramref name="casting"/>; each input is then copied into its slab of the result through the string
        ///     copy route (truncation, NUL padding, <c>S ↔ U</c> ASCII checks).
        /// </summary>
        /// <param name="arrays">The inputs (same rank, matching non-axis extents — already validated).</param>
        /// <param name="axis">The normalized concatenation axis.</param>
        /// <param name="ndim">The inputs' rank.</param>
        /// <param name="resultDims">The result dimensions.</param>
        /// <param name="out">The output array, or null to allocate.</param>
        /// <param name="dtype">The requested dtype, or null.</param>
        /// <param name="casting">The casting rule name (validated by the caller).</param>
        /// <returns>The concatenated array (<paramref name="out"/> when given).</returns>
        /// <exception cref="InvalidCastException">An input cannot cast to the result descriptor under <paramref name="casting"/>
        ///     (NumPy's TypeError text: <c>Cannot cast array data from dtype('&lt;U1') to dtype('S3') according to the rule
        ///     'same_kind'</c>).</exception>
        /// <exception cref="IncorrectShapeException"><paramref name="out"/> has the wrong rank or shape.</exception>
        /// <exception cref="UnicodeEncodeError">A <c>U</c> input is not ASCII and the result is <c>S</c>.</exception>
        /// <exception cref="UnicodeDecodeError">An <c>S</c> input is not ASCII and the result is <c>U</c>.</exception>
        /// <exception cref="ValueError">A text input does not parse into a numeric result (NumPy's <c>int()</c> /
        ///     <c>float()</c> / <c>complex()</c> texts).</exception>
        /// <exception cref="OverflowError">An integer text input does not fit a numeric result.</exception>
        /// <remarks>
        ///     <b>Order (NumPy's <c>PyArray_ConcatenateArrays</c>).</b> The <paramref name="out"/> shape first; then each input
        ///     in turn through <c>PyArray_AssignArray</c> — its casting rule, then its conversion — so the FIRST input's rule or
        ///     conversion error wins over a later input's (a non-ASCII <c>S</c> input before a <c>U5</c> input that fails
        ///     <c>'safe'</c> into <c>&lt;U3</c> reports the UnicodeDecodeError). A numeric input into a text result is written
        ///     as its numbers' <c>str()</c>; a text input into a numeric result is parsed. An EMPTY input converts nothing.
        /// </remarks>
        private static NDArray ConcatenateStrings(NDArray[] arrays, int axis, int ndim, long[] resultDims, NDArray @out, DType dtype, string casting)
        {
            var rule = DTypeCasting.ParseCasting((casting ?? string.Empty).ToLowerInvariant());

            DType result;
            if (dtype is not null)
                result = FindConcatenationDescriptor(arrays, dtype);
            else if (@out is not null)
                result = @out.dtype;
            else
                result = DTypePromotion.ResultType(arrays.Cast<object>().ToArray());

            NDArray dst;
            if (@out is not null)
            {
                if (@out.ndim != ndim)
                    throw new IncorrectShapeException("Output array has wrong dimensionality");
                for (int j = 0; j < ndim; j++)
                {
                    if (@out.Shape.dimensions[j] != resultDims[j])
                        throw new IncorrectShapeException(
                            "Output array is the wrong shape");
                }
                dst = @out;
            }
            else
            {
                // NumPy's multi-operand KEEPORDER layout vote, as for every dtype.
                var inputShapes = new Shape[arrays.Length];
                for (int k = 0; k < arrays.Length; k++)
                    inputShapes[k] = arrays[k].Shape;
                // The pieces cover the result exactly, so a U result skips the NEEDS_INIT zero fill. (A deferred numeric
                // input leaves its slab unwritten, but then the result is discarded below.)
                dst = NDArray.ForOverwrite(result, Shape.ConcatOutputShape(resultDims, inputShapes));
            }

            try
            {
                var accessor = new Slice[ndim];
                for (int i = 0; i < ndim; i++)
                    accessor[i] = Slice.All;

                long position = 0;
                foreach (var src in arrays)
                {
                    // PyArray_AssignArray, input by input: the casting rule (a dtype check, so it runs for an empty input
                    // too), then the conversion — a number written as its scalar's str(), a text parsed (the copy route's
                    // NDTextConversion), so a parse error is reported at its input, after the inputs before it were written.
                    if (!DTypeCasting.CanCastTypeTo(src.dtype, result, rule))
                        throw DTypeCasting.InvalidCastError(src.dtype, result, rule, scalar: false);

                    long len = src.Shape.dimensions[axis];
                    if (len == 0)
                        continue;
                    accessor[axis] = new Slice(position, position + len);
                    // The slab view is a fresh wrapper over dst's storage: release it each iteration.
                    using var slab = dst[accessor];
                    NDIter.Copy(slab.Storage, src.Storage);
                    position += len;
                }
                return dst;
            }
            catch
            {
                // A failing input discards the result NumSharp allocated (a caller's out keeps what was written, as in NumPy).
                if (@out is null)
                    dst.Dispose();
                throw;
            }
        }

        /// <summary>
        ///     NumPy's <c>PyArray_FindConcatenationDescriptor</c>: a SIZED requested descriptor is used as given; an unsized
        ///     string class (<c>'U'</c>, <c>'S'</c>) becomes the common instance of every input cast to it (the widest).
        /// </summary>
        /// <param name="arrays">The inputs.</param>
        /// <param name="requested">The requested dtype.</param>
        /// <returns>The result descriptor.</returns>
        /// <exception cref="TypeError">An input has no cast to the requested class.</exception>
        private static DType FindConcatenationDescriptor(NDArray[] arrays, DType requested)
        {
            if (!(requested.itemsize == 0 && requested.Meta is StringDTypeMeta))
                return requested;
            return DTypePromotion.CastToDTypeAndPromoteDescriptors(arrays.Select(a => a.dtype).ToArray(), requested.Meta);
        }

        /// <summary>
        ///     NumPy's <c>_array_fromobject_generic</c> (<c>multiarraymodule.c</c>) for an ARRAY operand, the body of
        ///     <see cref="np.asarray(NDArray, DType, char?, bool?, NDArray, string)"/> once the class boundaries, the device and
        ///     <c>like=</c> were handled: Python's <c>None</c> (a new 0-d array of the dtype's setitem value), a C# literal
        ///     packed as the Python scalar it stands for (<c>PyArray_Pack</c>, with its range checks), then the request - the
        ///     array itself when its dtype and layout satisfy it, a view when the requested descriptor is an equal but
        ///     distinct object, else a copy or a cast in the requested order, which <c>copy=false</c> refuses.
        /// </summary>
        /// <param name="a">The operand; null is Python's <c>None</c>, and a C# literal's 0-d array
        ///     (<see cref="NDArray.WasPythonLiteral"/>) is NumPy's Python scalar.</param>
        /// <param name="dtype">The requested dtype, or null to keep the operand's.</param>
        /// <param name="order"><c>'C'</c>, <c>'F'</c>, <c>'A'</c> or <c>'K'</c>: only C and F can force a copy.</param>
        /// <param name="copy">NumPy's tri-state: null copies only when needed, true always, false never (raising when
        ///     needed).</param>
        /// <returns><paramref name="a"/> itself, a view of it, or a new array.</returns>
        /// <exception cref="NotSupportedException"><paramref name="a"/> is null and <paramref name="dtype"/> is null (NumPy
        ///     builds an object array, which NumSharp has no storage for).</exception>
        /// <exception cref="ArgumentException"><paramref name="copy"/> is false and a copy, a cast or a literal's / None's
        ///     conversion is needed (NumPy's "Unable to avoid copy" ValueError).</exception>
        /// <exception cref="OverflowError">A C# literal out of an integer <paramref name="dtype"/>'s range.</exception>
        /// <exception cref="ValueError">A NaN literal into an integer dtype, or an unknown <paramref name="order"/>.</exception>
        /// <exception cref="TypeError">A complex literal into a real dtype, or None into an integer (or decimal) one.</exception>
        /// <remarks>An explicit 0-d array (<see cref="NDArray.IsExplicitZeroDimArray"/>) stays one through the copy, the cast
        ///     and the view: the mark is per object, so every new object receives it. A NumPy scalar (a read-only 0-d array
        ///     <see cref="NDArray.IsNumPyScalar"/> calls one) is never returned as itself: NumPy converts the scalar object
        ///     into a NEW writeable explicit 0-d array, and refuses <paramref name="copy"/> = false for it.</remarks>
        [AsArray]
        internal static NDArray asarray(NDArray a, DType dtype, char order, bool? copy)
        {
            // Python's None: a Python object, so np.asarray(None, dtype) builds a NEW 0-d array of its setitem value (NaN,
            // nan+nanj, False, 'None', a StringDType NA object; int(None)'s TypeError) — which copy=false refuses before
            // anything is converted (PyArray_FromAny's NPY_ARRAY_ENSURENOCOPY check precedes the pack). Without a dtype
            // NumPy's discovery gives the object dtype.
            if (a is null)
            {
                if (dtype is null)
                    throw NDArray.NoneWithoutDtype("np.asarray");
                if (copy == false)
                    throw new ArgumentException(UnableToAvoidCopyText, nameof(copy));
                return NDArray.NoneForStore(dtype);
            }

            NDMemmap mapped = a as NDMemmap;
            mapped?.ThrowIfDisposed();

            // A C# literal (NDArray.WasPythonLiteral) is NumPy's Python scalar, which np.asarray(value, dtype=...) converts
            // with PyArray_Pack into a NEW array: np.asarray(1000, dtype=np.int8) raises "Python integer 1000 out of bounds
            // for int8" and np.asarray(1.5, dtype=np.int8) is 1 — where a 0-d ndarray would be cast. A fresh array can never
            // satisfy copy=false (NumPy's "Unable to avoid copy" for any Python scalar).
            if (a.WasPythonLiteral && dtype is not null && !Backends.Strings.NDStringStorage.IsString(dtype))
            {
                var packed = NDArray.PackForStore(a, dtype.GetTypeCode(), pyArrayPackRoute: false);
                if (!ReferenceEquals(packed, a))
                {
                    if (copy == false)
                    {
                        packed.Dispose();
                        throw new ArgumentException(UnableToAvoidCopyText, nameof(copy));
                    }

                    return packed;
                }
            }

            // A string request is satisfied only by a string array of that class AND width (an unsized 'U' adapts to the
            // array first); the storage lane alone would let a <U4 array pass for 'S' or 'U2'.
            bool typeMatches = dtype == null || Backends.UnmanagedStorage.SatisfiesRequest(a, dtype);

            // A NumPy SCALAR - a read-only 0-d array that is no explicit array: a reduction's result, NDArray.Scalar(...) -
            // is a Python object to NumPy, not an ndarray, so PyArray_FromAny builds a NEW 0-d ARRAY of it: writeable, an
            // explicit array (np.isscalar(np.asarray(np.float64(1.5))) is False), never the scalar itself, and copy=False
            // cannot be satisfied (probed 2.4.2: "Unable to avoid copy"). A writeable 0-d array (np.zeros(()), an out=
            // operand) is an ndarray here, returned as itself below, so code that writes through np.asarray(out) still
            // writes into the caller's array.
            if (a.IsNumPyScalar && !a.Shape.IsWriteable && !a.WasScalarArgument)
            {
                if (copy == false)
                    throw new ArgumentException(UnableToAvoidCopyText, nameof(copy));
                NDArray fresh = typeMatches ? a.copy() : a.astype(dtype, copy: true);
                return fresh.MarkExplicitZeroDimArray();
            }

            bool layoutMatches = LayoutAlreadyOK(a.Shape, order);
            bool noCopyNeeded = typeMatches && layoutMatches;

            // A copy or a cast of an explicit 0-d ARRAY is an explicit 0-d array again (NumPy returns a 0-d ndarray
            // from np.asarray(np.array(2), dtype=float)); the mark is per object, so it is carried over by hand.
            bool explicitZeroDim = a.IsExplicitZeroDimArray;

            // The copies keep NumPy's order code as given: astype / copy resolve 'K' to the source's own axis order
            // (a transposed or broadcast source keeps its layout), which resolving to C-or-F first would lose.
            // A CAST under 'A' is a K-order cast (parity QA-36): NumPy's fast exit (the same or an equivalent descriptor)
            // copies with PyArray_NewCopy(order='A') - F for an F-only array, else C - but a dtype change reaches
            // PyArray_FromArray, whose flags carry F_CONTIGUOUS only for an F-only array and nothing otherwise, so its
            // copy is NPY_KEEPORDER: a permuted float64 source cast to float32 keeps strides (16, 32, 4). K also gives
            // F for an F-only source, so 'A' and 'K' agree on every cast.
            char castOrder = order == 'A' ? 'K' : order;
            if (copy == true)
            {
                NDArray copied = !typeMatches ? a.astype(dtype, copy: true, order: castOrder) : a.copy(order);
                return explicitZeroDim ? copied.MarkExplicitZeroDimArray() : copied;
            }

            if (copy == false && !noCopyNeeded)
                throw new ArgumentException(UnableToAvoidCopyText, nameof(copy));

            // NumPy (_array_fromobject_generic) returns the array itself when no dtype was given or the requested descriptor
            // IS the array's — a builtin singleton, or an unsized string class, which adapts to the array's own descriptor;
            // an EQUAL descriptor that is another object (every sized string descriptor is a fresh object) gets a view of
            // the array with that descriptor: np.asarray(u, dtype='<U2') shares u's memory but is not u (owndata false).
            if (noCopyNeeded)
            {
                if (mapped is null && (dtype is null || ReferenceEquals(dtype, a.dtype) || dtype.itemsize == 0))
                    return a;
                // The view is a new object, and the explicit-0-d mark is per object: NumPy's view of an explicit 0-d array
                // is an explicit 0-d array too, so the mark is carried over like on the copy paths.
                NDArray view = a.WrapStorageView(a.Storage.Alias(a.Shape), subok: false);
                return explicitZeroDim ? view.MarkExplicitZeroDimArray() : view;
            }

            // copy == null && !noCopyNeeded: copy / cast as required (a cast under 'A' in K order, as above).
            NDArray converted = !typeMatches ? a.astype(dtype, copy: true, order: castOrder) : a.copy(order);
            return explicitZeroDim ? converted.MarkExplicitZeroDimArray() : converted;
        }

        /// <summary>
        ///     A 0-d answer raised to one dimension (<c>ndmin=1</c>): the <c>(1,)</c> view of it.
        /// </summary>
        /// <param name="a">The operand of the function that answers, never disposed.</param>
        /// <param name="result">The 0-d answer: <paramref name="a"/> itself, or an array the function made.</param>
        /// <returns>The view. It holds the buffer alone when <paramref name="result"/> was made for this answer: that array is
        ///     released here, or disposing the view would not free the buffer.</returns>
        private static NDArray RaiseZeroDim(NDArray a, NDArray result)
        {
            var raised = result.reshape(1);
            if (!ReferenceEquals(result, a))
                result.Dispose();
            return raised;
        }

        /// <summary>
        ///     NumPy's <c>array_ascontiguousarray</c> (<c>multiarraymodule.c</c>) for an array operand, the body of
        ///     <see cref="np.ascontiguousarray(NDArray, DType)"/> once its class boundaries and null check ran:
        ///     <c>_array_fromobject_generic(op, dtype, copy-if-needed, NPY_CORDER, ndmin=1)</c>, the array itself
        ///     when it already is C-contiguous in the requested dtype, else a C-ordered copy or cast, and a 0-d result
        ///     raised to one dimension.
        /// </summary>
        /// <param name="a">The operand (not null).</param>
        /// <param name="dtype">The requested dtype, or null to keep the operand's.</param>
        /// <returns><paramref name="a"/> itself, a view of it (an equal but distinct descriptor, or the (1,) view of a
        ///     0-d array), or a new C-contiguous array: the caller must not dispose the result unless it is not
        ///     <paramref name="a"/> (<c>ReferenceEquals</c>), and a view keeps <paramref name="a"/>'s buffer
        ///     alive.</returns>
        /// <exception cref="OverflowError">A C# literal's 0-d array out of an integer <paramref name="dtype"/>'s
        ///     range (<see cref="asarray"/>'s Python-scalar packing).</exception>
        /// <exception cref="ValueError">A NaN literal into an integer dtype.</exception>
        /// <exception cref="TypeError">A complex literal into a real dtype.</exception>
        /// <remarks>It sees plain arrays only: the woven public function hands it the plain view of a subclass operand
        ///     and answers for the class itself (NDSubclass).</remarks>
        [AsArray]
        internal static NDArray ascontiguousarray(NDArray a, DType dtype)
        {
            var result = asarray(a, dtype, 'C', null);
            // NumPy guarantees ndim >= 1: a 0-D input becomes a length-one VIEW sharing the
            // scalar's storage (shape (1,), owndata=false), even when no dtype/layout copy is needed.
            return result.ndim == 0 ? RaiseZeroDim(a, result) : result;
        }

        /// <summary>
        ///     NumPy's <c>array_asfortranarray</c> (<c>multiarraymodule.c</c>) for an array operand, the body of
        ///     <see cref="np.asfortranarray(NDArray, DType)"/> once its null check ran:
        ///     <c>_array_fromobject_generic(op, dtype, copy-if-needed, NPY_FORTRANORDER, subok=False, ndmin=1)</c>, the array
        ///     itself when it already is F-contiguous in the requested dtype, else an F-ordered copy or cast, and a 0-d result
        ///     raised to one dimension.
        /// </summary>
        /// <param name="a">The operand (not null).</param>
        /// <param name="dtype">The requested dtype, or null to keep the operand's.</param>
        /// <returns><paramref name="a"/> itself, a view of it (an equal but distinct descriptor, or the (1,) view of a
        ///     0-d array), or a new F-contiguous array: the caller must not dispose the result unless it is not
        ///     <paramref name="a"/> (<c>ReferenceEquals</c>), and a view keeps <paramref name="a"/>'s buffer
        ///     alive.</returns>
        /// <exception cref="OverflowError">A C# literal's 0-d array out of an integer <paramref name="dtype"/>'s
        ///     range (<see cref="asarray"/>'s Python-scalar packing).</exception>
        /// <exception cref="ValueError">A NaN literal into an integer dtype.</exception>
        /// <exception cref="TypeError">A complex literal into a real dtype.</exception>
        /// <remarks>The computation of the public function, so its <c>[AsArray]</c> declaration covers the 0-d reshape too:
        ///     NumPy's subok=False drops an array subclass (a matrix operand gives a plain array, never the matrix
        ///     itself).</remarks>
        [AsArray]
        internal static NDArray asfortranarray(NDArray a, DType dtype)
        {
            var result = asarray(a, dtype, 'F', null);
            // Same ndim>=1 contract as ascontiguousarray. A 0-D scalar is both C/F contiguous,
            // so NumPy returns a length-one view rather than materializing it.
            return result.ndim == 0 ? RaiseZeroDim(a, result) : result;
        }

        /// <summary>
        ///     NumPy's <c>_array_fromobject_generic</c> for a C# ARRAY operand, the body of
        ///     <see cref="np.array(Array, DType, int, bool, char)"/> once its null check ran: text values (or a string dtype
        ///     over an object or bytes array, or None among an object array's values under a dtype) take the text array
        ///     builder (the class and width discovered, every element stored by its setitem); any other object array is a
        ///     Python list (<see cref="ArrayFromPythonList"/>: NumPy's coercion of a sequence); a string dtype over a typed
        ///     numeric array casts the numbers to text (NumPy's <c>PyArray_AdaptDescriptorToArray</c>); any other array gives
        ///     its shape and element type, is flattened and converted to the requested dtype, laid out in C order (or F on
        ///     request) and raised to <paramref name="ndmin"/> dimensions.
        /// </summary>
        /// <param name="array">The C# array (any rank, rectangular or jagged); not null.</param>
        /// <param name="dtype">The requested dtype, or null to discover it.</param>
        /// <param name="ndmin">The minimum number of dimensions: leading ones are prepended.</param>
        /// <param name="copy">False lets a rank-1 array of the requested element type be wrapped instead of copied.</param>
        /// <param name="order">The memory layout: <c>'C'</c>, <c>'F'</c>, or <c>'A'</c> / <c>'K'</c>.</param>
        /// <returns>A new array (a view of one when <paramref name="ndmin"/> prepends axes to a text result, as NumPy's).</returns>
        /// <exception cref="ValueError">A ragged jagged array or object list (NumPy's inhomogeneous-shape text), or a value
        ///     the requested dtype's setitem refuses.</exception>
        /// <exception cref="UnicodeEncodeError">Non-ASCII text into <c>S</c>.</exception>
        /// <exception cref="OverflowError">A Python int (a C# integer in an object list) outside the requested integer
        ///     dtype.</exception>
        /// <exception cref="TypeError">A value of an object list the requested dtype cannot convert (None into an
        ///     integer dtype, a complex number into a real one).</exception>
        /// <exception cref="NotSupportedException">An element type NumSharp has no dtype for, or None (or a Python int past
        ///     64 bits) in an object list without a dtype: NumPy's object array.</exception>
        /// <exception cref="InvalidCastException">An element that does not convert to <paramref name="dtype"/>.</exception>
        internal static NDArray array(Array array, DType dtype, int ndmin, bool copy, char order)
        {
            // PyArray_OrderConverter runs while NumPy parses the arguments: an invalid order raises before any element is
            // converted (a value the dtype refuses would otherwise be reported first).
            OrderResolver.ResolveBufferOrder(order);
            SubarrayDTypeLayout.RequireElementDescriptor(dtype);
            // Text values (string elements, an object array holding text, or a string dtype over object / byte[][] data)
            // build a fixed-width S/U array: NumPy's discovery of the class and the longest value, then setitem per element.
            if (Backends.UnmanagedStorage.IsTextInput(array, dtype))
                return Backends.UnmanagedStorage.FromManagedText(array, dtype, ndmin, order);
            // A C# object array (object[], a jagged object[][], an object grid) is NumPy's Python list in the boundary map:
            // the coercion of a sequence discovers its shape and dtype (a C# int is a Python int: int64), or stores every item
            // through the requested descriptor (NumPy's PyArray_Pack: 300 into int8 raises).
            if (HoldsPythonObjects(array))
                return ArrayFromPythonList(array, dtype, ndmin, order);
            Type arrType = array.ResolveElementType();
            // Typed arrays use the ndarray cast when the descriptor controls the conversion.
            bool temporalCast = dtype is not null && (dtype.Meta is DatetimeDTypeMeta
                || arrType == typeof(DateTime64Value) || arrType == typeof(TimeDelta64Value));
            bool complex64Cast = dtype is not null && !dtype.Equals(arrType)
                && (arrType == typeof(Complex64) || dtype.typecode == NPTypeCode.Complex64);
            if (Backends.Strings.NDStringStorage.IsString(dtype) || temporalCast || complex64Cast)
            {
                using NDArray source = np.array(array, null, 0, copy: !(temporalCast || complex64Cast), order);
                if (temporalCast && dtype.Meta is DatetimeDTypeMeta && dtype.typecode == source.typecode)
                {
                    source.Storage.AdoptLaneSharingDescr(dtype);
                    NDArray raw = NDIter.CopyAs(dtype, source, 'K');
                    return RaiseArrayMinimumRank(raw, ndmin);
                }
                NDArray cast = source.astype(dtype, copy: true, order: 'K', casting: "unsafe");
                return RaiseArrayMinimumRank(cast, ndmin);
            }

            // A jagged array is NumPy's nested lists: its shape is NumPy's discovery, every child checked (a ragged one is
            // the inhomogeneous-shape ValueError; Shape.ExtractShape below reads only the first child at each level, which
            // cut a longer later row and mis-sized the flattened copy: parity QA-45). The dims end at the first empty
            // level, which describes an empty array of the element (or requested) dtype.
            if (array.GetType().GetElementType().IsArray)
            {
                long[] jaggedDims = DiscoverJaggedShape(array);
                if (jaggedDims.Length < array.ResolveRank())
                {
                    var empty = np.zeros(new Shape(jaggedDims, copy: false), dtype ?? (DType)arrType);
                    if (ndmin <= empty.ndim)
                        return empty;
                    var raisedEmpty = AtLeastNdView(empty, ndmin);
                    empty.Dispose();
                    return raisedEmpty;
                }
            }

            //handle dim expansion and extract shape
            Shape shape;
            var dims = array.ResolveRank();
            var missing = dims - ndmin;

            if (missing < 0)
            {
                shape = Arrays.Concat(Enumerable.Repeat(1, Math.Abs(missing)).ToArray(), Shape.ExtractShape(array));
            }
            else
            {
                shape = Shape.ExtractShape(array);
            }

            //flatten
            if (shape.NDim > 1)
            {
                array = Arrays.Flatten(array);
                copy = false;
            }

            if (dtype != null && !dtype.Equals(arrType))
            {
                array = ArrayConvert.To(array, (Type)dtype);
                copy = false;
            }

            // C-contiguous materialization from the managed array.
            var result = new NDArray(copy ? (Array)array.Clone() : array, shape, 'C');

            // Honor F-order request: relay out into F-contig layout.
            char physical = OrderResolver.Resolve(order, result.Shape);
            if (physical == 'F' && result.Shape.NDim > 1 && !result.Shape.IsFContiguous)
                result = result.copy('F');
            return result;
        }

        /// <summary>
        ///     Whether a C# array is NumPy's Python list in the boundary map: its innermost element type is
        ///     <see cref="object"/> (an <c>object[]</c>, a jagged <c>object[][]</c>, an <c>object[,]</c> grid of rows), so its
        ///     items are Python objects - C# numbers Python scalars, nested arrays and lists sequences, an
        ///     <see cref="NDArray"/> or a typed C# array an ndarray - or <see cref="NDArray"/> (an <c>NDArray[]</c>, the C#
        ///     spelling of NumPy's list of arrays: <c>np.array([a, b])</c> stacks them, where the typed route refused the
        ///     element type, parity QA-45).
        /// </summary>
        /// <param name="array">The array; not null.</param>
        /// <returns>True for an array of objects or of NDArrays (any subclass) at its innermost level.</returns>
        private static bool HoldsPythonObjects(Array array)
        {
            var elementType = array.GetType().GetElementType();
            while (elementType is { IsArray: true })
                elementType = elementType.GetElementType();
            return elementType == typeof(object) || typeof(NDArray).IsAssignableFrom(elementType);
        }

        /// <summary>
        ///     NumPy's <c>PyArray_FromAny</c> of a Python list (a C# object array, <see cref="HoldsPythonObjects"/>) whose items
        ///     hold no text: the coercion of a sequence (<see cref="UnmanagedStorage.FromSequence(object, DType)"/>) discovers
        ///     the shape and, without a request, the dtype NumPy discovers (a C# int is a Python int, int64; a C# float or
        ///     double a Python float, float64; promoted strongly), or stores every item through the requested descriptor's
        ///     setitem. Then the requested layout and the minimum rank.
        /// </summary>
        /// <param name="array">The object array; its text items, if any, were routed to the text builder before.</param>
        /// <param name="dtype">The requested dtype (not a text class), or null to discover it.</param>
        /// <param name="ndmin">The minimum number of dimensions: leading ones are prepended as a VIEW of the built array (the
        ///     built array's own reference goes, as NumPy's result does not own its data then).</param>
        /// <param name="order">The memory layout: <c>'F'</c> lays a result of two or more dimensions out column-major (a copy
        ///     of the C-ordered fill); any other is C (the result is fresh).</param>
        /// <returns>The new array.</returns>
        /// <exception cref="ValueError">A ragged list (NumPy's inhomogeneous-shape text), or a value the requested dtype's
        ///     setitem refuses.</exception>
        /// <exception cref="OverflowError">A Python int outside the requested integer dtype.</exception>
        /// <exception cref="TypeError">A value the requested dtype cannot convert.</exception>
        /// <exception cref="NotSupportedException">None or a Python int past 64 bits without a request (NumPy's object
        ///     array), or a value of no NumPy type.</exception>
        private static NDArray ArrayFromPythonList(Array array, DType dtype, int ndmin, char order)
        {
            var built = array.Rank > 1 && array.Length == 0
                ? EmptyObjectGrid(array, dtype)
                : Backends.UnmanagedStorage.FromSequence(array, dtype);
            if (built.ndim > 1 && OrderResolver.Resolve(order, built.Shape) == 'F')
            {
                var f = built.copy('F');
                built.Dispose();
                built = f;
            }
            if (ndmin <= built.ndim)
                return built;
            // NumPy builds the array at its discovered rank and prepends the ones as a view of it.
            var view = AtLeastNdView(built, ndmin);
            built.Dispose();
            return view;
        }

        /// <summary>
        ///     An EMPTY rectangular object grid (<c>object[0, 3]</c>, <c>object[2, 0, 4]</c>): an empty array of the grid's
        ///     own dimensions. NumPy cannot spell it - its nested lists end the dimensions at the first empty level
        ///     (<c>[]</c> is <c>(0,)</c>) -, and a C# grid states every dimension, as a typed grid's array keeps them
        ///     (<c>new int[0, 3]</c> is <c>(0, 3)</c>), so the grid's are kept instead of the list reading's.
        /// </summary>
        /// <param name="grid">The rectangular object array (rank 2 or more, no elements).</param>
        /// <param name="dtype">The requested dtype, or null for NumPy's float64 default of an empty list.</param>
        /// <returns>A new empty array of the grid's dimensions.</returns>
        private static NDArray EmptyObjectGrid(Array grid, DType dtype)
        {
            var dims = new long[grid.Rank];
            for (int d = 0; d < dims.Length; d++)
                dims[d] = grid.GetLength(d);
            return np.zeros(new Shape(dims, copy: false), dtype ?? NumSharp.DType.Double);
        }

        /// <summary>
        ///     <c>np.asanyarray</c> of an array subclass operand: NumPy's <c>PyArray_FromArray</c> with <c>subok</c> - the
        ///     operand itself when its dtype and layout satisfy the request, otherwise the copy or cast created as the operand's
        ///     class (a matrix view through the finalize rule; a chararray after its string-data check).
        /// </summary>
        /// <param name="operand">The matrix or chararray (a subclass operand, <see cref="NDSubclass.IsOperand(NDArray)"/>).</param>
        /// <param name="dtype">The requested dtype, or null to keep the operand's.</param>
        /// <param name="order"><c>'C'</c>, <c>'F'</c>, <c>'A'</c> or <c>'K'</c>.</param>
        /// <param name="copy">NumPy's copy mode for the plain route (<see cref="asarray(NDArray, DType, char, bool?)"/>):
        ///     null copies only when needed, true always copies (the copy is then created as the operand's class).</param>
        /// <returns><paramref name="operand"/> itself, or a new array of its class.</returns>
        /// <exception cref="ValueError">A chararray converted to a dtype that is not string data (<c>Can only create a
        ///     chararray from string data.</c>), or a matrix result with more than two axes longer than 1.</exception>
        /// <exception cref="OverflowError">A C# literal's 0-d array out of an integer <paramref name="dtype"/>'s range
        ///     (<see cref="asarray"/>'s Python-scalar packing).</exception>
        /// <remarks>The conversion runs on the operand's plain view (the plain route answers every dtype and layout question
        ///     exactly as for a plain array); the scope reclaims that view and the hidden plain result, which the subclass
        ///     object keeps alive through its own counted reference when it is created from it.</remarks>
        private static NDArray AsAnyArrayOfSubclass(NDArray operand, DType dtype, char order, bool? copy = null)
        {
            NDScope scope = NDScope.Open();
            try
            {
                NDArray plain = NDSubclass.Plain(operand);
                // A conversion that needs nothing hands the plain view back: that is the caller's operand again.
                NDArray result = NDSubclass.Unalias(asarray(plain, dtype, order, copy), plain, operand);
                return scope.Returns(NDSubclass.NewSubtype(result, null, operand, keepRank: false, NewSubtypeZeroDim.Array));
            }
            finally
            {
                scope.Dispose();
            }
        }

        private static NDArray AsAnyArrayOfMemmap(NDMemmap operand, DType dtype, char order, bool? copy = null)
        {
            operand.ThrowIfDisposed();
            if (copy != true && (dtype is null || ReferenceEquals(dtype, operand.dtype)) && LayoutAlreadyOK(operand.Shape, order))
                return operand;

            using NDArray converted = asarray(operand, dtype, order, copy);
            UnmanagedStorage storage = converted.Storage;
            return ReferenceEquals(storage._baseStorage, operand.Storage._baseStorage ?? operand.Storage)
                ? operand.WrapView(storage)
                : new NDMemmap(storage, null);
        }

        /// <summary>
        ///     NumPy's copy modes of <c>_array_fromobject_generic</c> with <c>subok</c>, the body of
        ///     <see cref="np.asanyarray(in object, DType, char?, string, bool?)"/> once the order letter and the device were
        ///     checked: <c>copy=None</c> is <see cref="asanyarray(object, DType, char)"/>'s conversion, <c>copy=True</c> always
        ///     returns a new array (<c>PyArray_NewCopy</c> of an array operand, created as its class), and <c>copy=False</c>
        ///     returns the operand itself or raises NumPy's <c>npy_no_copy_err_msg</c>.
        /// </summary>
        /// <param name="a">The value: null is Python's None.</param>
        /// <param name="dtype">The requested dtype, or null to discover it.</param>
        /// <param name="order"><c>'C'</c>, <c>'F'</c>, <c>'A'</c> or <c>'K'</c> (already a valid letter).</param>
        /// <param name="copy">Null (if needed), true (always) or false (never).</param>
        /// <returns><paramref name="a"/> itself when it is an array that satisfies the request and <paramref name="copy"/> is
        ///     not true, else a new array (of a subclass operand's class).</returns>
        /// <exception cref="ValueError"><paramref name="copy"/> is false and a copy is needed: always for a non-array
        ///     <paramref name="a"/>, and for an array whose dtype or layout does not satisfy the request. Plus every refusal of
        ///     <see cref="asanyarray(object, DType, char)"/>.</exception>
        /// <exception cref="NotSupportedException">As <see cref="asanyarray(object, DType, char)"/>.</exception>
        /// <exception cref="TypeError">As <see cref="asanyarray(object, DType, char)"/>.</exception>
        /// <remarks>The refusal is NumPy's ValueError with its text verbatim (the <see cref="asarray(NDArray, DType, char, bool?)"/>
        ///     route raises the same text as an ArgumentException naming the parameter, its own older convention). A
        ///     conversion that allocated before the refusal releases its fresh result first.</remarks>
        [SubclassAware]
        internal static NDArray asanyarray(object a, DType dtype, char order, bool? copy)
        {
            // copy=None is NPY_COPY_IF_NEEDED: the conversion as it always was.
            if (copy is null)
                return asanyarray(a, dtype, order);

            if (a is not NDArray operand)
            {
                // PyArray_FromAny_int: a scalar or a (nested) sequence always becomes a NEW array, so NPY_COPY_NEVER refuses
                // it. NumPy refuses after discovering the shape and dtype; NumSharp's conversion discovers them together with
                // the items, so the refusal comes first (a ragged list reports it instead of its shape). NPY_COPY_ALWAYS is the
                // conversion itself.
                if (copy == false)
                    throw new ValueError(UnableToAvoidCopyText);
                return asanyarray(a, dtype, order);
            }

            if (copy == true && operand is NDMemmap mapped)
                return AsAnyArrayOfMemmap(mapped, dtype, order, copy: true);
            if (copy == true)
                // NPY_COPY_ALWAYS on an array: PyArray_NewCopy in the requested order, cast when the dtype differs; a subclass
                // operand's copy is created as its class (the subok fast path keeps the type).
                return NDSubclass.IsOperand(operand)
                    ? AsAnyArrayOfSubclass(operand, dtype, order, copy: true)
                    : asarray(operand, dtype, order, true);

            // NPY_COPY_NEVER on an array: the operand itself (or a view of it: an equivalent dtype relabels) when its dtype
            // and layout satisfy the request; a conversion that had to allocate is refused, its fresh result released first.
            NDArray result = asanyarray(a, dtype, order);
            if (ReferenceEquals(result, operand) || np.may_share_memory(result, operand))
                return result;
            result.Dispose();
            throw new ValueError(UnableToAvoidCopyText);
        }

        /// <summary>
        ///     NumPy's <c>_array_fromobject_generic</c> with <c>subok</c> for any C# value, the body of
        ///     <see cref="np.asanyarray(in object, DType, char?, string, bool?)"/> (through the copy modes) once the device
        ///     and the class boundaries were checked: the order first (NumPy parses it with the arguments), then Python's <c>None</c>, an array
        ///     (<see cref="np.asarray(NDArray, DType, char?, bool?, NDArray, string)"/>), an expression, which is evaluated
        ///     (<see cref="np.evaluate"/>), text arrays and sequences (the text
        ///     array builder), Python lists - object arrays and grids, tuples and any other enumerable of objects - through
        ///     the coercion of a sequence (<see cref="UnmanagedStorage.FromSequence(object, DType)"/>: a C# int is a Python
        ///     int, int64; with a dtype every item is stored by its setitem), typed C# arrays, a str, typed sequences,
        ///     scalars and <c>Memory&lt;T&gt;</c>; then the dtype request and the memory layout.
        /// </summary>
        /// <param name="a">The value: null is Python's None.</param>
        /// <param name="dtype">The requested dtype, or null to discover it.</param>
        /// <param name="order"><c>'C'</c>, <c>'F'</c>, <c>'A'</c> or <c>'K'</c>.</param>
        /// <returns>An array: the operand itself when it is an array that satisfies the request.</returns>
        /// <exception cref="ValueError">An invalid order (NumPy's <c>PyArray_OrderConverter</c> text), a ragged list, or a
        ///     value the requested dtype's setitem refuses.</exception>
        /// <exception cref="NotSupportedException">None without a dtype, None or a Python int past 64 bits in a list without
        ///     a dtype (NumPy's object array), or a value of a type this conversion does not read.</exception>
        /// <exception cref="TypeError">None into an integer (or decimal) dtype, or a list item the requested dtype cannot
        ///     convert.</exception>
        /// <exception cref="OverflowError">A Python int in a list outside the requested integer dtype.</exception>
        /// <remarks>The subclass's own conversion code (<see cref="SubclassAwareAttribute"/>): an array subclass operand
        ///     (<see cref="NDMatrix"/>, <see cref="NDCharArray"/>) passes through as its class - itself when nothing needs
        ///     converting, else the conversion created as the class (<see cref="AsAnyArrayOfSubclass"/>) - so a public
        ///     function that computes with this receives the caller's objects, never plain views.</remarks>
        [SubclassAware]
        internal static NDArray asanyarray(object a, DType dtype, char order)
        {
            // PyArray_OrderConverter runs while NumPy parses the arguments: an invalid order raises before the operand is
            // converted (a value the dtype refuses, None without a dtype, would otherwise be reported first).
            OrderResolver.ResolveBufferOrder(order);
            NDArray ret;
            switch (a) {
                case null:
                    // Python's None: np.array(None, dtype) packs it with the dtype's setitem; without a dtype NumPy's
                    // discovery gives the object dtype.
                    if (dtype is null)
                        throw NDArray.NoneWithoutDtype("np.asanyarray");
                    return NDArray.NoneForStore(dtype);
                case NDArray nd when NDSubclass.IsOperand(nd):
                    // subok=True keeps the subclass, where np.asarray (the plain route below) would strip it.
                    return AsAnyArrayOfSubclass(nd, dtype, order);
                case NDMemmap mapped:
                    return AsAnyArrayOfMemmap(mapped, dtype, order);
                case NDArray nd:
                    return np.asarray(nd, dtype, order);
                case Backends.Iteration.NDExpr expression:
                    // An expression converts by its value, as an object with an __array__ method does: whatever takes an array
                    // or a number as an object (np.add((object)x, ...), a masked array's operator) computes it first.
                    ret = np.evaluate(expression);
                    break;
                case Array textArr when Backends.UnmanagedStorage.IsTextInput(textArr, dtype):
                    // Text (string[], an object[] holding str/bytes, or any array under a string dtype): NumPy's
                    // np.asanyarray of a list of str — a fixed-width string array.
                    ret = Backends.UnmanagedStorage.FromManagedText(textArr, dtype, 0, 'C');
                    break;
                case IEnumerable<string> texts:
                    ret = Backends.UnmanagedStorage.FromManagedText(texts.ToArray(), dtype, 0, 'C');
                    break;
                case object[] objArr:
                    // object[] (and by covariance every array of references: a jagged object[][], NDArray[]) is NumPy's
                    // Python list: the coercion of a sequence, which stores through the request's setitem when there is one
                    // (np.asanyarray(list, dtype) is np.array(list, dtype, copy=False): 300 into int8 raises).
                    ret = Backends.UnmanagedStorage.FromSequence(objArr, dtype);
                    break;
                case Array grid when grid.Rank > 1 && grid.GetType().GetElementType() == typeof(object):
                    // A rectangular object array (object[,], object[,,]) is NumPy's nested list of its rows,
                    // np.asarray([[1, 2], [3, 4]]): the same coercion walks it row by row; an empty grid keeps its dims.
                    ret = grid.Length == 0 ? EmptyObjectGrid(grid, dtype) : Backends.UnmanagedStorage.FromSequence(grid, dtype);
                    break;
                case Array array:
                    ret = new NDArray(array);
                    break;
                case string str:
                    // Under the character dtype 'c' NumPy's discovery reads a str whose length is not 1 as a sequence of
                    // its characters (np.asanyarray('ab', dtype='c') is (2,) |S1); any other request converts the 0-d
                    // text array below.
                    ret = Backends.UnmanagedStorage.DiscoversStringsAsSequences(dtype)
                        ? Backends.UnmanagedStorage.FromLoneText(str, dtype)
                        : str; //implicit cast located in NDArray.Implicit.Array
                    break;

                case IEnumerable<bool> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<byte> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<sbyte> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<short> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<ushort> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<int> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<uint> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<long> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<ulong> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<char> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<Half> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<float> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<double> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<decimal> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<Complex64> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;
                case IEnumerable<Complex> e: ret = np.array(UnmanagedStorage.ToArrayFast(e)); break;

                default:
                    Type type = a.GetType();
                    //is it a scalar
                    if (type.IsPrimitive || a is decimal or Half or Complex64 or Complex)
                    {
                        // With a dtype, NumPy's PyArray_FromAny stores a PYTHON scalar (a C# bool, integer, float, double or
                        // Complex in the boundary map) with the dtype's setitem (PyArray_Pack): a Python int is range-checked
                        // (np.asanyarray(300, np.int8) raises OverflowError, where a cast wraps to 44) and an unsized text
                        // class takes the width of the value's str() (np.asanyarray(5, np.str_) is <U1). A NumPy scalar
                        // (Half, NumSharp's char and decimal) is CAST like a 0-d array by the dtype request below. Without a
                        // dtype, np.asanyarray(5) is an ndarray: a fresh WRITEABLE 0-d array, never the read-only scalar.
                        bool pythonScalar = a is bool or sbyte or byte or short or ushort or int or uint or long or ulong
                            or float or double or System.Numerics.Complex;
                        ret = dtype is not null && pythonScalar
                            ? Backends.UnmanagedStorage.FromAnyScalar(a, dtype)
                            : NDArray.WritableScalar(a);
                        break;
                    }

                    // Memory<T>/ReadOnlyMemory<T> do not implement IEnumerable<T>.
                    if (type.IsGenericType)
                    {
                        var genericDef = type.GetGenericTypeDefinition();
                        if (genericDef == typeof(Memory<>) || genericDef == typeof(ReadOnlyMemory<>))
                        {
                            ret = UnmanagedStorage.ConvertMemory(a, type);
                            if (ret is not null)
                                break;
                        }
                    }

                    if (a is ITuple || a is IEnumerable)
                    {
                        // A tuple, or any other enumerable (List<object>, ArrayList: the typed collections took their typed
                        // cases above), is NumPy's Python tuple / list: its items, text through the text builder as an
                        // object list's, everything else the coercion of a sequence (C# ints are Python ints: int64).
                        var items = Backends.UnmanagedStorage.SequenceItems(a);
                        ret = Backends.UnmanagedStorage.IsTextInput(items, dtype)
                            ? Backends.UnmanagedStorage.FromManagedText(items, dtype, 0, 'C')
                            : Backends.UnmanagedStorage.FromSequence(items, dtype);
                        break;
                    }

                    if (a is IEnumerator enumerator)
                    {
                        ret = UnmanagedStorage.ConvertEnumerator(enumerator);
                        if (ret is not null)
                            break;
                    }

                    throw new NotSupportedException($"Unable to resolve asanyarray for type {type.Name}");
            }

            if (dtype != null && !Backends.UnmanagedStorage.SatisfiesRequest(ret, dtype))
                ret = ret.astype(dtype);

            // Apply requested order (no-op for scalars / 1-D / already-matching layouts).
            char physical = OrderResolver.Resolve(order, ret.Shape);
            if (ret.Shape.NDim > 1 && ret.size > 1)
            {
                bool layoutMatches = physical == 'C' ? ret.Shape.IsContiguous : ret.Shape.IsFContiguous;
                if (!layoutMatches)
                    ret = ret.copy(physical);
            }
            return ret;
        }

        /// <summary>
        ///     <see cref="np.array{T}(T[], DType)"/>'s body: a new 1-D array holding a copy of <paramref name="data"/>, then the
        ///     dtype request NumPy's <c>_array_fromobject_generic</c> makes (<c>if dtype is not None and arr.dtype !=
        ///     dtype</c>): the array as built when no dtype or its own was requested, else its cast.
        /// </summary>
        /// <typeparam name="T">The element type, one of NumSharp's dtypes.</typeparam>
        /// <param name="data">The values; not null.</param>
        /// <param name="dtype">The requested dtype, or null.</param>
        /// <returns>The new array, or its cast to <paramref name="dtype"/>.</returns>
        /// <exception cref="NotSupportedException"><paramref name="dtype"/> has no cast from <typeparamref name="T"/>'s
        ///     dtype.</exception>
        /// <remarks>A cast disposes the temporary array built from <paramref name="data"/>.</remarks>
        internal static NDArray array<T>(T[] data, DType dtype) where T : unmanaged
        {
            NDArray arr = new(ArraySlice.FromArray(data, true), Shape.Vector(data.Length));
            if (dtype != null && dtype.GetTypeCode() != InfoOf<T>.NPTypeCode)
            {
                using (arr)
                    return arr.astype(dtype);
            }
            arr.Storage.AdoptLaneSharingDescr(dtype);
            return arr;
        }

        /// <summary>
        ///     <see cref="np.array{T}(T[,], DType)"/>'s body: a new 2-D array holding a copy of <paramref name="data"/>, then
        ///     the dtype request of <see cref="array{T}(T[], DType)"/>.
        /// </summary>
        /// <typeparam name="T">The element type, one of NumSharp's dtypes.</typeparam>
        /// <param name="data">The values; not null.</param>
        /// <param name="dtype">The requested dtype, or null.</param>
        /// <returns>The new array, or its cast to <paramref name="dtype"/>.</returns>
        /// <exception cref="NotSupportedException"><paramref name="dtype"/> has no cast from <typeparamref name="T"/>'s
        ///     dtype.</exception>
        /// <remarks>A cast disposes the temporary array built from <paramref name="data"/>.</remarks>
        internal static NDArray array<T>(T[,] data, DType dtype) where T : unmanaged
        {
            NDArray arr = new(ArraySlice.FromArray(data, true), new Shape(data.GetLength(0), data.GetLength(1)));
            if (dtype != null && dtype.GetTypeCode() != InfoOf<T>.NPTypeCode)
            {
                using (arr)
                    return arr.astype(dtype);
            }
            arr.Storage.AdoptLaneSharingDescr(dtype);
            return arr;
        }

        private static NDArray RaiseArrayMinimumRank(NDArray value, int ndmin)
        {
            if (ndmin <= value.ndim)
                return value;
            using (value)
                return AtLeastNdView(value, ndmin);
        }

        /// <summary>
        ///     NumPy's <c>ValueError</c> text (<c>npy_no_copy_err_msg</c>) for <c>copy=False</c> when the conversion has to
        ///     make a new array — a cast, a relayout, a C# literal's pack or <c>None</c>'s; NumSharp raises it as an
        ///     <see cref="ArgumentException"/> on the <c>copy</c> parameter.
        /// </summary>
        private const string UnableToAvoidCopyText =
            "Unable to avoid copy while creating an array as requested.\n" +
            "If using `np.array(obj, copy=False)` replace it with `np.asarray(obj)` " +
            "to allow a copy when needed (no behavior change in NumPy 1.x).\n" +
            "For more details, see " +
            "https://numpy.org/devdocs/numpy_2_0_migration_guide.html#adapting-to-changes-in-the-copy-keyword.";

        /// <summary>
        ///     Returns true when <paramref name="shape"/>'s memory layout already satisfies the requested
        ///     order ('C', 'F', 'A', 'K'). Mirrors NumPy's <c>STRIDING_OK</c> macro:
        ///     'A' and 'K' impose no layout constraint, so a copy is never forced for layout reasons.
        /// </summary>
        /// <param name="shape">The array's shape (its layout flags are read).</param>
        /// <param name="order">The requested order, either case.</param>
        /// <returns>True when no copy is needed for the layout.</returns>
        /// <exception cref="ValueError">An order other than C, F, A or K (NumPy's <c>PyArray_OrderConverter</c>
        ///     text).</exception>
        private static bool LayoutAlreadyOK(Shape shape, char order)
        {
            switch (order)
            {
                case 'C':
                case 'c':
                    return shape.IsContiguous;
                case 'F':
                case 'f':
                    return shape.IsFContiguous;
                case 'A':
                case 'a':
                case 'K':
                case 'k':
                    return true;
                default:
                    // NumPy's PyArray_OrderConverter text, verbatim.
                    throw new ValueError($"order must be one of 'C', 'F', 'A', or 'K' (got '{order}')");
            }
        }

        // ----------------------------------------------------------------------------------------------------------------
        // np.where(condition, x, y): NumPy's PyArray_Where (multiarraymodule.c). Appended by P3's batch 7; its facades are
        // APIs/np.where.cs. The kernel namespace is named in full: this file does not import it.
        // ----------------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     NumPy's <c>PyArray_Where</c> (<c>multiarraymodule.c</c>), the body of <c>np.where(condition, x, y)</c>: the
        ///     elements of <paramref name="x"/> where <paramref name="condition"/> is true and of <paramref name="y"/> elsewhere,
        ///     the three broadcast together, in <c>result_type(x, y)</c> (NEP 50: a weak Python scalar adopts the other
        ///     operand's dtype, a 0-d array is strong, two weak literals give the default dtype - <c>np.where(c, 7, 7)</c> is
        ///     int64). Fixed-width text selects on unit views (<c>NDStringArrays.Where</c>), whose result dtype is the
        ///     wider descriptor; the numbers take the IL kernels (a scalar operand hoisted once, contiguous operands in one
        ///     SIMD pass) or a four-operand NDIter pass.
        /// </summary>
        /// <param name="condition">The selector; a non-bool array is read by its truth (NumPy's cast to bool: 0 and 0.0
        ///     are false, NaN and the infinities true).</param>
        /// <param name="x">The values where <paramref name="condition"/> is true, an array (a weak 0-d array for a Python
        ///     scalar: the facades convert C# values with <see cref="FromPythonOperand"/>).</param>
        /// <param name="y">The values where <paramref name="condition"/> is false.</param>
        /// <returns>A new array of the broadcast shape in NumPy's iterator layout: the K order of (condition, x, y), so a
        ///     permuted operand set keeps its memory order, an all-F set gives F, and a C operand or an ambiguous vote gives
        ///     C (parity QA-36).</returns>
        /// <exception cref="IncorrectShapeException">The three operands do not broadcast together: NumPy's iterator text,
        ///     "operands could not be broadcast together with shapes (3,4) (7,) (3,4) " (see BroadcastWhereOperands).
        ///     Raised after the dtype check, as in NumPy.</exception>
        /// <exception cref="TypeError">x and y have no common dtype (StringDType beside a number, a Python number beside
        ///     fixed-width text: NumPy's DTypePromotionError), raised before any shape error.</exception>
        /// <exception cref="OverflowException">A Python-literal x or y (a C# number literal) does not fit the common dtype:
        ///     NumPy 2.5's setitem text, "Python integer 300 out of bounds for int8" (past the C long, "Python int too large
        ///     to convert to C long") — raised after the dtype check and before any shape error. NumPy 2.4 truncated the
        ///     value instead.</exception>
        /// <remarks>The array object's member (the np-layer dtype plan's D1: np.where(cond, x, y) selects by the caller's
        ///     mask, plan section 1); np.where's single-argument form is np.nonzero, the engine's. The engine's own np.where
        ///     calls (the NaN replacement of the nan reductions and scans, StringDType's cell selection) call this member.
        ///     The scope reclaims the broadcast views, the bool and dtype conversions and the scalar promotions; only the
        ///     result is yielded.</remarks>
        [NDScoped]
        internal static NDArray where(NDArray condition, NDArray x, NDArray y)
        {
            // Boundary scope: reclaims the broadcast_arrays wrappers, the bool/dtype astype
            // conversions and the scalar-promotion temps at exit; only `result` is yielded.

            // NumPy's PyArray_Where, in its order: the common dtype of x and y first - PyArray_ResultType under NEP 50,
            // where a C# number literal is a WEAK Python scalar (Nep50Operand) and every array, a 0-d one included, is
            // strong - so a DTypePromotionError (StringDType beside a number) comes before any shape error; then the
            // iterator's broadcast of (condition, x, y), refused with NpyIter's text. One dtype on both sides needs no
            // lookup unless both are weak literals, whose common dtype is the default one (np.where(c, 7, 7) is int64).
            bool text = x.typecode == NPTypeCode.String || y.typecode == NPTypeCode.String;
            DType descr = text || x.GetTypeCode != y.GetTypeCode || (x.WasPythonLiteral && y.WasPythonLiteral)
                ? DTypePromotion.ResultType(x.Nep50Operand, y.Nep50Operand)
                : null;
            // NumPy 2.5 (gh-30803): a Python-literal x / y is re-made in the common dtype by that dtype's setitem
            // (npy_update_operand_for_scalar), x first, before the iterator sees any shape — so an int that does not fit
            // raises OverflowError ("Python integer 300 out of bounds for int8") where NumPy 2.4 truncated it with a cast.
            // A literal already in the common dtype is exact there (PackForStore returns it as it is).
            if (!text)
            {
                NPTypeCode common = descr is null ? x.GetTypeCode : descr.GetTypeCode();
                if (x.WasPythonLiteral)
                    x = PackForStore(x, common, pyArrayPackRoute: false);
                if (y.WasPythonLiteral)
                    y = PackForStore(y, common, pyArrayPackRoute: false);
            }
            long[] dims = BroadcastWhereOperands(condition, x, y);

            // Fixed-width strings: the result dtype is a DESCRIPTOR (result_type(x, y): the wider width) and the
            // selection runs on unit views (NDStringArrays.Where). The broadcast is validated first, as NumPy's iterator
            // does, and NumPy's result layout comes from the broadcast operands.
            if (text)
                return Backends.Strings.NDStringArrays.Where(condition, x, y, dims).MarkExplicitZeroDimArray();

            // Detect "originally scalar" on the user-supplied operands BEFORE broadcasting
            // expands them into stride-0 views. The scalar fast path below dispatches
            // specialised IL kernels that hoist the scalar into Vector.Create<T>(value) once
            // outside the loop — avoiding the per-element broadcast view dereference that the
            // NDIter expression kernel would otherwise perform.
            bool xIsScalar = x.size == 1;
            bool yIsScalar = y.size == 1;

            // Skip broadcast_arrays (which allocates 3 NDArrays + helper arrays) when all three
            // already share a shape — the frequent case of np.where(mask, arr, other_arr).
            NDArray cond, xArr, yArr;
            if (condition.Shape == x.Shape && x.Shape == y.Shape)
            {
                cond = condition;
                xArr = x;
                yArr = y;
            }
            else
            {
                var broadcasted = np.broadcast_arrays(condition, x, y);
                cond = broadcasted[0];
                xArr = broadcasted[1];
                yArr = broadcasted[2];
            }

            // Resolve output layout before dtype casts. Casts of broadcasted scalars can
            // materialize C-contiguous temporaries, but NumPy's iterator ignores those for
            // output-order selection. NumPy's PyArray_Where allocates through a KEEPORDER NpyIter over
            // (condition, x, y) as given (the casts are its buffering, which does not vote), so the result takes
            // npyiter_find_best_axis_ordering's layout of those three (parity QA-36: a permuted operand set keeps its
            // memory order). The operands as given, not the broadcast views: an absent axis abstains either way, and
            // a stride-0 axis abstains in NpyIter exactly as it does here.
            Shape resultLayout = Backends.DefaultEngine.TryKOrderPlan(dims, new[] { condition.Shape, x.Shape, y.Shape },
                out var kLayout, out _)
                ? kLayout
                : new Shape(dims, copy: false);

            // Coerce the condition to boolean using NumPy's truthiness rules
            // (0/0.0 → False, everything else including NaN/±Inf → True). The
            // iterator-driven expression kernel requires a bool condition dtype.
            if (cond.GetTypeCode != NPTypeCode.Boolean)
                cond = cond.astype(NPTypeCode.Boolean, copy: false);

            // The result_type resolved above (NEP 50's; a 0-d array is strong, np.where(c, np.array(2), int8) is int64),
            // or x's dtype when x and y agree and at most one of them is a weak literal (it adopts the other's dtype).
            var outType = descr is null ? x.GetTypeCode : descr.GetTypeCode();

            if (xArr.GetTypeCode != outType)
                xArr = xArr.astype(outType, copy: false);
            if (yArr.GetTypeCode != outType)
                yArr = yArr.astype(outType, copy: false);

            // The K layout resolved above (dense, offset 0; C unless an operand moved the vote). The kernel fast paths
            // below run only for C-contiguous operands, whose vote is C by construction, so they always write a C
            // result linearly; every other layout is written by WhereImpl's iterator, which walks the result's own
            // strides. Allocated straight from the layout: np.empty lays a new array out from the dimensions and its
            // order letter alone (NumPy's np.empty(shape)), which would drop the K layout's F / permuted strides.
            var result = new NDArray(outType, resultLayout, false).MarkExplicitZeroDimArray();

            // Handle empty arrays - nothing to iterate
            if (result.size == 0)
                return result;

            // -----------------------------------------------------------------
            // Scalar-broadcast IL fast path
            // -----------------------------------------------------------------
            // When x or y was a Python literal / 0-d / size-1 array, broadcast_arrays expanded
            // it into a stride-0 view that fails the IsContiguous gate below. Instead of
            // materializing that view into a full contig copy (NDIter's behaviour) we read
            // the single value, cast it to outType, and dispatch a kernel that broadcasts via
            // V<T>.Create(value) once outside the SIMD loop.
            //
            // The non-scalar operand must be contig (its shape already matches the result
            // because of the broadcast above). Two scalars + contig cond is also covered.
            if (Backends.Kernels.DirectILKernelGenerator.Enabled &&
                cond.typecode == NPTypeCode.Boolean &&
                cond.Shape.IsContiguous &&
                (xIsScalar || yIsScalar))
            {
                // Promote scalars to outType once (cheap — these are 1-element NDArrays).
                // For each, use the ORIGINAL operand (x/y) so we don't rely on the broadcast
                // view; the cast yields a fresh 1-element NDArray of outType.
                NDArray xScalarSrc = xIsScalar
                    ? (x.GetTypeCode != outType ? x.astype(outType) : x)
                    : null;
                NDArray yScalarSrc = yIsScalar
                    ? (y.GetTypeCode != outType ? y.astype(outType) : y)
                    : null;

                if (xIsScalar && yIsScalar)
                {
                    WhereScalarXYDispatch(cond, xScalarSrc, yScalarSrc, result, outType);
                    return result;
                }
                if (xIsScalar && yArr.Shape.IsContiguous)
                {
                    WhereScalarXDispatch(cond, xScalarSrc, yArr, result, outType);
                    return result;
                }
                if (yIsScalar && xArr.Shape.IsContiguous)
                {
                    WhereScalarYDispatch(cond, xArr, yScalarSrc, result, outType);
                    return result;
                }
            }

            // IL Kernel fast path: all arrays contiguous, bool condition, SIMD enabled
            // Broadcasted arrays (stride=0) are NOT contiguous, so they use iterator path.
            bool canUseKernel = Backends.Kernels.DirectILKernelGenerator.Enabled &&
                                cond.typecode == NPTypeCode.Boolean &&
                                cond.Shape.IsContiguous &&
                                xArr.Shape.IsContiguous &&
                                yArr.Shape.IsContiguous;

            if (canUseKernel)
            {
                WhereKernelDispatch(cond, xArr, yArr, result, outType);
                return result;
            }

            // Iterator fallback for non-contiguous/broadcasted arrays.
            WhereImpl(cond, xArr, yArr, result);

            return result;
        }

        /// <summary>
        ///     The broadcast shape of <see cref="where"/>'s three operands, refused with the text of NumPy's iterator
        ///     (<c>PyArray_Where</c> broadcasts condition, x and y in one <c>NpyIter_MultiNew</c>, whose error names every
        ///     operand's shape, a trailing space included), where np.broadcast_arrays' own text would name none.
        /// </summary>
        /// <param name="condition">The condition, as given.</param>
        /// <param name="x">The true values, as converted (a C# literal's 0-d array).</param>
        /// <param name="y">The false values, as converted.</param>
        /// <returns>A new array of the broadcast dimensions.</returns>
        /// <exception cref="IncorrectShapeException">The shapes do not broadcast: "operands could not be broadcast together
        ///     with shapes (3,4) (7,) (3,4) " (NumPy's ValueError text, under the house type of every broadcast check).</exception>
        private static long[] BroadcastWhereOperands(NDArray condition, NDArray x, NDArray y)
        {
            try
            {
                return Shape.ResolveReturnShape(condition.Shape, x.Shape, y.Shape).dimensions;
            }
            catch (IncorrectShapeException e)
            {
                throw new IncorrectShapeException(
                    $"operands could not be broadcast together with shapes {condition.Shape.ToPythonTuple()} " +
                    $"{x.Shape.ToPythonTuple()} {y.Shape.ToPythonTuple()} ", e);
            }
        }

        /// <summary>
        ///     The general route of <see cref="where"/>: a four-operand NDIter (condition, x, y, result) driving the per-chunk
        ///     where kernel, for broadcast or non-contiguous operands.
        /// </summary>
        /// <param name="cond">The bool condition, broadcast to the result's shape.</param>
        /// <param name="x">The true values, broadcast, in the result's dtype.</param>
        /// <param name="y">The false values, broadcast, in the result's dtype.</param>
        /// <param name="result">The fresh result, written in place.</param>
        private static unsafe void WhereImpl(NDArray cond, NDArray x, NDArray y, NDArray result)
        {
            // Drive cond + x + y + result in lockstep via a 4-operand NDIter and a
            // dedicated per-chunk multi-operand kernel (Backends.Kernels.ILKernelGenerator.Where).
            // KEEPORDER traversal, NumPy's PyArray_Where order: the selection is elementwise into a fresh result, so
            // the visiting order cannot change an element, and walking memory order lets operands that share a
            // permuted K layout (the result included, parity QA-36) coalesce into one contiguous run instead of one
            // run per innermost logical row; WRITEONLY on the output. Operands already share dtypes by here (cond is
            // Boolean, x/y/result are the resolved output dtype), so no casting/buffering occurs.
            //
            // The kernel SIMD-selects (Vector.ConditionalSelect over an expanded
            // bool mask) whenever the inner loop is contiguous for all four operands
            // — e.g. a row-mask broadcast over a matrix — and scalar-walks per byte
            // stride otherwise. Both beat the previous NDExpr.Where path, which was
            // scalar-only AND cast cond to the output dtype on every element.
            var dtype = result.GetTypeCode;
            using var iter = NDIterRef.MultiNew(
                4, new[] { cond, x, y, result },
                NDIterGlobalFlags.EXTERNAL_LOOP,
                NPY_ORDER.NPY_KEEPORDER,
                NPY_CASTING.NPY_SAFE_CASTING,
                new[]
                {
                    NDIterPerOpFlags.READONLY,
                    NDIterPerOpFlags.READONLY,
                    NDIterPerOpFlags.READONLY,
                    NDIterPerOpFlags.WRITEONLY,
                });

            // A column beside rows of a few elements, a row over and over: handed over as long runs (NDIter.Execution.Runs.cs).
            iter.ForEachRun(Backends.Kernels.ILKernelGenerator.GetWhereInnerLoop(dtype));
        }

        /// <summary>
        /// IL Kernel dispatch for contiguous arrays.
        /// Uses IL-generated kernels with SIMD optimization.
        /// </summary>
        /// <param name="cond">The contiguous bool condition.</param>
        /// <param name="x">The contiguous true values, in the result's dtype.</param>
        /// <param name="y">The contiguous false values, in the result's dtype.</param>
        /// <param name="result">The fresh result.</param>
        /// <param name="outType">The result's storage lane.</param>
        private static unsafe void WhereKernelDispatch(NDArray cond, NDArray x, NDArray y, NDArray result, NPTypeCode outType)
        {
            var count = result.size;
            NpFunc.Invoke(outType, WhereKernelExecute<int>, FirstElement(cond), FirstElement(x), FirstElement(y),
                FirstElement(result), count);
        }

        /// <summary>
        ///     The address of an operand's first element: its storage's base address plus <see cref="Shape.offset"/>
        ///     elements. A contiguous view built with an explicit offset (a storage alias, <c>np.ndarray(buffer, offset=...)</c>)
        ///     keeps the offset in its shape, where a basic slice folds it into a narrowed storage, so the bare storage
        ///     address is the first element only for the latter: the kernels below read the base's first elements otherwise.
        /// </summary>
        /// <param name="a">A contiguous operand (or a one-element scalar source).</param>
        /// <returns>The first element's address.</returns>
        private static unsafe nint FirstElement(NDArray a) => (nint)((byte*)a.Address + a.Shape.offset * a.dtypesize);

        /// <summary>The typed body of <see cref="WhereKernelDispatch"/>: the contiguous IL where kernel of <typeparamref name="T"/>.</summary>
        /// <typeparam name="T">The element type of x, y and the result.</typeparam>
        /// <param name="condPtr">The bool condition's first element.</param>
        /// <param name="xAddr">x's first element.</param>
        /// <param name="yAddr">y's first element.</param>
        /// <param name="resultAddr">The result's first element.</param>
        /// <param name="count">The element count.</param>
        private static unsafe void WhereKernelExecute<T>(nint condPtr, nint xAddr, nint yAddr, nint resultAddr, long count) where T : unmanaged
            => Backends.Kernels.DirectILKernelGenerator.WhereExecute((bool*)condPtr, (T*)xAddr, (T*)yAddr, (T*)resultAddr, count);

        // -----------------------------------------------------------------
        // Scalar-broadcast dispatch
        // -----------------------------------------------------------------
        // Reads the scalar value from the 1-element NDArray (already promoted to outType)
        // and invokes the appropriate IL kernel. Returns true on success; false if no IL
        // kernel was available (caller falls back to the NDIter path).

        /// <summary>The scalar-x route of <see cref="where"/>: x hoisted once into the IL kernel, or broadcast for the NDIter
        ///     route when the dtype has no kernel.</summary>
        /// <param name="cond">The contiguous bool condition.</param>
        /// <param name="xScalar">x's one element, in the result's dtype.</param>
        /// <param name="y">The contiguous false values.</param>
        /// <param name="result">The fresh result.</param>
        /// <param name="outType">The result's storage lane.</param>
        private static unsafe void WhereScalarXDispatch(NDArray cond, NDArray xScalar, NDArray y, NDArray result, NPTypeCode outType)
        {
            // Attempt the IL kernel; if it returns false (no SIMD / unsupported dtype),
            // materialize the scalar to a broadcast view of cond's shape and fall back
            // to the existing NDIter expression path.
            bool ok = NpFunc.Invoke(outType, TryWhereScalarXExecute<int>,
                FirstElement(cond), FirstElement(xScalar), FirstElement(y), FirstElement(result), result.size);
            if (ok) return;

            var xBroadcast = np.broadcast_to(xScalar, cond.Shape);
            WhereImpl(cond, xBroadcast, y, result);
        }

        /// <summary>The scalar-y route of <see cref="where"/> (see <see cref="WhereScalarXDispatch"/>).</summary>
        /// <param name="cond">The contiguous bool condition.</param>
        /// <param name="x">The contiguous true values.</param>
        /// <param name="yScalar">y's one element, in the result's dtype.</param>
        /// <param name="result">The fresh result.</param>
        /// <param name="outType">The result's storage lane.</param>
        private static unsafe void WhereScalarYDispatch(NDArray cond, NDArray x, NDArray yScalar, NDArray result, NPTypeCode outType)
        {
            bool ok = NpFunc.Invoke(outType, TryWhereScalarYExecute<int>,
                FirstElement(cond), FirstElement(x), FirstElement(yScalar), FirstElement(result), result.size);
            if (ok) return;

            var yBroadcast = np.broadcast_to(yScalar, cond.Shape);
            WhereImpl(cond, x, yBroadcast, result);
        }

        /// <summary>The two-scalar route of <see cref="where"/> (see <see cref="WhereScalarXDispatch"/>).</summary>
        /// <param name="cond">The contiguous bool condition.</param>
        /// <param name="xScalar">x's one element, in the result's dtype.</param>
        /// <param name="yScalar">y's one element, in the result's dtype.</param>
        /// <param name="result">The fresh result.</param>
        /// <param name="outType">The result's storage lane.</param>
        private static unsafe void WhereScalarXYDispatch(NDArray cond, NDArray xScalar, NDArray yScalar, NDArray result, NPTypeCode outType)
        {
            bool ok = NpFunc.Invoke(outType, TryWhereScalarXYExecute<int>,
                FirstElement(cond), FirstElement(xScalar), FirstElement(yScalar), FirstElement(result), result.size);
            if (ok) return;

            var xBroadcast = np.broadcast_to(xScalar, cond.Shape);
            var yBroadcast = np.broadcast_to(yScalar, cond.Shape);
            WhereImpl(cond, xBroadcast, yBroadcast, result);
        }

        /// <summary>The typed scalar-x kernel call: false when <typeparamref name="T"/> has no kernel.</summary>
        /// <typeparam name="T">The result's element type.</typeparam>
        /// <param name="condPtr">The bool condition's first element.</param>
        /// <param name="xScalarPtr">x's one element.</param>
        /// <param name="yPtr">y's first element.</param>
        /// <param name="resPtr">The result's first element.</param>
        /// <param name="count">The element count.</param>
        /// <returns>Whether the kernel ran.</returns>
        private static unsafe bool TryWhereScalarXExecute<T>(nint condPtr, nint xScalarPtr, nint yPtr, nint resPtr, long count) where T : unmanaged
        {
            var kernel = Backends.Kernels.DirectILKernelGenerator.GetWhereScalarXKernel<T>();
            if (kernel == null) return false;

            T scalarX = *(T*)xScalarPtr;
            kernel((bool*)condPtr, scalarX, (T*)yPtr, (T*)resPtr, count);
            return true;
        }

        /// <summary>The typed scalar-y kernel call: false when <typeparamref name="T"/> has no kernel.</summary>
        /// <typeparam name="T">The result's element type.</typeparam>
        /// <param name="condPtr">The bool condition's first element.</param>
        /// <param name="xPtr">x's first element.</param>
        /// <param name="yScalarPtr">y's one element.</param>
        /// <param name="resPtr">The result's first element.</param>
        /// <param name="count">The element count.</param>
        /// <returns>Whether the kernel ran.</returns>
        private static unsafe bool TryWhereScalarYExecute<T>(nint condPtr, nint xPtr, nint yScalarPtr, nint resPtr, long count) where T : unmanaged
        {
            var kernel = Backends.Kernels.DirectILKernelGenerator.GetWhereScalarYKernel<T>();
            if (kernel == null) return false;

            T scalarY = *(T*)yScalarPtr;
            kernel((bool*)condPtr, (T*)xPtr, scalarY, (T*)resPtr, count);
            return true;
        }

        /// <summary>The typed two-scalar kernel call: false when <typeparamref name="T"/> has no kernel.</summary>
        /// <typeparam name="T">The result's element type.</typeparam>
        /// <param name="condPtr">The bool condition's first element.</param>
        /// <param name="xScalarPtr">x's one element.</param>
        /// <param name="yScalarPtr">y's one element.</param>
        /// <param name="resPtr">The result's first element.</param>
        /// <param name="count">The element count.</param>
        /// <returns>Whether the kernel ran.</returns>
        private static unsafe bool TryWhereScalarXYExecute<T>(nint condPtr, nint xScalarPtr, nint yScalarPtr, nint resPtr, long count) where T : unmanaged
        {
            var kernel = Backends.Kernels.DirectILKernelGenerator.GetWhereScalarXYKernel<T>();
            if (kernel == null) return false;

            T scalarX = *(T*)xScalarPtr;
            T scalarY = *(T*)yScalarPtr;
            kernel((bool*)condPtr, scalarX, scalarY, (T*)resPtr, count);
            return true;
        }

        // ----------------------------------------------------------------------------------------------------------------
        // ndarray.conjugate: NumPy's PyArray_Conjugate (calculation.c). Appended by P3's batch 7; the member is
        // Math/NDArray.ComplexAccessors.cs's conjugate / conj.
        // ----------------------------------------------------------------------------------------------------------------

        /// <summary>
        ///     NumPy's <c>PyArray_Conjugate</c> (<c>calculation.c</c>), the statements of <c>ndarray.conjugate(out)</c> -
        ///     NOT the <c>np.conjugate</c> ufunc: a complex array is conjugated by the ufunc; any other numeric array is
        ///     already its own conjugate, so it comes back itself (or is copied into <paramref name="out"/>) with its dtype
        ///     preserved, where the ufunc has no bool loop and promotes bool to int8.
        /// </summary>
        /// <param name="self">The array.</param>
        /// <param name="out">The destination, or <c>null</c>.</param>
        /// <returns>The ufunc's result for a complex array (<paramref name="out"/> itself when given); for any other dtype
        ///     <paramref name="self"/> itself without <paramref name="out"/>, <paramref name="out"/> after the copy with
        ///     it.</returns>
        /// <exception cref="TypeError">A string array: "cannot conjugate non-numeric dtype" (NumPy's text).</exception>
        /// <exception cref="System.InvalidCastException"><paramref name="out"/>'s dtype is not reachable under same_kind
        ///     casting (np.copyto's check, or the ufunc's out cast).</exception>
        /// <exception cref="ValueError"><paramref name="out"/> is read-only or its shape does not take the result.</exception>
        /// <remarks>The caller (the <c>conjugate</c> member) opens the numpy.matrix region; the returned
        ///     <paramref name="self"/> is the caller's own array, never a copy to dispose.</remarks>
        private static NDArray conjugate(NDArray self, NDArray @out)
        {
            if (self.typecode is NPTypeCode.Complex64 or NPTypeCode.Complex)
                return np.conjugate(self, @out);

            // PyArray_Conjugate accepts numbers only: text is "non-numeric" (NumPy's TypeError, verbatim).
            if (self.typecode is NPTypeCode.String or NPTypeCode.Void or NPTypeCode.DateTime64 or NPTypeCode.TimeDelta64)
                throw new TypeError("cannot conjugate non-numeric dtype");

            // Non-complex: PyArray_Conjugate returns `self` (out==NULL) or copies self into `out` under
            // NPY_DEFAULT_ASSIGN_CASTING (same_kind) — preserving the dtype (bool stays bool), NOT the
            // ufunc's bool→int8 promotion.
            if (@out is null)
                return self;
            np.copyto(@out, self);
            return @out;
        }

        /// <summary>
        ///     NumPy's <c>PyArray_FromIter</c> (<c>ctors.c</c>), the body of <see cref="np.fromiter"/>: the iterator, the
        ///     unsized-dtype check, one item at a time until <paramref name="count"/>, each item packed as it is read (a plain
        ///     item through <see cref="array(Array, DType, int, bool, char)"/>'s list conversion, NumPy's setitem; a sequence
        ///     item by the target dtype's own answer), then the short-iterator check.
        /// </summary>
        /// <param name="iter">The sequence (see <see cref="np.fromiter"/>).</param>
        /// <param name="dtype">The result dtype; null is float64.</param>
        /// <param name="count">-1 reads all; a non-negative count at most that many; any other negative count nothing.</param>
        /// <returns>A new, owning, C-contiguous 1-D array.</returns>
        /// <exception cref="TypeError">A null or 0-d iterable; an item the dtype's conversion refuses with Python's
        ///     TypeError.</exception>
        /// <exception cref="ValueError">An unsized text dtype; a short iterator; an item that does not parse or a sequence
        ///     item a float / text dtype refuses.</exception>
        /// <exception cref="OverflowError">An integer the dtype cannot hold.</exception>
        /// <exception cref="NotSupportedException">A dtype NumSharp has no storage for.</exception>
        /// <remarks>An array-object home (the np-layer dtype plan's Appendix D): its dtype tests are NumPy's statements, not
        ///     facade logic, so the facade file holds none (ratchet R1).</remarks>
        internal static NDArray fromiter(IEnumerable iter, DType dtype, long count)
        {
            // dtype=None is PyArray_DescrConverter2's default descriptor: float64, never inferred from the items.
            dtype ??= np.DefaultTypeDescr;

            // NumPy's first step is PyObject_GetIter(obj): None is not iterable, and a 0-d ndarray's iterator refuses
            // (NDArray.GetEnumerator raises NumPy's "iteration over a 0-d array" itself) — both before the dtype check.
            if (iter is null)
                throw new TypeError("'NoneType' object is not iterable");
            IEnumerator enumerator = iter.GetEnumerator();
            try
            {
                // PyDataType_ISUNSIZED: a text dtype without a length ('U', 'S') cannot hold an item. StringDType ('T')
                // has a fixed cell and is fine.
                if (dtype.Meta is StringDTypeMeta && dtype.itemsize == 0)
                    throw new ValueError("Must specify length when using variable-size data-type.");

                // NumPy's loop: `for (i = 0; i < count || count == -1; i++)` — count -1 reads to the end, any other
                // negative count reads nothing, a non-negative one at most that many (the next item is never pulled).
                long limit = count == -1 ? long.MaxValue : Math.Max(count, 0);
                bool charTarget = dtype.Meta is not StringDTypeMeta && dtype.GetTypeCode() == NPTypeCode.Char;
                var items = new List<object>(count > 0 && count <= 4096 ? (int)count : 16);
                Exception refusal = null;
                while (items.Count < limit && enumerator.MoveNext())
                {
                    object item = enumerator.Current;
                    // Python has no char: a C# char (from a string or a char-dtype array) is a one-character str. NumSharp's
                    // own char dtype keeps it as the character it is (NumPy has no char dtype to say otherwise).
                    if (item is char c && !charTarget)
                        item = c.ToString();
                    if (IsFromIterSequence(item, out NDArray arrayItem))
                    {
                        if (!TryPackSequenceItem(dtype, item, arrayItem, out object packed, out refusal))
                            break; // NumPy stops at the first item it cannot pack
                        item = packed;
                    }
                    items.Add(item);
                }

                // Pack the items read: np.array's list conversion (NDArray.array) is NumPy's setitem per element, in
                // order, so the first
                // bad item raises its own error here — ahead of a refused sequence item after it and of a short iterator.
                NDArray result = array(items.ToArray(), dtype, 0, true, 'C');
                if (refusal != null)
                {
                    result.Dispose();
                    throw refusal;
                }
                if (count > 0 && items.Count < count)
                {
                    result.Dispose();
                    throw new ValueError(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                        $"iterator too short: Expected {count} but iterator had only {items.Count} items."));
                }
                return result;
            }
            finally
            {
                // An iterator method's finally blocks (and its resources) run when the caller stops early, as Python's
                // generator close does when NumPy drops the iterator.
                (enumerator as IDisposable)?.Dispose();
            }
        }

        /// <summary>
        ///     Whether an <see cref="fromiter(IEnumerable, DType, long)"/> item is a Python SEQUENCE NumPy's per-item store cannot treat as one value: a
        ///     C# array or list (a Python list), a tuple (a Python tuple) or an <see cref="NDArray"/> of rank 1 or more. Text
        ///     (<see cref="string"/>, and <c>byte[]</c>, an <c>S</c> element's stand-in for Python bytes), None and a 0-d
        ///     array are values.
        /// </summary>
        /// <param name="item">The item, after the char-to-str step.</param>
        /// <param name="arrayItem">The item when it is an array of rank 1 or more, else null.</param>
        /// <returns>True for a sequence item.</returns>
        private static bool IsFromIterSequence(object item, out NDArray arrayItem)
        {
            arrayItem = null;
            switch (item)
            {
                case null:
                case string:
                case byte[]:
                    return false;
                case NDArray nd:
                    if (nd.ndim == 0)
                        return false;
                    arrayItem = nd;
                    return true;
                case ITuple:
                case IList:
                    return true;
                default:
                    return false;
            }
        }

        /// <summary>
        ///     NumPy's per-item store of a SEQUENCE into <paramref name="dtype"/> — each dtype's setitem answer (probed on
        ///     NumPy 2.4.2): bool stores the truth value (<c>bool(list)</c>; an array only when it has exactly one element),
        ///     <c>StringDType</c> stores <c>str(item)</c>, every other dtype refuses in its own words.
        /// </summary>
        /// <param name="dtype">The target dtype.</param>
        /// <param name="item">The sequence item.</param>
        /// <param name="arrayItem">The item when it is an array of rank 1 or more, else null.</param>
        /// <param name="packed">The value to store when the dtype accepts the item.</param>
        /// <param name="refusal">NumPy's error when it refuses the item (raised by the caller after the earlier items
        ///     convert).</param>
        /// <returns>True when the item is stored as <paramref name="packed"/>.</returns>
        private static bool TryPackSequenceItem(DType dtype, object item, NDArray arrayItem, out object packed, out Exception refusal)
        {
            packed = null;
            refusal = null;
            switch (dtype.kind)
            {
                case 'b':
                    // BOOL_setitem: PyObject_IsTrue — a list / tuple is true when non-empty; an ndarray of more (or fewer)
                    // than one element is the packer's sequence error, a one-element one its element's truth.
                    if (arrayItem is null)
                    {
                        packed = item is ITuple tuple ? tuple.Length > 0 : ((IList)item).Count > 0;
                        return true;
                    }
                    if (arrayItem.size == 1)
                    {
                        using var flat = arrayItem.flatten();
                        using var truth = flat.astype(np.@bool);
                        packed = truth.GetAtIndex<bool>(0);
                        return true;
                    }
                    refusal = new ValueError("setting an array element with a sequence.");
                    return false;
                case 'T':
                    // StringDType's setitem stores str(obj) of any object: a list as its repr ('[1]').
                    packed = NDPyObject.Str(item);
                    return true;
                case 'i':
                case 'u':
                    // The integer setitem calls int(): Python's TypeError names the list / tuple; an ndarray of rank >= 1 is
                    // the packer's sequence ValueError.
                    refusal = arrayItem is null
                        ? new TypeError($"int() argument must be a string, a bytes-like object or a real number, not '{NDPyObject.TypeName(item)}'")
                        : new ValueError("setting an array element with a sequence.");
                    return false;
                case 'c':
                    // The complex setitem: PyComplex_AsCComplex's "must be real number, not list"; an ndarray of rank >= 1
                    // fails its scalar conversion.
                    refusal = arrayItem is null
                        ? new TypeError($"must be real number, not {NDPyObject.TypeName(item)}")
                        : new TypeError("only 0-dimensional arrays can be converted to Python scalars");
                    return false;
                case 'U':
                case 'S':
                    // The fixed-width text setitem refuses a sequence without the float message's period.
                    refusal = new ValueError("setting an array element with a sequence");
                    return false;
                default:
                    // float16 / float32 / float64 (and decimal, kind 'f'): the float setitem's sequence check.
                    refusal = new ValueError("setting an array element with a sequence.");
                    return false;
            }
        }
    }
}
