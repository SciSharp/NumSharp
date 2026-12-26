using System;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Generic;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static unsafe void CopyMaskedDispatch<T>(nint arr, nint mask, nint result, long size) where T : unmanaged
            => DirectILKernelGenerator.CopyMaskedElementsHelper((T*)arr, (bool*)mask, (T*)result, size);

        // =====================================================================
        //  Boolean mask GET — NumPy boolean indexing (mapping.c
        //  array_boolean_subscript). The mask matches a leading PREFIX of arr's
        //  shape (mask.ndim <= arr.ndim). For each True position (in C-order) the
        //  trailing sub-tensor arr.shape[mask.ndim:] is gathered. Result shape:
        //  (count_true,) + arr.shape[mask.ndim:].
        //
        //  All three NumPy cases collapse onto ONE NDIter-driven kernel:
        //    • Full element mask (mask.ndim == arr.ndim)  → block size B = 1.
        //    • Axis-0 / partial   (mask.ndim <  arr.ndim) → B = prod(trailing);
        //      the mask is broadcast across the trailing dims (stride 0) so the
        //      gather reduces to a full element mask. The iterator coalesces the
        //      contiguous trailing run into one inner loop, so a C-contiguous arr
        //      gets ONE bulk block-copy per selected position (see the kernel's
        //      stride-0 fast path) instead of per-element work.
        // =====================================================================

        /// <summary>
        /// Apply a boolean mask to select elements / sub-tensors from an array.
        /// </summary>
        /// <param name="arr">Source array.</param>
        /// <param name="mask">Boolean mask matching a leading prefix of <paramref name="arr"/>'s shape.</param>
        /// <returns>Array of shape (count_true,) + arr.shape[mask.ndim:].</returns>
        [NDScoped]
        public override NDArray BooleanMask(NDArray arr, NDArray mask)
        {
            if (mask.typecode != NPTypeCode.Boolean)
                throw new ArgumentException("Mask must be boolean array", nameof(mask));

            // Boundary scope: the typed mask aliases, the broadcast gather-mask and the flat
            // gather buffer behind the reshaped result are reclaimed at exit; only the yielded
            // result survives (arr/mask are the caller's — never tracked).

            int leadNdim = mask.ndim;

            // Trailing block size B = prod(arr.shape[leadNdim:]) (1 for a full element mask).
            long blockSize = 1;
            for (int d = leadNdim; d < arr.ndim; d++)
                blockSize *= arr.Shape.dimensions[d];

            long trueCount = CountMaskTrue(mask);

            if (trueCount == 0)
                return NewArray(arr.dtype, BooleanMaskResultShape(0, arr, leadNdim), true);

            // An EMPTY trailing block (blockSize == 0 — a mask on an array with a 0-length
            // trailing axis, e.g. arr[:, 6:-4][mask] where the slice emptied the last axis)
            // makes the whole selection empty: (trueCount,)+trailing carries that 0 axis, so
            // there are trueCount*0 == 0 elements to gather. Return the correctly-shaped empty
            // result and SKIP the gather — otherwise BooleanMaskGather writes an element into a
            // zero-length buffer, an out-of-bounds heap write. (NumPy: arr shaped (3,0), mask
            // (3,) -> result (3,0), empty.)
            if (blockSize == 0)
                return NewArray(arr.dtype, BooleanMaskResultShape(trueCount, arr, leadNdim), true);

            // Flat gather buffer of trueCount*B elements, reshaped to (count,)+trailing below. Both gathers below write
            // EVERY element (one per True, counted from the same mask bytes), so the buffer is not zero-filled: the zero
            // fill came from OS-zeroed pages, whose first touch page-faulted on every call — 165 of the 184 us of a
            // 40,000-element int64 selection (2026-10-08; the pool's recycled buffer costs nothing to touch).
            var result = NDArray.ForOverwrite(arr.dtype, new Shape(trueCount * blockSize), this);

            bool simd = DirectILKernelGenerator.Enabled && DirectILKernelGenerator.VectorBits > 0;

            if (blockSize == 1 && simd && arr.Shape.IsContiguous && mask.Shape.IsContiguous)
            {
                // SIMD fast path: contiguous full element mask.
                BooleanMaskSimdFill(arr, mask, result);
            }
            else
            {
                // General NDIter gather (layout-aware: honors strides/offset/broadcast). The mask is the operand's element
                // mask only when it has the operand's RANK: a leading mask over trailing extents of 1 (blockSize 1 all the
                // same, e.g. a (2,) mask over an (m[:, :1]) (2, 1) view) still names rows and must be laid over those axes,
                // or the iterator right-aligns (2,) against (2, 1) and refuses (parity QA-23; the setter's scatter already
                // tests the rank).
                NDArray gatherMask = leadNdim == arr.ndim ? mask : BroadcastMaskAcrossBlock(mask, arr);
                BooleanMaskGather(arr, gatherMask, result);
            }

            if (leadNdim == arr.ndim)
                return result; // full element mask -> the owned 1-D gather buffer IS the result

            // Partial/row mask (mask.ndim < arr.ndim): the flat gather buffer needs its trailing
            // axes restored. Reshape the OWNED result IN PLACE (a pure relabel of the already
            // C-contiguous buffer, preserving OWNDATA) and return it — NOT result.reshape(...),
            // which returns a VIEW of this internal buffer (owndata=False) and so diverged from
            // NumPy, whose boolean-mask selection is an owned copy (probed 2.4.2:
            // np.arange(12).reshape(3,4)[[True,False,True]].flags.owndata is True). This mirrors
            // the full-mask branch above and the leading-integer fancy path, which already own.
            result.Storage.Reshape(new Shape(BooleanMaskResultShape(trueCount, arr, leadNdim).dimensions, copy: false));
            return result;
        }

        // =====================================================================
        //  Boolean mask SET — NumPy boolean assignment (mapping.c
        //  array_assign_boolean_subscript). Streams the value into arr through an
        //  NDIter scatter: walk (arr[READWRITE], mask[READONLY]) in C-order and,
        //  for each True, consume the next block from the value buffer. No
        //  per-row NDArray allocation, no nonzero index materialization.
        // =====================================================================

        /// <summary>
        /// Assign <paramref name="value"/> into <paramref name="arr"/> where the
        /// boolean <paramref name="mask"/> (matching a leading prefix of arr's
        /// shape) is True. <paramref name="value"/> broadcasts to the selection
        /// shape (count_true,) + arr.shape[mask.ndim:] (NumPy semantics).
        /// </summary>
        [NDScoped]
        public override void BooleanMaskSet(NDArray arr, NDArray mask, NDArray value)
        {
            if (mask.typecode != NPTypeCode.Boolean)
                throw new ArgumentException("Mask must be boolean array", nameof(mask));

            // Boundary scope (void — nothing escapes): typed mask aliases and the materialized
            // value buffer are reclaimed once the scatter lands.

            int leadNdim = mask.ndim;

            // NumPy has TWO assignment rules for a boolean index (mapping.c). A mask of the array's own shape is
            // HAS_BOOL -> array_assign_boolean_subscript: the value must be 0-d or 1-d, and a 1-d value longer
            // than one element must hold exactly one element per True. Every other mask (a leading prefix, a
            // 0-d bool, an empty one) is a fancy index -> MapIter's value rule (NDArray.PrepareAssignedValue).
            bool ownShapeMask = leadNdim == arr.ndim && mask.Shape.dimensions.AsSpan().SequenceEqual(arr.Shape.dimensions);
            if (ownShapeMask && value.ndim > 1)
                throw new TypeError("NumPy boolean array indexing assignment requires a 0 or 1-dimensional input, " +
                                    string.Create(CultureInfo.InvariantCulture, $"input has {value.ndim} dimensions"));

            // Trailing block size B = prod(arr.shape[leadNdim:]). An empty trailing block
            // (B == 0 — arr shaped (0,3), or a mask on an array whose last axis a prior basic
            // slice emptied) makes the selection (trueCount,)+trailing EMPTY regardless of the
            // true-count.
            long blockSize = 1;
            for (int d = leadNdim; d < arr.ndim; d++)
                blockSize *= arr.Shape.dimensions[d];

            long trueCount = CountMaskTrue(mask);
            if (ownShapeMask)
            {
                // array_assign_boolean_subscript: `if (PyArray_NDIM(v) > 0 && PyArray_DIMS(v)[0] != 1)` the length
                // must equal the True count — also when that count is 0 (an all-False mask refuses a 3-vector).
                if (value.ndim == 1 && value.Shape.dimensions[0] != 1 && value.Shape.dimensions[0] != trueCount)
                    throw new ValueError("NumPy boolean array indexing assignment cannot assign " +
                                         string.Create(CultureInfo.InvariantCulture, $"{value.Shape.dimensions[0]} input values to the {trueCount} output values where the mask is true"));
            }
            else if (trueCount != 0 && blockSize != 0 && value.size != 1)
            {
                // A prefix mask is a fancy index: leading axes of the value beyond the result's rank are dropped
                // and a value that still does not fit raises NumPy's "shape mismatch: value array ..." text.
                value = NDArray.PrepareAssignedValue(value, BooleanMaskResultShape(trueCount, arr, leadNdim).dimensions);
            }

            if (trueCount == 0 || blockSize == 0)
            {
                // The selection is EMPTY ((trueCount,)+trailing carries a 0 axis). NumPy still
                // requires the value to broadcast to that indexing-result shape — a non-scalar
                // that cannot broadcast raises ValueError (e.g. arr[allFalseMask] = [93,1,39]
                // into a (0,4) selection); it is NOT silently a no-op. A scalar (size 1) always
                // broadcasts. (Also guards the scatter kernel from writing into arr's zero-length
                // buffer when arr / the trailing block is empty — e.g. E03[True] = -7.)
                if (value.size != 1)
                {
                    // MapIter's value rule against the empty selection (leading axes dropped, NumPy's text).
                    NDArray.PrepareAssignedValue(value, BooleanMaskResultShape(trueCount, arr, leadNdim).dimensions);
                }
                return;
            }

            // A scalar (size-1) value splats to every selected slot from a clean
            // 1-element buffer; otherwise broadcast to the selection shape and
            // materialize a contiguous arr-dtype buffer consumed in C-order
            // (== NumPy selection order). Both forms are offset-0 contiguous.
            bool splat = value.size == 1;

            // A dense array and a dense mask of its shape are one run. No iterator has to be set up for it, which takes longer than the run
            // itself for up to some thousand elements. The iterator also refuses a read-only array, so one that gets here is left to it.
            if (ownShapeMask && arr.Shape.IsContiguous && mask.Shape.IsContiguous && arr.Shape.IsWriteable)
            {
                BooleanMaskSetRun(arr, mask, value, splat);
                return;
            }

            NDArray vflat = splat
                ? MaterializeMaskValue(value, value.Shape, arr)
                : MaterializeMaskValue(value, BooleanMaskResultShape(trueCount, arr, leadNdim), arr);

            NDArray scatterMask = leadNdim == arr.ndim ? mask : BroadcastMaskAcrossBlock(mask, arr);
            BooleanMaskScatter(arr, scatterMask, vflat, splat);
        }

        // ---------------------------------------------------------------------
        //  Shared helpers
        // ---------------------------------------------------------------------

        /// <summary>Count True values in a mask, layout-aware (SIMD when contiguous, else NDIter).</summary>
        /// <param name="mask">The mask: a bool array, typed or not. A typed alias made for this call would cost more than counting some hundred
        ///     elements.</param>
        /// <returns>How many are True.</returns>
        private static unsafe long CountMaskTrue(NDArray mask)
        {
            if (DirectILKernelGenerator.Enabled && DirectILKernelGenerator.VectorBits > 0 && mask.Shape.IsContiguous)
            {
                // Offset-hardened base (offset is folded into Address for contiguous
                // arrays today, so this is a no-op now and a guard against future change).
                bool* basePtr = (bool*)mask.Address + mask.Shape.offset;
                return DirectILKernelGenerator.CountTrueSimdHelper(basePtr, mask.size);
            }

            using var maskIter = NDIterRef.New(mask, NDIterGlobalFlags.EXTERNAL_LOOP);
            return maskIter.ExecuteReducing<CountNonZeroKernel<bool>, long>(default, 0L);
        }

        /// <summary>Result/selection shape (count,) + arr.shape[leadNdim:].</summary>
        private static Shape BooleanMaskResultShape(long count, NDArray arr, int leadNdim)
        {
            int trailing = arr.ndim - leadNdim;
            var dims = new long[1 + trailing];
            dims[0] = count;
            for (int i = 0; i < trailing; i++)
                dims[i + 1] = arr.Shape.dimensions[leadNdim + i];
            return new Shape(dims, copy: false);
        }

        /// <summary>
        /// Reshape the mask to mask.shape + [1]*(arr.ndim-mask.ndim) and broadcast
        /// it to arr.shape — a read-only stride-0 trailing view that turns a
        /// partial/axis-0 mask into a full element mask over arr.
        /// </summary>
        [NDScopedCovered] // only reached from the [NDScoped] boolean-mask get/set kernels; rides their scope
        private static NDArray BroadcastMaskAcrossBlock(NDArray mask, NDArray arr)
        {
            int trailing = arr.ndim - mask.ndim;
            var reshaped = new long[mask.ndim + trailing];
            for (int i = 0; i < mask.ndim; i++)
                reshaped[i] = mask.Shape.dimensions[i];
            for (int i = 0; i < trailing; i++)
                reshaped[mask.ndim + i] = 1;
            // np.broadcast_to's body for an array source (the read-only stride-0 view; no numpy.matrix region is needed
            // around it: the view is built from the storage and calls no np.* function).
            return NDArray.broadcast_to(mask.reshape(new Shape(reshaped, copy: false)), arr.Shape);
        }

        /// <summary>
        /// Broadcast <paramref name="value"/> to <paramref name="target"/> (raises the
        /// NumPy broadcast error on mismatch) and materialize a contiguous, C-order,
        /// arr-dtype buffer of target.size elements for the scatter cursor to consume.
        /// </summary>
        private static NDArray MaterializeMaskValue(NDArray value, Shape target, NDArray arr)
        {
            var flat = NDArray.broadcast_to(value, target).flatten(); // np.broadcast_to's view, then a contiguous C-order copy
            if (flat.typecode != arr.typecode)
                flat = flat.astype(arr.typecode);
            return flat;
        }

        /// <summary>Assigns into a dense array through a dense mask of its own shape.</summary>
        /// <param name="arr">The array, C-contiguous and writeable, of a numeric dtype.</param>
        /// <param name="mask">The mask, C-contiguous and of the same shape.</param>
        /// <param name="value">One value for all, or one for each True element in one dimension; of any numeric dtype.</param>
        /// <param name="splat">Whether it is one value for all.</param>
        /// <remarks>
        ///     What is assigned is read before the first element is written, because it may lie in the array itself: one value goes into a
        ///     register, and several are copied unless their memory is apart from the array's.
        /// </remarks>
        [NDScopedCovered] // only called by the [NDScoped] setter, whose scope takes the converted value and keeps the operands
        private static unsafe void BooleanMaskSetRun(NDArray arr, NDArray mask, NDArray value, bool splat)
        {
            int size = arr.dtypesize;
            byte* to = (byte*)arr.Address + arr.Shape.offset * size, which = (byte*)mask.Address + mask.Shape.offset;
            if (splat)
            {
                if (value.typecode != arr.typecode)
                    value = value.astype(arr.typecode);
                Vector128<byte> one = default;
                Buffer.MemoryCopy((byte*)value.Address + value.Shape.offset * size, &one, sizeof(Vector128<byte>), size);
                SelectedElements.Fill(to, size, (byte*)&one, size, which, arr.size);
                return;
            }

            if (value.typecode != arr.typecode)
                value = value.astype(arr.typecode);   // a fresh array, so it can't overlap
            if (!value.Shape.IsContiguous || NDMemOverlap.SolveMayShareMemory(arr, value, 0) != MemOverlap.No)
                value = value.flatten();
            SelectedElements.Assign(to, size, (byte*)value.Address + value.Shape.offset * size, value.size, size, which, arr.size);
        }

        /// <summary>SIMD-optimized fill for a contiguous full element mask.</summary>
        /// <param name="arr">The array, C-contiguous.</param>
        /// <param name="mask">The mask: a bool array of the same shape, C-contiguous.</param>
        /// <param name="result">Receives the selected elements, side by side: as many as the mask has True ones.</param>
        private unsafe void BooleanMaskSimdFill(NDArray arr, NDArray mask, NDArray result)
        {
            long size = arr.size;
            // Offset-hardened base pointers (offset == 0 for contiguous arrays today).
            nint arrBase = (nint)((byte*)arr.Address + arr.Shape.offset * arr.dtypesize);
            nint maskBase = (nint)((bool*)mask.Address + mask.Shape.offset);
            NpFunc.Invoke(arr.typecode, CopyMaskedDispatch<int>, arrBase, maskBase, (nint)result.Address, size);
        }

        /// <summary>
        /// NDIter gather: copy arr elements where the (possibly trailing-broadcast)
        /// mask is True into the flat <paramref name="result"/>. NPY_CORDER forces
        /// logical C-order traversal (NumPy boolean-indexing semantics).
        /// </summary>
        private unsafe void BooleanMaskGather(NDArray arr, NDArray mask, NDArray result)
        {
            using var iter = NDIterRef.MultiNew(
                2, new[] { arr, mask },
                NDIterGlobalFlags.EXTERNAL_LOOP,
                NPY_ORDER.NPY_CORDER,
                NPY_CASTING.NPY_NO_CASTING,
                new[] { NDIterPerOpFlags.READONLY | NDIterPerOpFlags.NO_BROADCAST, NDIterPerOpFlags.READONLY });

            var accum = new BooleanMaskGatherAccumulator
            {
                DestPtr = (IntPtr)result.Address,
                ElemSize = arr.dtypesize,
                DestIdx = 0,
            };
            iter.ExecuteReducing<BooleanMaskGatherKernel, BooleanMaskGatherAccumulator>(default, accum);
        }

        /// <summary>
        /// NDIter scatter: write the value buffer into arr where the (possibly
        /// trailing-broadcast) mask is True, in C-order. arr is READWRITE so any
        /// buffered masked-off slots survive copy-out.
        /// </summary>
        private unsafe void BooleanMaskScatter(NDArray arr, NDArray mask, NDArray value, bool splat)
        {
            using var iter = NDIterRef.MultiNew(
                2, new[] { arr, mask },
                NDIterGlobalFlags.EXTERNAL_LOOP,
                NPY_ORDER.NPY_CORDER,
                NPY_CASTING.NPY_NO_CASTING,
                new[] { NDIterPerOpFlags.READWRITE | NDIterPerOpFlags.NO_BROADCAST, NDIterPerOpFlags.READONLY });

            var accum = new BooleanMaskScatterAccumulator
            {
                ValPtr = (IntPtr)value.Address,
                ValIdx = 0,
                ValCount = value.size,
                ElemSize = arr.dtypesize,
                Splat = splat ? 1 : 0,
            };
            iter.ExecuteReducing<BooleanMaskScatterKernel, BooleanMaskScatterAccumulator>(default, accum);
        }

        // ---------------------------------------------------------------------
        //  Gather kernel
        // ---------------------------------------------------------------------

        /// <summary>
        /// Accumulator threading the destination byte pointer and write cursor
        /// through the multi-op gather loop.
        /// </summary>
        private struct BooleanMaskGatherAccumulator
        {
            public IntPtr DestPtr;
            public long DestIdx;
            public int ElemSize;
        }

        /// <summary>
        /// Inner loop: for each position, if mask is true, copy the arr element
        /// into result[destIdx] and increment destIdx.
        /// A stride-0 mask (trailing-broadcast partial/axis-0 mask) means the whole
        /// chunk is uniformly selected/skipped — handled by a single bulk block-copy.
        /// The element-wise path is specialized on element size to avoid
        /// Buffer.MemoryCopy per-element overhead for the small fixed sizes that
        /// cover all 15 NumSharp dtypes (1, 2, 4, 8, 16 bytes).
        /// </summary>
        private readonly struct BooleanMaskGatherKernel : INDReducingInnerLoop<BooleanMaskGatherAccumulator>
        {
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public unsafe bool Execute(void** dataptrs, long* strides, long count, ref BooleanMaskGatherAccumulator accum)
            {
                byte* srcPtr = (byte*)dataptrs[0];
                byte* maskPtr = (byte*)dataptrs[1];
                long srcStride = strides[0];
                long maskStride = strides[1];
                byte* destBase = (byte*)accum.DestPtr;
                long destIdx = accum.DestIdx;
                int elemSize = accum.ElemSize;

                // Broadcast mask (stride 0): the whole run is one selected/skipped block.
                if (maskStride == 0)
                {
                    if (*(bool*)maskPtr)
                    {
                        byte* dest = destBase + destIdx * elemSize;
                        if (srcStride == elemSize)
                        {
                            long bytes = count * elemSize;
                            System.Buffer.MemoryCopy(srcPtr, dest, bytes, bytes);
                        }
                        else
                        {
                            for (long i = 0; i < count; i++)
                                System.Buffer.MemoryCopy(srcPtr + i * srcStride, dest + i * elemSize, elemSize, elemSize);
                        }
                        destIdx += count;
                    }
                    accum.DestIdx = destIdx;
                    return true;
                }

                switch (elemSize)
                {
                    case 1:
                        for (long i = 0; i < count; i++)
                        {
                            if (*(bool*)(maskPtr + i * maskStride))
                                *(destBase + destIdx++) = *(srcPtr + i * srcStride);
                        }
                        break;
                    case 2:
                        for (long i = 0; i < count; i++)
                        {
                            if (*(bool*)(maskPtr + i * maskStride))
                                *((short*)destBase + destIdx++) = *(short*)(srcPtr + i * srcStride);
                        }
                        break;
                    case 4:
                        for (long i = 0; i < count; i++)
                        {
                            if (*(bool*)(maskPtr + i * maskStride))
                                *((int*)destBase + destIdx++) = *(int*)(srcPtr + i * srcStride);
                        }
                        break;
                    case 8:
                        for (long i = 0; i < count; i++)
                        {
                            if (*(bool*)(maskPtr + i * maskStride))
                                *((long*)destBase + destIdx++) = *(long*)(srcPtr + i * srcStride);
                        }
                        break;
                    case 16:
                        // 16 bytes covers Complex (2 × double) and Decimal — copy as two longs.
                        for (long i = 0; i < count; i++)
                        {
                            if (*(bool*)(maskPtr + i * maskStride))
                            {
                                long* d = (long*)destBase + destIdx * 2;
                                long* s = (long*)(srcPtr + i * srcStride);
                                d[0] = s[0];
                                d[1] = s[1];
                                destIdx++;
                            }
                        }
                        break;
                    default:
                        // Any unexpected element size falls back to the byte copy.
                        for (long i = 0; i < count; i++)
                        {
                            if (*(bool*)(maskPtr + i * maskStride))
                            {
                                System.Buffer.MemoryCopy(
                                    srcPtr + i * srcStride,
                                    destBase + destIdx * elemSize,
                                    elemSize, elemSize);
                                destIdx++;
                            }
                        }
                        break;
                }

                accum.DestIdx = destIdx;
                return true;
            }
        }

        // ---------------------------------------------------------------------
        //  Scatter kernel
        // ---------------------------------------------------------------------

        /// <summary>
        /// Accumulator threading the value buffer pointer and read cursor through
        /// the multi-op scatter loop. <see cref="Splat"/> != 0 writes Val[0] to
        /// every selected slot (scalar value) without advancing the cursor.
        /// </summary>
        private struct BooleanMaskScatterAccumulator
        {
            public IntPtr ValPtr;
            public long ValIdx;
            public long ValCount;
            public int ElemSize;
            public int Splat;
        }

        /// <summary>
        /// Inner loop: for each position, if mask is true, write the next value
        /// block (or the splat scalar) into arr[i]. Mirrors the gather: a stride-0
        /// mask copies a whole block at once; the element-wise path is specialized
        /// on element size.
        /// </summary>
        private readonly struct BooleanMaskScatterKernel : INDReducingInnerLoop<BooleanMaskScatterAccumulator>
        {
            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public unsafe bool Execute(void** dataptrs, long* strides, long count, ref BooleanMaskScatterAccumulator accum)
            {
                byte* dstPtr = (byte*)dataptrs[0];
                byte* maskPtr = (byte*)dataptrs[1];
                long dstStride = strides[0];
                long maskStride = strides[1];
                byte* valBase = (byte*)accum.ValPtr;
                long valIdx = accum.ValIdx;
                int elemSize = accum.ElemSize;
                bool splat = accum.Splat != 0;

                // Broadcast mask (stride 0): the whole run is one selected/skipped block.
                if (maskStride == 0)
                {
                    if (*(bool*)maskPtr)
                    {
                        if (splat)
                        {
                            for (long i = 0; i < count; i++)
                                System.Buffer.MemoryCopy(valBase, dstPtr + i * dstStride, elemSize, elemSize);
                        }
                        else
                        {
                            byte* v = valBase + valIdx * elemSize;
                            if (dstStride == elemSize)
                            {
                                long bytes = count * elemSize;
                                System.Buffer.MemoryCopy(v, dstPtr, bytes, bytes);
                            }
                            else
                            {
                                for (long i = 0; i < count; i++)
                                    System.Buffer.MemoryCopy(v + i * elemSize, dstPtr + i * dstStride, elemSize, elemSize);
                            }
                            valIdx += count;
                        }
                    }
                    accum.ValIdx = valIdx;
                    return true;
                }

                // A mask whose bytes lie side by side is read 32 at a time: a test per element costs a mispredicted branch for every
                // other one of a scattered mask.
                if (maskStride == 1 && elemSize is 1 or 2 or 4 or 8 or 16)
                {
                    if (splat)
                        SelectedElements.Fill(dstPtr, dstStride, valBase, elemSize, maskPtr, count);
                    else
                        accum.ValIdx = valIdx + SelectedElements.Assign(dstPtr, dstStride, valBase + valIdx * elemSize, accum.ValCount - valIdx, elemSize, maskPtr, count);
                    return true;
                }

                switch (elemSize)
                {
                    case 1:
                        for (long i = 0; i < count; i++)
                            if (*(bool*)(maskPtr + i * maskStride))
                                *(dstPtr + i * dstStride) = *(valBase + (splat ? 0 : valIdx++));
                        break;
                    case 2:
                        for (long i = 0; i < count; i++)
                            if (*(bool*)(maskPtr + i * maskStride))
                                *(short*)(dstPtr + i * dstStride) = *((short*)valBase + (splat ? 0 : valIdx++));
                        break;
                    case 4:
                        for (long i = 0; i < count; i++)
                            if (*(bool*)(maskPtr + i * maskStride))
                                *(int*)(dstPtr + i * dstStride) = *((int*)valBase + (splat ? 0 : valIdx++));
                        break;
                    case 8:
                        for (long i = 0; i < count; i++)
                            if (*(bool*)(maskPtr + i * maskStride))
                                *(long*)(dstPtr + i * dstStride) = *((long*)valBase + (splat ? 0 : valIdx++));
                        break;
                    case 16:
                        for (long i = 0; i < count; i++)
                            if (*(bool*)(maskPtr + i * maskStride))
                            {
                                long* d = (long*)(dstPtr + i * dstStride);
                                long* s = (long*)valBase + (splat ? 0 : valIdx++) * 2;
                                d[0] = s[0];
                                d[1] = s[1];
                            }
                        break;
                    default:
                        for (long i = 0; i < count; i++)
                            if (*(bool*)(maskPtr + i * maskStride))
                            {
                                System.Buffer.MemoryCopy(
                                    valBase + (splat ? 0 : valIdx++) * elemSize,
                                    dstPtr + i * dstStride,
                                    elemSize, elemSize);
                            }
                        break;
                }

                accum.ValIdx = valIdx;
                return true;
            }
        }
    }
}
