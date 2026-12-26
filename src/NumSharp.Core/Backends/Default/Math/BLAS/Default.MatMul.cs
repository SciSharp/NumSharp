using System;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Linq;
using System.Runtime.CompilerServices;
using NumSharp.Utilities;
using NumSharp.Utilities.Maths;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Matrix product matching NumPy's <c>matmul</c> gufunc with signature
        /// <c>(n?,k),(k,m?)-&gt;(n?,m?)</c> — the <c>?</c> dims are the optional ones inserted for a
        /// 1-D operand:
        /// <list type="bullet">
        ///   <item>both 1-D → inner product (0-D scalar);</item>
        ///   <item>1-D × 2-D → the 1-D side is prepended a 1, then that dim is removed;</item>
        ///   <item>2-D × 1-D → the 1-D side is appended a 1, then that dim is removed;</item>
        ///   <item>≥3-D → batched: the leading "stack" dims broadcast and a 2-D matmul runs on the
        ///         trailing <c>[n,k]·[k,m]</c> of each batch element.</item>
        /// </list>
        /// 0-D (scalar) operands are rejected (NumPy raises — use <c>*</c> or <c>np.dot</c>).
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.matmul.html</remarks>
        public override NDArray Matmul(NDArray lhs, NDArray rhs)
        {
            // The matmul gufunc has no string loop; its loop search runs before the core-dimension checks (probed).
            if (Strings.NDStringUfuncs.IsString(lhs) || Strings.NDStringUfuncs.IsString(rhs))
                throw Strings.NDStringUfuncs.NoLoop("matmul", lhs.dtype, rhs.dtype);
            if (lhs.ndim == 0 || rhs.ndim == 0)
                throw new InvalidOperationException(
                    "matmul: Input operand does not have enough dimensions (a 0-D / scalar operand " +
                    "is not allowed by the gufunc signature (n?,k),(k,m?)->(n?,m?); use `*` or `np.dot`).");

            // NumPy 1-D promotion: a 1-D lhs is treated as a row (prepend 1: [k] -> [1,k]); a 1-D rhs
            // as a column (append 1: [k] -> [k,1]). The inserted dim is squeezed back out at the end.
            bool lhsWas1D = lhs.ndim == 1;
            bool rhsWas1D = rhs.ndim == 1;
            if (lhsWas1D) lhs = NDArray.expand_dims(lhs, 0);
            if (rhsWas1D) rhs = NDArray.expand_dims(rhs, 1);

            long K = lhs.Shape.dimensions[lhs.ndim - 1];
            long Kr = rhs.Shape.dimensions[rhs.ndim - 2];
            if (K != Kr)
                throw new IncorrectShapeException(
                    string.Create(CultureInfo.InvariantCulture, $"matmul: Input operand core dimension mismatch (n?,k),(k,m?)->(n?,m?): " +
                    $"{K} (lhs last axis) != {Kr} (rhs second-to-last axis)."));

            NDArray result = (lhs.ndim == 2 && rhs.ndim == 2)
                ? MultiplyMatrix(lhs, rhs)
                : BatchedMatmul(lhs, rhs);

            // Remove the dimensions that were inserted for 1-D operands. NumPy order: drop the
            // prepended lhs dim (-2) first, then the appended rhs dim (-1) — recomputing ndim between
            // the two squeezes keeps the axis indices valid (both inserted dims have size 1).
            if (lhsWas1D) result = DropInsertedAxis(result, result.ndim - 2);
            if (rhsWas1D) result = DropInsertedAxis(result, result.ndim - 1);

            return result;
        }

        /// <summary>
        ///     Removes the length-1 axis that the promotion of a 1-D matmul operand inserted. The product is a
        ///     fresh buffer, so the axis is dropped by relabelling the shape IN PLACE
        ///     (<see cref="NDArray.AdoptDroppedAxis"/>): the result stays the owner of its data, as NumPy's gufunc
        ///     result is (it allocates the final shape), and no second array object is created. That holds for the
        ///     0-d result of a vector·vector product too (it was a squeezed view, OWNDATA False); np.matmul then
        ///     hands it back as NumPy's scalar stand-in (<see cref="GufuncGuard.Deliver"/>).
        /// </summary>
        /// <param name="result">The product with the inserted axis. Its storage is relabelled; callers must not keep
        ///     another wrapper of it. A product that is not a fresh owner of its elements (no kernel returns one) is
        ///     copied in K order first and disposed.</param>
        /// <param name="axis">The axis to remove; its extent is 1.</param>
        /// <returns><paramref name="result"/> itself with one axis fewer (or its relabelled copy).</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="axis"/> is not a length-1 axis of
        ///     <paramref name="result"/> (a caller's bug).</exception>
        private static NDArray DropInsertedAxis(NDArray result, int axis) => NDArray.AdoptDroppedAxis(result, axis);

        /// <summary>
        /// Stacked / batched matmul: both operands are ≥2-D (after any 1-D promotion). The trailing
        /// two axes are the matrix dims <c>[n,k]·[k,m]</c>; the leading "stack" axes broadcast against
        /// each other (NumPy treats matmul as a gufunc over those stack dims). Broadcasts ONLY the
        /// stack dims — the matrix dims are left intact — then runs the 2-D kernel per batch element.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        protected NDArray BatchedMatmul(NDArray lhs, NDArray rhs)
        {
            long n = lhs.Shape.dimensions[lhs.ndim - 2];
            long k = lhs.Shape.dimensions[lhs.ndim - 1];
            long m = rhs.Shape.dimensions[rhs.ndim - 1];

            // Stack (batch) dims = every axis except the trailing matrix pair.
            long[] batchA = TakeDims(lhs.Shape, lhs.ndim - 2);
            long[] batchB = TakeDims(rhs.Shape, rhs.ndim - 2);
            long[] batch = BroadcastStackDims(batchA, batchB);

            // Broadcast each operand's stack dims up to the common batch, keeping its matrix dims.
            var lhsFull = new Shape(batch.Concat(new[] { n, k }).ToArray(), copy: false);
            var rhsFull = new Shape(batch.Concat(new[] { k, m }).ToArray(), copy: false);
            var lhsB = NDArray.broadcast_to(lhs, lhsFull);
            var rhsB = NDArray.broadcast_to(rhs, rhsFull);

            var resultType = np._FindCommonArrayType(lhs.GetTypeCode, rhs.GetTypeCode);
            var resultShape = new Shape(batch.Concat(new[] { n, m }).ToArray(), copy: false);
            // Zeroed only for k == 0, whose branch below RELIES on it: there, no kernel runs and this
            // allocation is the only thing that ever writes the result. Every other product writes each
            // cell of its matrix, whoever computes it (a BLAS with beta = 0; a kernel that clears C
            // before accumulating, as NumPy's matmul_inner_noblas stores 0 before its summation loop),
            // as in the 2-D route. Zeroed memory is new pages, which cost more than the products of a
            // stack of small matrices: (16, 32, 64) @ (64, 64) took 45 us, 30 of them in the library.
            var ret = NewArray(resultType, resultShape, fillZeros: k == 0);

            // An external BLAS, when one is installed — offered the WHOLE stack first. The trailing
            // strides are identical for every element of it, so a backend can hoist its route
            // decision and scratch out of the loop the way NumPy's matmul gufunc does; going
            // through TryMatMul2D per element instead costs more than the products do once the
            // matrices are small. Read the property once (see the note in Default.Dot.cs).
            var blas = Blas;
            if (blas != null && blas.TryMatMulBatched(lhsB, rhsB, ret))
                return ret;

            // A zero-sized extent anywhere makes every per-batch product degenerate. NumPy settles
            // the whole family without entering a blas route — the `any_zero_dim` arm of
            // @TYPE@_matmul forces matmul_inner_noblas — and there the answer falls out of the loop
            // bounds. Two outcomes, and NEITHER needs the batch loop below:
            //   * the result is EMPTY — an empty stack dim, or n == 0 / m == 0 — so nothing to write;
            //   * the result is non-empty but k == 0, in which case every entry is an EMPTY SUM.
            //     NumPy stores 0 into the output cell before its (zero-trip) accumulation loop, so
            //     the answer is exactly zero — probed: nan(2,3,0) @ inf(2,0,5) is +0.0, not nan —
            //     which is what the zero-filled allocation above already holds.
            // The loop cannot run these anyway: the batch odometer rejects an empty iteration space,
            // and a sub-view of a zero-sized operand cannot be taken (Shape.GetSubshape bounds-checks
            // the offset against a buffer size of 0, so even a valid index throws).
            if (ret.size == 0 || k == 0)
                return ret;

            // Iterate the batch coordinates; each integer-index slice is a 2-D [n,k]·[k,m]->[n,m].
            // GetData(coords) is COORDINATE (sub-array) access — a raw long[] passed to the
            // this[...] indexer is now FANCY indexing (NumPy parity), so the batch sub-matrix
            // must be taken via GetData, not nd[index].
            var iterShape = new Shape(batch.Length == 0 ? new long[] { 1 } : batch, copy: false);
            var len = iterShape.size;
            var incr = new ValueCoordinatesIncrementor(ref iterShape);
            var index = incr.Index;
            // As in the gufunc outer loop, advance the base addresses and
            // leave the two core dimensions alone. A declined BLAS batch
            // must still offer each 2-D product to the installed backend.
            if (blas == null && ret.Shape.IsContiguous &&
                lhsB.typecode == ret.typecode && rhsB.typecode == ret.typecode)
            {
                var a = lhsB.Shape;
                var b = rhsB.Shape;
                int size = ret.dtypesize;
                unsafe
                {
                    byte* left = (byte*)lhsB.Address;
                    byte* right = (byte*)rhsB.Address;
                    byte* output = (byte*)ret.Address + ret.Shape.offset * size;
                    for (long i = 0; i < len; i++, incr.Next())
                    {
                        MatMulSameCore(ret.typecode, left + a.GetOffsetSimple(index) * size,
                            right + b.GetOffsetSimple(index) * size, output + i * n * m * size,
                            a.strides[^2], a.strides[^1], b.strides[^2], b.strides[^1], n, m, k, true);
                    }
                }
                GC.KeepAlive(lhsB);
                GC.KeepAlive(rhsB);
                return ret;
            }

            for (long i = 0; i < len; i++, incr.Next())
            {
                // Per-iteration dispose, not a method scope: a scope would hold 3×batch sub-views
                // alive simultaneously (the pool-bucket overflow NDScope's granularity note warns of).
                var lhs2d = lhsB.GetData(index);
                var rhs2d = rhsB.GetData(index);
                var ret2d = ret.GetData(index);
                var slot = MultiplyMatrix(lhs2d, rhs2d, ret2d);   // returns ret2d itself (the @out form)
                lhs2d.Dispose();
                rhs2d.Dispose();
                slot.Dispose();
                ret2d.Dispose();   // same instance as slot — Dispose is idempotent, the second call is a no-op
            }

            return ret;
        }

        /// <summary>Copy the first <paramref name="count"/> dimensions of <paramref name="shape"/> as long[].</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static long[] TakeDims(Shape shape, int count)
        {
            var dims = new long[count];
            for (int i = 0; i < count; i++)
                dims[i] = shape.dimensions[i];
            return dims;
        }

        /// <summary>
        /// Broadcast two batch (stack) dimension lists right-aligned, NumPy rules: equal, or one is 1.
        /// </summary>
        /// <remarks>
        /// The length-1 axis takes the OTHER extent, which may be 0 — <c>np.broadcast_shapes((0,), (1,))</c>
        /// is <c>(0,)</c>, not <c>(1,)</c>. So the result is "the one that isn't 1", never <c>Math.Max</c>:
        /// max would turn an empty stack into a one-element stack and then demand a <c>(0,n,k)</c>
        /// operand be broadcast to <c>(1,n,k)</c>, which is not a legal stretch. Note 0 is only
        /// compatible with 0 and 1 — <c>0</c> against <c>n &gt; 1</c> still raises.
        /// </remarks>
        private static long[] BroadcastStackDims(long[] a, long[] b)
        {
            int nd = Math.Max(a.Length, b.Length);
            var outDims = new long[nd];
            for (int i = 0; i < nd; i++)
            {
                long da = i < nd - a.Length ? 1 : a[i - (nd - a.Length)];
                long db = i < nd - b.Length ? 1 : b[i - (nd - b.Length)];
                if (da == db || da == 1 || db == 1)
                    outDims[i] = da == 1 ? db : da;
                else
                    throw new IncorrectShapeException(
                        string.Create(CultureInfo.InvariantCulture, $"matmul: stacked (batch) dimensions are not broadcastable: {da} vs {db}."));
            }
            return outDims;
        }
    }
}
