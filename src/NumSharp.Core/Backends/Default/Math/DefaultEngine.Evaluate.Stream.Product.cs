using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;

// =============================================================================
// DefaultEngine.Evaluate.Stream.Product.cs — np.evaluate's streamed products
// =============================================================================
//
// np.prod(a * b) without the array a * b: the child is produced block by block into the stream's L1 scratch and multiplied
// there in np.prod's own order and with np.prod's own kernels (Default.Reduction.Product.Sequential.cs), so the streamed
// result is np.prod's in every bit, the NaN included. NumPy's multiply reduce has no pairwise form: every output is
// 1 * x0 * x1 * ... in increasing order.
//
// Which NaN a product answers with is part of that contract. A chain keeps the FIRST NaN of its sequence, a row of outputs
// times a row of inputs keeps the INPUT's (the second operand). The plain `acc *= x` these streams used to run leaves the
// choice to RyuJIT, which may swap a multiply's operands: 1,098 of 1,152 products over data holding several NaNs came back
// with another NaN than np.prod gives (probed 2026-12-22 on .NET 10).
//
// A chain is as slow as the multiplier's latency (about four cycles an element), so rows run EIGHT chains at once, whatever
// their length: short rows are produced many to a block, long ones a slice of each of eight rows per round.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>The number of rows whose product chains run together: <see cref="RowProducts{T}"/>'s own group, enough to
        ///     hide the multiplier's latency on every x64 and arm64 core.</summary>
        private const int StreamProductChains = 8;

        /// <summary>
        ///     The sequential product of the child elements <c>[start, start + count)</c> from the identity 1: np.prod's flat
        ///     reduction, one chain over the stream's blocks.
        /// </summary>
        /// <typeparam name="T"><see cref="float"/> or <see cref="double"/>, the child's dtype.</typeparam>
        /// <param name="stream">The bound stream.</param>
        /// <param name="start">First flat element index.</param>
        /// <param name="count">Number of elements.</param>
        /// <returns>The product; when it is NaN, NumPy's: the first NaN of the sequence, quieted.</returns>
        /// <remarks>
        ///     A chain that meets a NaN stays NaN, so the test is made once a block. The block is then still in the scratch and
        ///     its chain runs again from the value that entered it, in NumPy's exact loop. Nothing after that block can change
        ///     the answer, so the rest of the child is not produced (as the Any / All folds stop once decided).
        /// </remarks>
        private static unsafe T StreamProduct<T>(ref NDExprChildStream stream, long start, long count)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            T* x = (T*)stream.Scratch;
            T acc = T.One;
            for (long k = 0; k < count; k += stream.Block)
            {
                long m = Math.Min(stream.Block, count - k);
                stream.Produce(start + k, m, stream.Scratch);
                T entering = acc;
                acc = ContinueProduct(x, m, entering);
                if (T.IsNaN(acc))
                    return acc;
            }

            return acc;
        }

        /// <summary>
        ///     The products along the reduced axis of the child, viewed in memory order as <c>(outer, k, inner)</c>, into the
        ///     dense result: np.prod's reduce form for the innermost axis (a chain per row), its elementwise form for an outer
        ///     one (the row of outputs times each input row).
        /// </summary>
        /// <typeparam name="T"><see cref="float"/> or <see cref="double"/>, the child's dtype.</typeparam>
        /// <param name="stream">The bound stream.</param>
        /// <param name="outer">Product of the dimensions before the reduced axis (in memory order).</param>
        /// <param name="k">The reduced axis's length (&gt; 0).</param>
        /// <param name="inner">Product of the dimensions after it.</param>
        /// <param name="r">The result, <c>outer * inner</c> elements in memory order; every element is written, none
        ///     read.</param>
        private static unsafe void StreamAxisProducts<T>(ref NDExprChildStream stream, long outer, long k, long inner, T* r)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (inner == 1)
                StreamRowProducts(ref stream, outer, k, r);
            else
                StreamSlabProducts(ref stream, outer, k, inner, r);
        }

        /// <summary>
        ///     One product per contiguous row of the child, eight rows' chains in flight at once.
        /// </summary>
        /// <typeparam name="T"><see cref="float"/> or <see cref="double"/>, the child's dtype.</typeparam>
        /// <param name="stream">The bound stream.</param>
        /// <param name="rows">Number of rows (outputs).</param>
        /// <param name="k">Row length (&gt; 0).</param>
        /// <param name="r">The results, one per row.</param>
        /// <remarks>
        ///     Rows of which a group of eight fits the scratch block are produced as one run of whole groups and handed to
        ///     np.prod's own row kernel. Longer rows are walked eight at a time, a slice of each per round: the scratch holds
        ///     one slice of every row of the group, and each chain continues from the value its last slice left. One long row
        ///     after the other would run a single chain, at half the speed of np.prod over the written array.
        /// </remarks>
        private static unsafe void StreamRowProducts<T>(ref NDExprChildStream stream, long rows, long k, T* r)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            T* x = (T*)stream.Scratch;
            long perBlock = stream.Block / k;
            if (perBlock >= StreamProductChains)
            {
                // Whole groups: a block that ended inside one would leave its last rows to single chains, block after block.
                perBlock -= perBlock % StreamProductChains;
                for (long o = 0; o < rows; o += perBlock)
                {
                    long m = Math.Min(perBlock, rows - o);
                    stream.Produce(o * k, m * k, stream.Scratch);
                    RowProducts(x, r + o, m, k);
                }

                return;
            }

            long slice = stream.Block / StreamProductChains;
            for (long o = 0; o < rows; o += StreamProductChains)
            {
                int m = (int)Math.Min(StreamProductChains, rows - o);
                // The results are the running values: the identity before the first slice, the product after the last.
                T* acc = r + o;
                for (int j = 0; j < m; j++)
                    acc[j] = T.One;
                for (long c = 0; c < k; c += slice)
                {
                    long len = Math.Min(slice, k - c);
                    for (int j = 0; j < m; j++)
                        stream.Produce((o + j) * k + c, len, (byte*)(x + j * slice));
                    ContinueRowProducts(x, slice, len, acc, m);
                }
            }
        }

        /// <summary>
        ///     The products over an outer axis: each block of outputs starts at 1 and is multiplied by the child's rows in
        ///     increasing order, with the loop np.prod runs (the input's NaN kept when both operands are NaN).
        /// </summary>
        /// <typeparam name="T"><see cref="float"/> or <see cref="double"/>, the child's dtype.</typeparam>
        /// <param name="stream">The bound stream.</param>
        /// <param name="outer">Product of the dimensions before the reduced axis (in memory order).</param>
        /// <param name="k">The reduced axis's length.</param>
        /// <param name="inner">Product of the dimensions after it (&gt; 1).</param>
        /// <param name="r">The result, <c>outer * inner</c> elements.</param>
        /// <remarks>Every output's sequence is its own, so the walk is chosen for locality alone: short slabs are produced many
        ///     to a block, and a slab longer than the scratch is walked in columns of one block, whose outputs stay hot across
        ///     the whole axis.</remarks>
        private static unsafe void StreamSlabProducts<T>(ref NDExprChildStream stream, long outer, long k, long inner, T* r)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            T* x = (T*)stream.Scratch;
            if (inner <= stream.Block)
            {
                long slabsPer = stream.Block / inner;
                for (long o = 0; o < outer; o++)
                {
                    T* d = r + o * inner;
                    new Span<T>(d, (int)inner).Fill(T.One);   // inner fits the scratch block
                    for (long j0 = 0; j0 < k; j0 += slabsPer)
                    {
                        long jc = Math.Min(slabsPer, k - j0);
                        stream.Produce((o * k + j0) * inner, jc * inner, stream.Scratch);
                        for (long j = 0; j < jc; j++)
                            NumPyMultiplyLoops.BinaryRun(d, 1, x + j * inner, 1, inner);
                    }
                }

                return;
            }

            for (long o = 0; o < outer; o++)
            for (long ib = 0; ib < inner; ib += stream.Block)
            {
                long m = Math.Min(stream.Block, inner - ib);
                T* d = r + o * inner + ib;
                new Span<T>(d, (int)m).Fill(T.One);   // m fits the scratch block
                for (long j = 0; j < k; j++)
                {
                    stream.Produce((o * k + j) * inner + ib, m, stream.Scratch);
                    NumPyMultiplyLoops.BinaryRun(d, 1, x, 1, m);
                }
            }
        }

        /// <summary>One chain continued over a run: <c>acc * x[0] * x[1] * ...</c>, NumPy's first NaN kept.</summary>
        /// <typeparam name="T"><see cref="float"/> or <see cref="double"/>.</typeparam>
        /// <param name="x">The run's first element.</param>
        /// <param name="n">The run's length.</param>
        /// <param name="entering">The chain's value before the run (1 for a fresh one; a NaN stays).</param>
        /// <returns>The chain's value after the run.</returns>
        /// <remarks>
        ///     Eager products start from one. Streamed products resume from the previous block.
        ///     A NaN persists through the rest of the chain, so replay only a NaN result to recover NumPy's
        ///     first NaN even if the JIT swapped operands. Optimize on the first call for single-block products.
        /// </remarks>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe T ContinueProduct<T>(T* x, long n, T entering) where T : unmanaged, IFloatingPointIeee754<T>
        {
            T acc = entering;
            for (long i = 0; i < n; i++)
                acc *= x[i];
            return T.IsNaN(acc) ? NumPyMultiplyLoops.ReduceRun(entering, x, 1, n) : acc;
        }

        /// <summary>
        ///     Up to eight chains continued side by side, one per row slice: <see cref="RowProducts{T}"/>'s loop with chains
        ///     that do not start at 1.
        /// </summary>
        /// <typeparam name="T"><see cref="float"/> or <see cref="double"/>.</typeparam>
        /// <param name="x">The first row's slice; row <c>j</c>'s starts <paramref name="stride"/> elements after row
        ///     <c>j - 1</c>'s.</param>
        /// <param name="stride">The distance between two rows' slices, in elements.</param>
        /// <param name="n">The elements of each slice.</param>
        /// <param name="acc">The running values: read as the chains' entering values, overwritten with their new ones.</param>
        /// <param name="rows">Number of rows, 1 to <see cref="StreamProductChains"/>.</param>
        /// <remarks>A chain that is or turns NaN is computed again from its entering value in NumPy's exact loop, which returns
        ///     a NaN that was there already unchanged.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void ContinueRowProducts<T>(T* x, long stride, long n, T* acc, int rows)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (rows < StreamProductChains)
            {
                for (int j = 0; j < rows; j++)
                    acc[j] = ContinueProduct(x + j * stride, n, acc[j]);
                return;
            }

            T* p1 = x + stride, p2 = p1 + stride, p3 = p2 + stride, p4 = p3 + stride, p5 = p4 + stride, p6 = p5 + stride, p7 = p6 + stride;
            T c0 = acc[0], c1 = acc[1], c2 = acc[2], c3 = acc[3], c4 = acc[4], c5 = acc[5], c6 = acc[6], c7 = acc[7];
            for (long i = 0; i < n; i++)
            {
                c0 *= x[i]; c1 *= p1[i]; c2 *= p2[i]; c3 *= p3[i];
                c4 *= p4[i]; c5 *= p5[i]; c6 *= p6[i]; c7 *= p7[i];
            }

            // acc still holds the entering values, which the exact loop restarts a NaN chain from.
            acc[0] = T.IsNaN(c0) ? NumPyMultiplyLoops.ReduceRun(acc[0], x, 1, n) : c0;
            acc[1] = T.IsNaN(c1) ? NumPyMultiplyLoops.ReduceRun(acc[1], p1, 1, n) : c1;
            acc[2] = T.IsNaN(c2) ? NumPyMultiplyLoops.ReduceRun(acc[2], p2, 1, n) : c2;
            acc[3] = T.IsNaN(c3) ? NumPyMultiplyLoops.ReduceRun(acc[3], p3, 1, n) : c3;
            acc[4] = T.IsNaN(c4) ? NumPyMultiplyLoops.ReduceRun(acc[4], p4, 1, n) : c4;
            acc[5] = T.IsNaN(c5) ? NumPyMultiplyLoops.ReduceRun(acc[5], p5, 1, n) : c5;
            acc[6] = T.IsNaN(c6) ? NumPyMultiplyLoops.ReduceRun(acc[6], p6, 1, n) : c6;
            acc[7] = T.IsNaN(c7) ? NumPyMultiplyLoops.ReduceRun(acc[7], p7, 1, n) : c7;
        }
    }
}
