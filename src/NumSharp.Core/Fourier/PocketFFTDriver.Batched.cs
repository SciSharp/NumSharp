using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Unmanaged.Pooling;
using NumSharp.Fourier;

// =============================================================================
// The driver's batched runners: numpy's vectorized pocketfft path (_pocketfft_umath.cpp fft_loop / rfft_impl /
// irfft_loop call pocketfft::c2c / r2c / c2r, whose general_nd / general_r2c / general_c2r run VLEN lines at a time)
// on NumSharp's batched engine (FftBatch<TS>, Vector<TS>.Count lines per register).
//
// Per group of Vector<TS>.Count lines: gather every line's points into the lane-interleaved buffer (element k of line
// j at lane j of register k, zero-padded past the input length and in the lanes of a short last group), transform the
// group through the cached plan's ExecBatch, scatter each line back. The engine is bit-identical to the scalar engine
// per line (PocketFFT.Batch.*.cs), so a batched call returns the bytes the per-line runners return; NaN payloads and
// signs are the only exception, which the FFT contract leaves open as numpy's own builds do (the oracle's BitDiff
// tokenizes NaN for every FFT op).
//
// Moving the lines is a large part of the cost once the transform itself runs Vector<T>.Count lines per instruction,
// so the gathers and scatters come in two forms:
//   * side by side: lines whose starts are consecutive elements (the column pass of a C-ordered array, where element k
//     of every line sits in one row). Element k of a group is then one contiguous run, moved by a single interleaved
//     complex load / store (or a plain vector load / store for real data). Several groups are gathered per sweep over
//     the rows (a "sweep" of up to MaxSweepGroups groups within SweepBytes of buffers): one walk down the rows then reads
//     several cache lines per row in one contiguous run instead of one cache line per row per group, which is what makes
//     a column pass over an array larger than the caches latency-bound.
//   * lane by lane: everything else (rows, strided or transposed views, broadcast reads, a short last group, the float
//     engine's narrowing reads). The walk is element-major - element k of every line of the group, then element k + 1 -
//     so each line is read front to back as its own stream and the batch buffer is written in order.
// =============================================================================

namespace NumSharp
{
    public static unsafe partial class PocketFFTDriver
    {
        /// <summary>
        ///     Test hook: true sends every transform on this thread through the per-line scalar runners, so a test can hold
        ///     the batched result against the scalar one in one process. Thread-static: parallel tests never see it.
        /// </summary>
        [ThreadStatic] internal static bool DisableBatchedRun;

        /// <summary>
        ///     Test hook: the transforms on this thread that ran batched, so a test can prove the batched route engaged (a
        ///     transform that ran per line leaves it unchanged). Thread-static, like <see cref="DisableBatchedRun"/>.
        /// </summary>
        [ThreadStatic] internal static long BatchedRuns;

        /// <summary>
        ///     Test hook: the side-by-side sweeps on this thread (gathers and scatters that moved one or more whole groups
        ///     as contiguous runs), so a test can prove the fast form engaged for a layout.
        /// </summary>
        [ThreadStatic] internal static long SideBySideSweeps;

        /// <summary>
        ///     Test hook: true moves side-by-side lines lane by lane like any other layout, so a test can hold the sweeps
        ///     against the lane-by-lane movers (the same bytes) and a probe can time both in one process. Thread-static.
        /// </summary>
        [ThreadStatic] internal static bool DisableSweeps;

        /// <summary>
        ///     The largest buffer, in bytes, a batched transform takes for one group (its lane-interleaved lines plus the
        ///     plan's scratch). A longer transform runs per line: its batch would hold <see cref="Vector{T}.Count"/> times
        ///     the memory of one line for no gain once a single line outgrows the caches.
        /// </summary>
        private const long MaxBatchBytes = 64L * 1024 * 1024;

        /// <summary>
        ///     The group buffers one side-by-side sweep may fill, in bytes: a quarter of a 1 MB L2 (the Xeons the official
        ///     numbers come from; an eighth of the i9's 2 MB), so the gathered groups are still cached when each is
        ///     transformed and when the sweep scatters them back. Timed interleaved on the i9 (2026-12-14): 256 KiB was as
        ///     fast as or faster than 512 KiB and 1 MiB on every 316^2 / 1000^2 2-D transform (1000^2 column pass 3.07 ms
        ///     against 3.33 ms at 1 MiB) - a 1000-point group is 64 KB, so a sweep still reads four cache lines per row.
        /// </summary>
        private const long SweepBytes = 256L * 1024;

        /// <summary>
        ///     Test and probe hook: a positive value replaces <see cref="SweepBytes"/> on this thread, so a probe can time
        ///     sweep budgets against each other in one process (the bytes do not depend on it). Thread-static.
        /// </summary>
        [ThreadStatic] private static long SweepBytesOverride;

        /// <summary>
        ///     The most groups one side-by-side sweep moves (short lines would otherwise fit dozens of groups in
        ///     <see cref="SweepBytes"/>): 16 groups of four complex128 lines read a contiguous kilobyte per row, past which
        ///     longer runs stop paying.
        /// </summary>
        private const int MaxSweepGroups = 16;

        /// <summary>
        ///     Whether a transform of <paramref name="lanes"/> lines runs batched: the host vectorizes
        ///     <see cref="Vector{T}"/> (more than one line per register), there are at least two lines (numpy batches from
        ///     VLEN lines; a padded group of two already costs less than two scalar lines here), and the group's buffer
        ///     stays within <see cref="MaxBatchBytes"/>.
        /// </summary>
        /// <param name="width">Lines per register for the transform's precision (<see cref="FftLaneWidth"/>).</param>
        /// <param name="lanes">The number of lines.</param>
        /// <param name="batchBytes">One group's buffer size in bytes.</param>
        /// <returns>True to run the batched runner.</returns>
        private static bool UseBatched(int width, long lanes, long batchBytes)
            => !DisableBatchedRun && width > 1 && lanes >= 2 && batchBytes <= MaxBatchBytes;

        /// <summary>
        ///     The bytes one group of a batched complex transform of <paramref name="plan"/> takes: the lines (one element
        ///     of <see cref="FftBatch{TS}.C"/> per point) and the plan's scratch.
        /// </summary>
        /// <typeparam name="TS">The precision.</typeparam>
        /// <param name="plan">The cached plan.</param>
        /// <returns>The buffer size in bytes.</returns>
        private static long ComplexBatchBytes<TS>(IBatchedComplexPlan<TS> plan) where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            => (plan.Length + plan.BatchScratchLength) * sizeof(FftBatch<TS>.C);

        /// <summary>
        ///     The bytes one group of a batched real transform of <paramref name="plan"/> takes: the lines (one lane
        ///     register per point) and the plan's scratch.
        /// </summary>
        /// <typeparam name="TS">The precision.</typeparam>
        /// <param name="plan">The cached plan.</param>
        /// <returns>The buffer size in bytes.</returns>
        private static long RealBatchBytes<TS>(IBatchedRealPlan<TS> plan) where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            => plan.Length * sizeof(Vector<TS>) + plan.BatchScratchLength * sizeof(FftBatch<TS>.C);

        /// <summary>
        ///     How many groups the runner collects at once: more than one only when lines can sit side by side (the
        ///     innermost dimension other than the axis has a unit stride in the operand or the output) and the side-by-side
        ///     loads apply (double precision), bounded by <see cref="SweepBytes"/> and <see cref="MaxSweepGroups"/>.
        ///     Collecting several groups of lines that are not side by side would only push the buffers out of L1 between
        ///     a group's gather and its transform.
        /// </summary>
        /// <typeparam name="TS">The engine's precision.</typeparam>
        /// <param name="groupBytes">One group's line buffer, in bytes.</param>
        /// <param name="ndim">The number of dimensions.</param>
        /// <param name="ax">The transform axis.</param>
        /// <param name="inStrides">The operand's strides, in elements.</param>
        /// <param name="outStrides">The output's strides, in elements.</param>
        /// <returns>The groups per collection, at least 1.</returns>
        private static int SweepGroups<TS>(long groupBytes, int ndim, int ax, long[] inStrides, long[] outStrides)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            if (typeof(TS) != typeof(double))
                return 1;
            int inner = ndim - 1;
            if (inner == ax) inner--;
            if (inner < 0 || (inStrides[inner] != 1 && outStrides[inner] != 1))
                return 1;
            long fit = (SweepBytesOverride > 0 ? SweepBytesOverride : SweepBytes) / groupBytes;
            return fit <= 1 ? 1 : (int)Math.Min(fit, MaxSweepGroups);
        }

        /// <summary>
        ///     Collects the next lines, up to <paramref name="cap"/>: their input and output base offsets, in the
        ///     all-but-axis order of the per-line runners (rightmost non-axis dimension fastest), advancing the odometer
        ///     past them.
        /// </summary>
        /// <param name="cap">The most lines to collect.</param>
        /// <param name="left">Lines not yet collected; decreased by the number collected.</param>
        /// <param name="idx">The odometer (one index per dimension; the axis entry stays 0).</param>
        /// <param name="dims">The operand's dimensions (the odometer's bounds; the axis is skipped).</param>
        /// <param name="ndim">The number of dimensions.</param>
        /// <param name="ax">The transform axis.</param>
        /// <param name="inStrides">The operand's strides, in elements.</param>
        /// <param name="outStrides">The output's strides, in elements.</param>
        /// <param name="inBase">The next line's operand offset; advanced.</param>
        /// <param name="outBase">The next line's output offset; advanced.</param>
        /// <param name="inB">Receives the lines' operand offsets.</param>
        /// <param name="outB">Receives the lines' output offsets.</param>
        /// <returns>The number of lines collected, between 1 and <paramref name="cap"/>.</returns>
        private static int NextLines(int cap, ref long left, long[] idx, long[] dims, int ndim, int ax,
            long[] inStrides, long[] outStrides, ref long inBase, ref long outBase, long* inB, long* outB)
        {
            int got = left >= cap ? cap : (int)left;
            for (int j = 0; j < got; j++)
            {
                inB[j] = inBase;
                outB[j] = outBase;
                // Advance only while lines remain: past the last line the odometer would wrap to the first.
                if (--left > 0)
                    Advance(idx, ndim, ax, dims, inStrides, outStrides, ref inBase, ref outBase);
            }
            return got;
        }

        /// <summary>Advances both offsets along the batch axes, rightmost non-transform axis first.</summary>
        /// <param name="idx">The odometer.</param>
        /// <param name="ndim">The number of dimensions.</param>
        /// <param name="ax">The transform axis, skipped.</param>
        /// <param name="dims">The dimensions.</param>
        /// <param name="inStrides">The operand's strides, in elements.</param>
        /// <param name="outStrides">The output's strides, in elements.</param>
        /// <param name="inBase">The operand offset, advanced.</param>
        /// <param name="outBase">The output offset, advanced.</param>
        private static void Advance(long[] idx, int ndim, int ax, long[] dims,
            long[] inStrides, long[] outStrides, ref long inBase, ref long outBase)
        {
            for (int d = ndim - 1; d >= 0; d--)
            {
                if (d == ax) continue;
                idx[d]++;
                inBase += inStrides[d];
                outBase += outStrides[d];
                if (idx[d] < dims[d]) return;
                idx[d] = 0;
                inBase -= dims[d] * inStrides[d];
                outBase -= dims[d] * outStrides[d];
            }
        }

        /// <summary>
        ///     True when the <paramref name="count"/> lines start at consecutive elements (line <c>j</c> at
        ///     <c>offsets[0] + j</c>): then element <c>k</c> of all of them is one contiguous run.
        /// </summary>
        /// <param name="offsets">The lines' offsets, in elements.</param>
        /// <param name="count">How many lines to check.</param>
        /// <returns>True for side-by-side lines.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool SideBySide(long* offsets, int count)
        {
            long first = offsets[0];
            for (int j = 1; j < count; j++)
                if (offsets[j] != first + j) return false;
            return true;
        }

        /// <summary>
        ///     The length of the run of side-by-side whole groups starting at group <paramref name="g0"/>: groups
        ///     <c>g0 .. g0 + run - 1</c> whose lines are all consecutive elements, so one sweep can move them. 0 when group
        ///     <paramref name="g0"/> itself is not side by side, or when the engine's precision has no side-by-side form.
        /// </summary>
        /// <typeparam name="TS">The engine's precision (only double reads and writes complex128 / float64 runs directly).</typeparam>
        /// <param name="offsets">The collected lines' offsets.</param>
        /// <param name="g0">The first group.</param>
        /// <param name="full">The number of whole groups collected.</param>
        /// <param name="w">The register width (lines per group).</param>
        /// <returns>The run's length in groups.</returns>
        private static int SideBySideRun<TS>(long* offsets, int g0, int full, int w)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            if (typeof(TS) != typeof(double) || DisableSweeps || !SideBySide(offsets + g0 * w, w))
                return 0;
            long first = offsets[g0 * w];
            int g = g0 + 1;
            while (g < full && offsets[g * w] == first + (long)(g - g0) * w && SideBySide(offsets + g * w, w))
                g++;
            return g - g0;
        }

        // ================================ complex -> complex ================================

        /// <summary>
        ///     The batched form of <see cref="RunC2C"/> / <see cref="RunC2CF"/>: every line along the axis cropped or
        ///     zero-padded to <paramref name="n"/> points and transformed, <see cref="Vector{T}.Count"/> lines at a time.
        /// </summary>
        /// <typeparam name="TS">The engine's precision: double, or float for numpy's complex64 loop (the complex128 operand
        ///     narrowed on read, the result widened on write, as the per-line runner does).</typeparam>
        /// <param name="plan">The cached plan of length <paramref name="n"/>.</param>
        /// <param name="src">The complex128 operand.</param>
        /// <param name="result">The complex128 output (may be <paramref name="src"/> itself: every collected line is read
        ///     whole before any is written, and collections never share a line).</param>
        /// <param name="ax">The transform axis.</param>
        /// <param name="ndim">The number of dimensions.</param>
        /// <param name="n">The transform and output length.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="inAxisStride">The operand's stride along the axis, in elements.</param>
        /// <param name="outAxisStride">The output's stride along the axis, in elements.</param>
        /// <param name="inStrides">The operand's strides, in elements.</param>
        /// <param name="outStrides">The output's strides, in elements.</param>
        /// <param name="inBase0">The first line's operand offset.</param>
        /// <param name="outBase0">The first line's output offset.</param>
        /// <param name="lanes">The number of lines.</param>
        /// <param name="fwd">The direction.</param>
        /// <param name="fct">The normalization factor.</param>
        private static void RunC2CBatched<TS, TIn, TOut>(IBatchedComplexPlan<TS> plan, NDArray src, NDArray result, int ax, int ndim,
            long n, long nin, long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, bool fwd, TS fct)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            where TIn : unmanaged where TOut : unmanaged
        {
            int w = Vector<TS>.Count;
            long ncopy = nin <= n ? nin : n;
            long groupBytes = n * sizeof(FftBatch<TS>.C);
            int groupsPer = SweepGroups<TS>(groupBytes, ndim, ax, inStrides, outStrides);
            long linesBytes = groupsPer * groupBytes;
            long bytes = linesBytes + plan.BatchScratchLength * sizeof(FftBatch<TS>.C);
            // One pooled buffer per call (the groups' lines, then the plan's scratch), 64-byte aligned from a page up; the
            // scalar engine rents its scratch per line instead.
            byte* mem = (byte*)SizeBucketedBufferPool.Take(bytes);
            try
            {
                FftBatch<TS>.C* bufs = (FftBatch<TS>.C*)mem;
                FftBatch<TS>.C* scratch = (FftBatch<TS>.C*)(mem + linesBytes);
                TIn* ip = (TIn*)src.Address;
                TOut* op = (TOut*)result.Address;
                int cap = groupsPer * w;
                long* inB = stackalloc long[cap];
                long* outB = stackalloc long[cap];
                long[] dims = src.Shape.dimensions;
                long[] idx = new long[ndim];
                long inBase = inBase0, outBase = outBase0, left = lanes;
                while (left > 0)
                {
                    int got = NextLines(cap, ref left, idx, dims, ndim, ax, inStrides, outStrides, ref inBase, ref outBase, inB, outB);
                    int full = got / w, tail = got - full * w, groups = full + (tail > 0 ? 1 : 0);

                    // Gather: runs of side-by-side groups in one sweep each, any other group lane by lane, the short last
                    // group (padded with zero lanes) lane by lane.
                    if (typeof(TIn) == typeof(Complex))
                    {
                        Complex* ipWide = (Complex*)ip;
                        for (int g = 0; g < full;)
                        {
                            int run = SideBySideRun<TS>(inB, g, full, w);
                            if (run > 0) { SweepGatherComplex(bufs + g * n, ipWide + inB[g * w], run, w, ncopy, n, inAxisStride); g += run; }
                            else { GatherComplex(bufs + g * n, ipWide, inB + g * w, w, w, ncopy, n, inAxisStride); g++; }
                        }
                        if (tail > 0)
                            GatherComplex(bufs + full * n, ipWide, inB + full * w, tail, w, ncopy, n, inAxisStride);
                    }
                    else
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int active = g < full ? w : tail;
                            GatherConvertedComplex(bufs + g * n, ip, inB + g * w,
                                active, w, ncopy, n, inAxisStride);
                        }
                    }

                    // One group per collection is scattered right after its transform, so its result may stay in the
                    // scratch when the passes end there (PassAll: the same values, one copy sweep less); several groups
                    // share the scratch and keep their results in place.
                    FftBatch<TS>.C* results = bufs;
                    for (int g = 0; g < groups; g++)
                    {
                        FftBatch<TS>.C* res = plan.ExecBatch(bufs + g * n, scratch, fct, fwd, groupsPer == 1);
                        if (groupsPer == 1) results = res;
                    }

                    if (typeof(TOut) == typeof(Complex))
                    {
                        Complex* opWide = (Complex*)op;
                        for (int g = 0; g < full;)
                        {
                            int run = SideBySideRun<TS>(outB, g, full, w);
                            if (run > 0) { SweepScatterComplex(results + g * n, opWide + outB[g * w], run, w, n, outAxisStride); g += run; }
                            else { ScatterComplex(results + g * n, opWide, outB + g * w, w, w, n, outAxisStride); g++; }
                        }
                        if (tail > 0)
                            ScatterComplex(results + full * n, opWide, outB + full * w, tail, w, n, outAxisStride);
                    }
                    else
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int active = g < full ? w : tail;
                            ScatterConvertedComplex(results + g * n, op, outB + g * w,
                                active, w, n, outAxisStride);
                        }
                    }
                }
            }
            finally
            {
                SizeBucketedBufferPool.Return((IntPtr)mem, bytes);
            }
            BatchedRuns++;
        }

        /// <summary>
        ///     Gathers <paramref name="groups"/> groups of side-by-side complex128 lines in one walk down the elements:
        ///     element <c>k</c> of group <c>g</c>'s lines is the run of <paramref name="w"/> complex values at
        ///     <c>p0 + k * s + g * w</c>, split by one interleaved load into group <c>g</c>'s buffer; points past
        ///     <paramref name="ncopy"/> are zeroed.
        /// </summary>
        /// <typeparam name="TS">The engine's precision; only double reaches here (<see cref="SideBySideRun"/>).</typeparam>
        /// <param name="bufs">The groups' buffers, <paramref name="n"/> elements each, back to back.</param>
        /// <param name="p0">The first line's first element.</param>
        /// <param name="groups">The number of groups.</param>
        /// <param name="w">The register width.</param>
        /// <param name="ncopy">The points read per line.</param>
        /// <param name="n">The transform length.</param>
        /// <param name="s">The operand's axis stride, in elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void SweepGatherComplex<TS>(FftBatch<TS>.C* bufs, Complex* p0, int groups, int w, long ncopy, long n, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var row = (double*)p0;
            long step = 2 * s, groupStep = 2L * w;
            for (long k = 0; k < ncopy; k++, row += step)
            {
                double* q = row;
                FftBatch<TS>.C* b = bufs + k;
                for (int g = 0; g < groups; g++, q += groupStep, b += n)
                    FftLanes<TS>.LoadInterleaved((TS*)q, out b->r, out b->i);
            }
            // numpy's copy_input zero-pads past the input: the same zeros for every lane.
            for (int g = 0; g < groups; g++)
                for (long k = ncopy; k < n; k++)
                    bufs[g * n + k] = default;
            SideBySideSweeps++;
        }

        /// <summary>The inverse of <see cref="SweepGatherComplex"/>: scatters the groups' transformed lines as contiguous
        ///     runs per element.</summary>
        /// <typeparam name="TS">The engine's precision; only double reaches here.</typeparam>
        /// <param name="bufs">The groups' buffers, <paramref name="n"/> elements each, back to back.</param>
        /// <param name="p0">The first line's first output element.</param>
        /// <param name="groups">The number of groups.</param>
        /// <param name="w">The register width.</param>
        /// <param name="n">The points per line.</param>
        /// <param name="s">The output's axis stride, in elements.</param>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void SweepScatterComplex<TS>(FftBatch<TS>.C* bufs, Complex* p0, int groups, int w, long n, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var row = (double*)p0;
            long step = 2 * s, groupStep = 2L * w;
            for (long k = 0; k < n; k++, row += step)
            {
                double* q = row;
                FftBatch<TS>.C* b = bufs + k;
                for (int g = 0; g < groups; g++, q += groupStep, b += n)
                    FftLanes<TS>.StoreInterleaved((TS*)q, b->r, b->i);
            }
            SideBySideSweeps++;
        }

        /// <summary>
        ///     Gathers one group's complex lines lane by lane into the lane-interleaved buffer: element <c>k</c> of line
        ///     <c>j</c> to lane <c>j</c> of <c>buf[k]</c>, walking every line forward together (element-major); points past
        ///     <paramref name="ncopy"/> and the lanes past <paramref name="g"/> are zeroed.
        /// </summary>
        /// <typeparam name="TS">The engine's precision (float narrows each component, as the per-line runner).</typeparam>
        /// <param name="buf">The batch buffer, <paramref name="n"/> elements.</param>
        /// <param name="ip">The complex128 operand's base address.</param>
        /// <param name="inB">The group's line offsets.</param>
        /// <param name="g">The lines in the group (fewer than <paramref name="w"/> for the short last group).</param>
        /// <param name="w">The register width.</param>
        /// <param name="ncopy">The points read per line.</param>
        /// <param name="n">The transform length.</param>
        /// <param name="s">The operand's axis stride, in elements.</param>
        private static void GatherComplex<TS>(FftBatch<TS>.C* buf, Complex* ip, long* inB, int g, int w, long ncopy, long n, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            // Element k of line j: real part at scalar 2kw + j, imaginary part w later.
            var bs = (TS*)buf;
            long row = 2L * w;
            Complex** lines = stackalloc Complex*[w];
            for (int j = 0; j < g; j++) lines[j] = ip + inB[j];
            if (RowMovers<TS>(w, g, s))
            {
                // Four rows contiguous along the axis: 4x4 transposes (PocketFFTDriver.Batched.Transpose.cs).
                RowsGatherComplex4((double*)buf, lines, ncopy);
                for (long k = ncopy; k < n; k++)
                    buf[k] = default;
                return;
            }
            if (RowMovers2<TS>(w, g, s))
            {
                // The same with two lanes (128-bit Vector<T>): 2x2 transposes.
                RowsGatherComplex2((double*)buf, lines, ncopy);
                for (long k = ncopy; k < n; k++)
                    buf[k] = default;
                return;
            }
            for (long k = 0; k < ncopy; k++)
            {
                TS* re = bs + k * row;
                long off = k * s;
                for (int j = 0; j < g; j++)
                {
                    Complex v = lines[j][off];
                    re[j] = TS.CreateTruncating(v.Real);
                    re[w + j] = TS.CreateTruncating(v.Imaginary);
                }
                // A lane past the group's end is zeroed so the padded lines stay finite.
                for (int j = g; j < w; j++)
                {
                    re[j] = TS.Zero;
                    re[w + j] = TS.Zero;
                }
            }
            // numpy's copy_input zero-pads past the input: the same zeros for every lane.
            for (long k = ncopy; k < n; k++)
                buf[k] = default;
        }

        /// <summary>
        ///     Scatters one group's transformed complex lines lane by lane (element-major), dropping the padding lanes of a
        ///     short group.
        /// </summary>
        /// <typeparam name="TS">The engine's precision (float widens each component, as the per-line runner).</typeparam>
        /// <param name="buf">The batch buffer, <paramref name="n"/> elements.</param>
        /// <param name="op">The complex128 output's base address.</param>
        /// <param name="outB">The group's line offsets in the output.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="w">The register width.</param>
        /// <param name="n">The points per line.</param>
        /// <param name="s">The output's axis stride, in elements.</param>
        private static void ScatterComplex<TS>(FftBatch<TS>.C* buf, Complex* op, long* outB, int g, int w, long n, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var bs = (TS*)buf;
            long row = 2L * w;
            Complex** lines = stackalloc Complex*[w];
            for (int j = 0; j < g; j++) lines[j] = op + outB[j];
            if (RowMovers<TS>(w, g, s))
            {
                RowsScatterComplex4((double*)buf, lines, n);
                return;
            }
            if (RowMovers2<TS>(w, g, s))
            {
                RowsScatterComplex2((double*)buf, lines, n);
                return;
            }
            for (long k = 0; k < n; k++)
            {
                TS* re = bs + k * row;
                long off = k * s;
                for (int j = 0; j < g; j++)
                    lines[j][off] = new Complex(double.CreateTruncating(re[j]), double.CreateTruncating(re[w + j]));
            }
        }

        // ================================ real -> complex (rfft) ================================

        /// <summary>
        ///     The batched form of <see cref="RunR2C"/> / <see cref="RunR2CF"/>: every real line cropped or zero-padded to
        ///     <paramref name="npts"/> points, transformed forward, and its FFTPACK half-complex result unpacked into the
        ///     <c>npts / 2 + 1</c> complex outputs.
        /// </summary>
        /// <typeparam name="TS">The engine's precision: double, or float for numpy's float32 rfft loop.</typeparam>
        /// <param name="plan">The cached real plan of length <paramref name="npts"/>.</param>
        /// <param name="src">The float64 operand.</param>
        /// <param name="result">The complex128 output.</param>
        /// <param name="ax">The transform axis.</param>
        /// <param name="ndim">The number of dimensions.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="inAxisStride">The operand's stride along the axis, in elements.</param>
        /// <param name="outAxisStride">The output's stride along the axis, in elements.</param>
        /// <param name="inStrides">The operand's strides, in elements.</param>
        /// <param name="outStrides">The output's strides, in elements.</param>
        /// <param name="inBase0">The first line's operand offset.</param>
        /// <param name="outBase0">The first line's output offset.</param>
        /// <param name="lanes">The number of lines.</param>
        /// <param name="fct">The normalization factor.</param>
        private static void RunR2CBatched<TS, TIn, TOut>(IBatchedRealPlan<TS> plan, NDArray src, NDArray result, int ax, int ndim,
            long npts, long nin, long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, TS fct)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            where TIn : unmanaged where TOut : unmanaged
        {
            int w = Vector<TS>.Count;
            long ncopy = nin <= npts ? nin : npts;
            long half = (npts - 1) / 2;
            long groupBytes = npts * sizeof(Vector<TS>);
            int groupsPer = SweepGroups<TS>(groupBytes, ndim, ax, inStrides, outStrides);
            long linesBytes = groupsPer * groupBytes;
            long bytes = linesBytes + plan.BatchScratchLength * sizeof(FftBatch<TS>.C);
            byte* mem = (byte*)SizeBucketedBufferPool.Take(bytes);
            try
            {
                Vector<TS>* bufs = (Vector<TS>*)mem;
                FftBatch<TS>.C* scratch = (FftBatch<TS>.C*)(mem + linesBytes);
                TIn* ip = (TIn*)src.Address;
                TOut* op = (TOut*)result.Address;
                int cap = groupsPer * w;
                long* inB = stackalloc long[cap];
                long* outB = stackalloc long[cap];
                long[] dims = src.Shape.dimensions;
                long[] idx = new long[ndim];
                long inBase = inBase0, outBase = outBase0, left = lanes;
                while (left > 0)
                {
                    int got = NextLines(cap, ref left, idx, dims, ndim, ax, inStrides, outStrides, ref inBase, ref outBase, inB, outB);
                    int full = got / w, tail = got - full * w, groups = full + (tail > 0 ? 1 : 0);

                    if (typeof(TIn) == typeof(double))
                    {
                        double* ipWide = (double*)ip;
                        for (int g = 0; g < full;)
                        {
                            int run = SideBySideRun<TS>(inB, g, full, w);
                            if (run > 0) { SweepGatherReal(bufs + g * npts, ipWide + inB[g * w], run, w, ncopy, npts, inAxisStride); g += run; }
                            else { GatherReal(bufs + g * npts, ipWide, inB + g * w, w, w, ncopy, npts, inAxisStride); g++; }
                        }
                        if (tail > 0)
                            GatherReal(bufs + full * npts, ipWide, inB + full * w, tail, w, ncopy, npts, inAxisStride);
                    }
                    else
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int active = g < full ? w : tail;
                            GatherConvertedReal(bufs + g * npts, ip, inB + g * w,
                                active, w, ncopy, npts, inAxisStride);
                        }
                    }

                    // As in RunC2CBatched: a lone group's result may stay in the scratch.
                    Vector<TS>* results = bufs;
                    for (int g = 0; g < groups; g++)
                    {
                        Vector<TS>* res = plan.ExecBatch(bufs + g * npts, scratch, fct, true, groupsPer == 1);
                        if (groupsPer == 1) results = res;
                    }

                    if (typeof(TOut) == typeof(Complex))
                    {
                        Complex* opWide = (Complex*)op;
                        for (int g = 0; g < full;)
                        {
                            int run = SideBySideRun<TS>(outB, g, full, w);
                            if (run > 0) { SweepScatterHalfComplex(results + g * npts, opWide + outB[g * w], run, w, npts, half, outAxisStride); g += run; }
                            else { ScatterHalfComplex(results + g * npts, opWide, outB + g * w, w, w, npts, half, outAxisStride); g++; }
                        }
                        if (tail > 0)
                            ScatterHalfComplex(results + full * npts, opWide, outB + full * w, tail, w, npts, half, outAxisStride);
                    }
                    else
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int active = g < full ? w : tail;
                            ScatterConvertedHalfComplex(results + g * npts, op, outB + g * w,
                                active, w, npts, half, outAxisStride);
                        }
                    }
                }
            }
            finally
            {
                SizeBucketedBufferPool.Return((IntPtr)mem, bytes);
            }
            BatchedRuns++;
        }

        /// <summary>
        ///     Gathers <paramref name="groups"/> groups of side-by-side float64 lines in one walk down the points: point
        ///     <c>k</c> of group <c>g</c> is the run of <paramref name="w"/> doubles at <c>p0 + k * s + g * w</c>, one vector
        ///     load; points past <paramref name="ncopy"/> are zeroed.
        /// </summary>
        /// <typeparam name="TS">The engine's precision; only double reaches here.</typeparam>
        /// <param name="bufs">The groups' buffers, <paramref name="npts"/> registers each, back to back.</param>
        /// <param name="p0">The first line's first point.</param>
        /// <param name="groups">The number of groups.</param>
        /// <param name="w">The register width.</param>
        /// <param name="ncopy">The points read per line.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="s">The operand's axis stride, in elements.</param>
        private static void SweepGatherReal<TS>(Vector<TS>* bufs, double* p0, int groups, int w, long ncopy, long npts, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            double* row = p0;
            for (long k = 0; k < ncopy; k++, row += s)
            {
                double* q = row;
                Vector<TS>* b = bufs + k;
                for (int g = 0; g < groups; g++, q += w, b += npts)
                    *b = Unsafe.ReadUnaligned<Vector<TS>>(q);
            }
            for (int g = 0; g < groups; g++)
                for (long k = ncopy; k < npts; k++)
                    bufs[g * npts + k] = Vector<TS>.Zero;
            SideBySideSweeps++;
        }

        /// <summary>
        ///     Gathers one group's real lines lane by lane (element-major): point <c>k</c> of line <c>j</c> to lane
        ///     <c>j</c> of <c>buf[k]</c>, points past <paramref name="ncopy"/> and the lanes past <paramref name="g"/>
        ///     zeroed.
        /// </summary>
        /// <typeparam name="TS">The engine's precision (float narrows each point, as the per-line runner).</typeparam>
        /// <param name="buf">The batch buffer, <paramref name="npts"/> registers.</param>
        /// <param name="ip">The float64 operand's base address.</param>
        /// <param name="inB">The group's line offsets.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="w">The register width.</param>
        /// <param name="ncopy">The points read per line.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="s">The operand's axis stride, in elements.</param>
        private static void GatherReal<TS>(Vector<TS>* buf, double* ip, long* inB, int g, int w, long ncopy, long npts, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var bs = (TS*)buf;
            double** lines = stackalloc double*[w];
            for (int j = 0; j < g; j++) lines[j] = ip + inB[j];
            if (RowMovers<TS>(w, g, s))
            {
                RowsGatherReal4((double*)buf, lines, ncopy);
                for (long k = ncopy; k < npts; k++)
                    buf[k] = Vector<TS>.Zero;
                return;
            }
            if (RowMovers2<TS>(w, g, s))
            {
                RowsGatherReal2((double*)buf, lines, ncopy);
                for (long k = ncopy; k < npts; k++)
                    buf[k] = Vector<TS>.Zero;
                return;
            }
            for (long k = 0; k < ncopy; k++)
            {
                TS* d = bs + k * w;
                long off = k * s;
                for (int j = 0; j < g; j++)
                    d[j] = TS.CreateTruncating(lines[j][off]);
                for (int j = g; j < w; j++)
                    d[j] = TS.Zero;
            }
            for (long k = ncopy; k < npts; k++)
                buf[k] = Vector<TS>.Zero;
        }

        /// <summary>
        ///     Unpacks <paramref name="groups"/> groups' FFTPACK half-complex results into side-by-side complex128 outputs,
        ///     one interleaved store per output per group: <c>(R0, 0)</c>, <c>(Rk, Ik)</c>, and for an even length
        ///     <c>(R(n/2), 0)</c> — numpy's rfft_impl packing, the zero imaginary parts +0.0 as <c>new Complex(x, 0.0)</c>.
        /// </summary>
        /// <typeparam name="TS">The engine's precision; only double reaches here.</typeparam>
        /// <param name="bufs">The groups' buffers, <paramref name="npts"/> registers each, back to back.</param>
        /// <param name="p0">The first line's first output.</param>
        /// <param name="groups">The number of groups.</param>
        /// <param name="w">The register width.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="half">The complex pairs between the two real terms, <c>(npts - 1) / 2</c>.</param>
        /// <param name="s">The output's axis stride, in elements.</param>
        private static void SweepScatterHalfComplex<TS>(Vector<TS>* bufs, Complex* p0, int groups, int w, long npts, long half, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var row = (double*)p0;
            long step = 2 * s, groupStep = 2L * w;
            {
                double* q = row;
                for (int g = 0; g < groups; g++, q += groupStep)
                    FftLanes<TS>.StoreInterleaved((TS*)q, bufs[g * npts], Vector<TS>.Zero);
            }
            for (long kk = 1; kk <= half; kk++)
            {
                double* q = row + kk * step;
                Vector<TS>* b = bufs + 2 * kk - 1;
                for (int g = 0; g < groups; g++, q += groupStep, b += npts)
                    FftLanes<TS>.StoreInterleaved((TS*)q, b[0], b[1]);
            }
            if ((npts & 1) == 0)
            {
                double* q = row + (npts / 2) * step;
                for (int g = 0; g < groups; g++, q += groupStep)
                    FftLanes<TS>.StoreInterleaved((TS*)q, bufs[g * npts + npts - 1], Vector<TS>.Zero);
            }
            SideBySideSweeps++;
        }

        /// <summary>
        ///     Unpacks one group's FFTPACK half-complex results (<c>R0, R1, I1, ..., [R(n/2)]</c>) into complex outputs lane
        ///     by lane: <c>(R0, 0)</c>, <c>(Rk, Ik)</c>, and for an even length <c>(R(n/2), 0)</c>.
        /// </summary>
        /// <typeparam name="TS">The engine's precision (float widens, as the per-line runner).</typeparam>
        /// <param name="buf">The batch buffer, <paramref name="npts"/> registers.</param>
        /// <param name="op">The complex128 output's base address.</param>
        /// <param name="outB">The group's line offsets in the output.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="w">The register width.</param>
        /// <param name="npts">The transform length.</param>
        /// <param name="half">The complex pairs between the two real terms.</param>
        /// <param name="s">The output's axis stride, in elements.</param>
        private static void ScatterHalfComplex<TS>(Vector<TS>* buf, Complex* op, long* outB, int g, int w, long npts, long half, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var bs = (TS*)buf;
            Complex** lines = stackalloc Complex*[w];
            for (int j = 0; j < g; j++) lines[j] = op + outB[j];
            if (RowMovers<TS>(w, g, s))
            {
                RowsScatterHalfComplex4((double*)buf, lines, npts, half);
                return;
            }
            if (RowMovers2<TS>(w, g, s))
            {
                RowsScatterHalfComplex2((double*)buf, lines, npts, half);
                return;
            }
            for (int j = 0; j < g; j++)
                lines[j][0] = new Complex(double.CreateTruncating(bs[j]), 0.0);
            for (long kk = 1; kk <= half; kk++)
            {
                TS* re = bs + (2 * kk - 1) * w;
                long off = kk * s;
                for (int j = 0; j < g; j++)
                    lines[j][off] = new Complex(double.CreateTruncating(re[j]), double.CreateTruncating(re[w + j]));
            }
            if ((npts & 1) == 0)
            {
                TS* re = bs + (npts - 1) * w;
                long off = (npts / 2) * s;
                for (int j = 0; j < g; j++)
                    lines[j][off] = new Complex(double.CreateTruncating(re[j]), 0.0);
            }
        }

        // ================================ complex -> real (irfft) ================================

        /// <summary>
        ///     The batched form of <see cref="RunC2R"/> / <see cref="RunC2RF"/>: every line read as the non-negative half of
        ///     a Hermitian spectrum, packed into FFTPACK half-complex order, transformed backward to <paramref name="nout"/>
        ///     real points.
        /// </summary>
        /// <typeparam name="TS">The engine's precision: double, or float for numpy's complex64 irfft loop.</typeparam>
        /// <param name="plan">The cached real plan of length <paramref name="nout"/>.</param>
        /// <param name="src">The complex128 operand.</param>
        /// <param name="result">The float64 output.</param>
        /// <param name="ax">The transform axis.</param>
        /// <param name="ndim">The number of dimensions.</param>
        /// <param name="nout">The output length.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="inAxisStride">The operand's stride along the axis, in elements.</param>
        /// <param name="outAxisStride">The output's stride along the axis, in elements.</param>
        /// <param name="inStrides">The operand's strides, in elements.</param>
        /// <param name="outStrides">The output's strides, in elements.</param>
        /// <param name="inBase0">The first line's operand offset.</param>
        /// <param name="outBase0">The first line's output offset.</param>
        /// <param name="lanes">The number of lines.</param>
        /// <param name="fct">The normalization factor.</param>
        private static void RunC2RBatched<TS, TIn, TOut>(IBatchedRealPlan<TS> plan, NDArray src, NDArray result, int ax, int ndim,
            long nout, long nin, long inAxisStride, long outAxisStride, long[] inStrides, long[] outStrides,
            long inBase0, long outBase0, long lanes, TS fct)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
            where TIn : unmanaged where TOut : unmanaged
        {
            int w = Vector<TS>.Count;
            long half = (nout - 1) / 2;
            // The complex pairs read per line, as the per-line runner: at most `half`, at most what the operand holds past
            // its zero-frequency term.
            long ncopy = nin - 1; if (ncopy > half) ncopy = half; if (ncopy < 0) ncopy = 0;
            long groupBytes = nout * sizeof(Vector<TS>);
            int groupsPer = SweepGroups<TS>(groupBytes, ndim, ax, inStrides, outStrides);
            long linesBytes = groupsPer * groupBytes;
            long bytes = linesBytes + plan.BatchScratchLength * sizeof(FftBatch<TS>.C);
            byte* mem = (byte*)SizeBucketedBufferPool.Take(bytes);
            try
            {
                Vector<TS>* bufs = (Vector<TS>*)mem;
                FftBatch<TS>.C* scratch = (FftBatch<TS>.C*)(mem + linesBytes);
                TIn* ip = (TIn*)src.Address;
                TOut* op = (TOut*)result.Address;
                int cap = groupsPer * w;
                long* inB = stackalloc long[cap];
                long* outB = stackalloc long[cap];
                long[] dims = src.Shape.dimensions;
                long[] idx = new long[ndim];
                long inBase = inBase0, outBase = outBase0, left = lanes;
                while (left > 0)
                {
                    int got = NextLines(cap, ref left, idx, dims, ndim, ax, inStrides, outStrides, ref inBase, ref outBase, inB, outB);
                    int full = got / w, tail = got - full * w, groups = full + (tail > 0 ? 1 : 0);

                    if (typeof(TIn) == typeof(Complex))
                    {
                        Complex* ipWide = (Complex*)ip;
                        for (int g = 0; g < full;)
                        {
                            int run = SideBySideRun<TS>(inB, g, full, w);
                            if (run > 0) { SweepGatherHalfComplex(bufs + g * nout, ipWide + inB[g * w], run, w, nin, nout, half, ncopy, inAxisStride); g += run; }
                            else { GatherHalfComplex(bufs + g * nout, ipWide, inB + g * w, w, w, nin, nout, half, ncopy, inAxisStride); g++; }
                        }
                        if (tail > 0)
                            GatherHalfComplex(bufs + full * nout, ipWide, inB + full * w, tail, w, nin, nout, half, ncopy, inAxisStride);
                    }
                    else
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int active = g < full ? w : tail;
                            GatherConvertedHalfComplex(bufs + g * nout, ip, inB + g * w,
                                active, w, nin, nout, half, ncopy, inAxisStride);
                        }
                    }

                    // As in RunC2CBatched: a lone group's result may stay in the scratch.
                    Vector<TS>* results = bufs;
                    for (int g = 0; g < groups; g++)
                    {
                        Vector<TS>* res = plan.ExecBatch(bufs + g * nout, scratch, fct, false, groupsPer == 1);
                        if (groupsPer == 1) results = res;
                    }

                    if (typeof(TOut) == typeof(double))
                    {
                        double* opWide = (double*)op;
                        for (int g = 0; g < full;)
                        {
                            int run = SideBySideRun<TS>(outB, g, full, w);
                            if (run > 0) { SweepScatterReal(results + g * nout, opWide + outB[g * w], run, w, nout, outAxisStride); g += run; }
                            else { ScatterReal(results + g * nout, opWide, outB + g * w, w, w, nout, outAxisStride); g++; }
                        }
                        if (tail > 0)
                            ScatterReal(results + full * nout, opWide, outB + full * w, tail, w, nout, outAxisStride);
                    }
                    else
                    {
                        for (int g = 0; g < groups; g++)
                        {
                            int active = g < full ? w : tail;
                            ScatterConvertedReal(results + g * nout, op, outB + g * w,
                                active, w, nout, outAxisStride);
                        }
                    }
                }
            }
            finally
            {
                SizeBucketedBufferPool.Return((IntPtr)mem, bytes);
            }
            BatchedRuns++;
        }

        /// <summary>
        ///     Packs <paramref name="groups"/> groups of side-by-side half spectra into FFTPACK half-complex order in one walk
        ///     down the elements: the real part of the zero-frequency term, the pairs that exist (zeros past the operand),
        ///     and for an even length the real part of the Nyquist term or zero when the operand stops short of it — numpy's
        ///     irfft_loop packing, one interleaved load per element per group.
        /// </summary>
        /// <typeparam name="TS">The engine's precision; only double reaches here.</typeparam>
        /// <param name="bufs">The groups' buffers, <paramref name="nout"/> registers each, back to back.</param>
        /// <param name="p0">The first line's first element.</param>
        /// <param name="groups">The number of groups.</param>
        /// <param name="w">The register width.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="nout">The output length.</param>
        /// <param name="half">The complex pairs between the two real terms, <c>(nout - 1) / 2</c>.</param>
        /// <param name="ncopy">The pairs read from the operand.</param>
        /// <param name="s">The operand's axis stride, in elements.</param>
        private static void SweepGatherHalfComplex<TS>(Vector<TS>* bufs, Complex* p0, int groups, int w,
            long nin, long nout, long half, long ncopy, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var row = (double*)p0;
            long step = 2 * s, groupStep = 2L * w;
            Vector<TS> unusedIm;
            for (int g = 0; g < groups; g++)
            {
                Vector<TS>* b = bufs + g * nout;
                if (nin >= 1) FftLanes<TS>.LoadInterleaved((TS*)(row + g * groupStep), out b[0], out unusedIm);
                else b[0] = Vector<TS>.Zero;
            }
            if (nout > 1)
            {
                for (long kk = 1; kk <= ncopy; kk++)
                {
                    double* q = row + kk * step;
                    Vector<TS>* b = bufs + 2 * kk - 1;
                    for (int g = 0; g < groups; g++, q += groupStep, b += nout)
                        FftLanes<TS>.LoadInterleaved((TS*)q, out b[0], out b[1]);
                }
                for (int g = 0; g < groups; g++)
                {
                    Vector<TS>* b = bufs + g * nout;
                    for (long kk = ncopy + 1; kk <= half; kk++)
                    {
                        b[2 * kk - 1] = Vector<TS>.Zero;
                        b[2 * kk] = Vector<TS>.Zero;
                    }
                    if ((nout & 1) == 0)
                    {
                        if (nout / 2 >= nin) b[nout - 1] = Vector<TS>.Zero;
                        else FftLanes<TS>.LoadInterleaved((TS*)(row + (nout / 2) * step + g * groupStep), out b[nout - 1], out unusedIm);
                    }
                }
            }
            SideBySideSweeps++;
        }

        /// <summary>
        ///     Packs one group's half spectra into FFTPACK half-complex order lane by lane (element-major), with the padding
        ///     lanes of a short group zeroed throughout.
        /// </summary>
        /// <typeparam name="TS">The engine's precision (float narrows, as the per-line runner).</typeparam>
        /// <param name="buf">The batch buffer, <paramref name="nout"/> registers.</param>
        /// <param name="ip">The complex128 operand's base address.</param>
        /// <param name="inB">The group's line offsets.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="w">The register width.</param>
        /// <param name="nin">The operand's length along the axis.</param>
        /// <param name="nout">The output length.</param>
        /// <param name="half">The complex pairs between the two real terms.</param>
        /// <param name="ncopy">The pairs read from the operand.</param>
        /// <param name="s">The operand's axis stride, in elements.</param>
        private static void GatherHalfComplex<TS>(Vector<TS>* buf, Complex* ip, long* inB, int g, int w,
            long nin, long nout, long half, long ncopy, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var bs = (TS*)buf;
            if (g < w)
                // Padding lanes: zero the whole buffer first, the lines' lanes are overwritten below.
                for (long k = 0; k < nout; k++)
                    buf[k] = Vector<TS>.Zero;
            Complex** lines = stackalloc Complex*[w];
            for (int j = 0; j < g; j++) lines[j] = ip + inB[j];
            if (RowMovers<TS>(w, g, s))
            {
                // A full group: every point of every lane is written, no padding lane to clear.
                RowsGatherHalfComplex4((double*)buf, lines, nin, nout, half, ncopy);
                return;
            }
            if (RowMovers2<TS>(w, g, s))
            {
                RowsGatherHalfComplex2((double*)buf, lines, nin, nout, half, ncopy);
                return;
            }
            for (int j = 0; j < g; j++)
                bs[j] = nin >= 1 ? TS.CreateTruncating(lines[j][0].Real) : TS.Zero;
            if (nout <= 1)
                return;
            for (long kk = 1; kk <= ncopy; kk++)
            {
                TS* re = bs + (2 * kk - 1) * w;
                long off = kk * s;
                for (int j = 0; j < g; j++)
                {
                    Complex v = lines[j][off];
                    re[j] = TS.CreateTruncating(v.Real);
                    re[w + j] = TS.CreateTruncating(v.Imaginary);
                }
            }
            for (long kk = ncopy + 1; kk <= half; kk++)
            {
                buf[2 * kk - 1] = Vector<TS>.Zero;
                buf[2 * kk] = Vector<TS>.Zero;
            }
            if ((nout & 1) == 0)
            {
                TS* re = bs + (nout - 1) * w;
                long off = (nout / 2) * s;
                for (int j = 0; j < g; j++)
                    re[j] = (nout / 2 >= nin) ? TS.Zero : TS.CreateTruncating(lines[j][off].Real);
            }
        }

        /// <summary>Scatters <paramref name="groups"/> groups' real results to side-by-side float64 lines, one vector
        ///     store per point per group.</summary>
        /// <typeparam name="TS">The engine's precision; only double reaches here.</typeparam>
        /// <param name="bufs">The groups' buffers, <paramref name="nout"/> registers each, back to back.</param>
        /// <param name="p0">The first line's first output point.</param>
        /// <param name="groups">The number of groups.</param>
        /// <param name="w">The register width.</param>
        /// <param name="nout">The points per line.</param>
        /// <param name="s">The output's axis stride, in elements.</param>
        private static void SweepScatterReal<TS>(Vector<TS>* bufs, double* p0, int groups, int w, long nout, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            double* row = p0;
            for (long k = 0; k < nout; k++, row += s)
            {
                double* q = row;
                Vector<TS>* b = bufs + k;
                for (int g = 0; g < groups; g++, q += w, b += nout)
                    Unsafe.WriteUnaligned(q, *b);
            }
            SideBySideSweeps++;
        }

        /// <summary>Scatters one group's real results lane by lane (element-major), dropping the padding lanes of a short
        ///     group.</summary>
        /// <typeparam name="TS">The engine's precision (float widens, as the per-line runner).</typeparam>
        /// <param name="buf">The batch buffer, <paramref name="nout"/> registers.</param>
        /// <param name="op">The float64 output's base address.</param>
        /// <param name="outB">The group's line offsets in the output.</param>
        /// <param name="g">The lines in the group.</param>
        /// <param name="w">The register width.</param>
        /// <param name="nout">The points per line.</param>
        /// <param name="s">The output's axis stride, in elements.</param>
        private static void ScatterReal<TS>(Vector<TS>* buf, double* op, long* outB, int g, int w, long nout, long s)
            where TS : unmanaged, IBinaryFloatingPointIeee754<TS>
        {
            var bs = (TS*)buf;
            double** lines = stackalloc double*[w];
            for (int j = 0; j < g; j++) lines[j] = op + outB[j];
            if (RowMovers<TS>(w, g, s))
            {
                RowsScatterReal4((double*)buf, lines, nout);
                return;
            }
            if (RowMovers2<TS>(w, g, s))
            {
                RowsScatterReal2((double*)buf, lines, nout);
                return;
            }
            for (long k = 0; k < nout; k++)
            {
                TS* d = bs + k * w;
                long off = k * s;
                for (int j = 0; j < g; j++)
                    lines[j][off] = double.CreateTruncating(d[j]);
            }
        }
    }
}
