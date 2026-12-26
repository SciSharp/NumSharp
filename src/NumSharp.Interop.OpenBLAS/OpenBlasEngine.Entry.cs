using System;
using NumSharp;
using NumSharp.Backends;
using System.Numerics;
using NumSharp.Utilities;

namespace NumSharp.Interop.OpenBLAS
{
    public static unsafe partial class OpenBlasEngine
    {
        /// <summary>
        ///     Parity entry point for the 2-D core of <c>np.matmul</c> (and of every batch element of
        ///     a stacked matmul): mirrors <c>@TYPE@_matmul</c> and writes into <paramref name="result"/>.
        /// </summary>
        /// <param name="left">The left matrix.</param>
        /// <param name="right">The right matrix.</param>
        /// <param name="result">The product's array, whose dtype is the product's.</param>
        /// <returns>False when the parity backend is off or cannot service this input.</returns>
        internal static bool TryMatmul2D(NDArray left, NDArray right, NDArray result)
        {
            if (!OpenBlasNative.IsLoaded)
                return false;

            var typeCode = result.GetTypeCode;
            if (!IsSupported(typeCode))
                return false;

            if (left.Shape.NDim != 2 || right.Shape.NDim != 2 || result.Shape.NDim != 2)
                return false;

            NDArray a = null, b = null;
            try
            {
                a = AsCommon(left, typeCode);
                b = AsCommon(right, typeCode);

                if (typeCode == NPTypeCode.Single)
                    Matmul2D<float, SingleBlas>(a, b, result);
                else if (typeCode == NPTypeCode.Double)
                    Matmul2D<double, DoubleBlas>(a, b, result);
                else
                    Matmul2D<Complex, ComplexBlas>(a, b, result);

                return true;
            }
            finally
            {
                Release(a, left);
                Release(b, right);
                GC.KeepAlive(result);   // written through its address, like the operands are read
            }
        }

        /// <summary>
        ///     Parity entry point for a STACKED <c>np.matmul</c>: mirrors <c>@TYPE@_matmul</c>'s
        ///     OUTER loop, which builds its route decision and scratch buffers from <c>steps[]</c>
        ///     ONCE and reuses them for every element of the stack.
        /// </summary>
        /// <remarks>
        ///     Bit-identical to running <see cref="TryMatmul2D"/> per batch element — the plan is a
        ///     pure function of the trailing strides and dims, which do not vary across a stack, so
        ///     the same plan and the same <see cref="MatmulCore{T,TOps}"/> call happen either way.
        ///     What changes is that the plan (and any native scratch allocation behind it) is built
        ///     once rather than per element.
        /// </remarks>
        /// <returns>False when the parity backend is off or cannot service this input.</returns>
        internal static bool TryMatmulBatched(NDArray left, NDArray right, NDArray result)
        {
            if (!OpenBlasNative.IsLoaded)
                return false;

            var typeCode = result.GetTypeCode;
            if (!IsSupported(typeCode))
                return false;

            // Deliberately NOT AsCommon here: an operand of a different dtype would have to be
            // materialised for the WHOLE stack, and a broadcast one expands to the full batch while
            // it is at it. The per-element path casts one small matrix at a time; let it.
            if (left.GetTypeCode != typeCode || right.GetTypeCode != typeCode)
                return false;

            var ls = left.Shape;
            var rs = right.Shape;
            var cs = result.Shape;
            int nd = cs.NDim;
            if (nd < 3 || ls.NDim != nd || rs.NDim != nd)
                return false;

            // The engine broadcasts the stack dims before calling, so they must already agree.
            for (int i = 0; i < nd - 2; i++)
                if (ls.dimensions[i] != cs.dimensions[i] || rs.dimensions[i] != cs.dimensions[i])
                    return false;

            long dm = ls.dimensions[nd - 2], dn = ls.dimensions[nd - 1], dp = rs.dimensions[nd - 1];
            if (rs.dimensions[nd - 2] != dn || cs.dimensions[nd - 2] != dm || cs.dimensions[nd - 1] != dp)
                return false;

            // Zero-sized extents go back to the engine. Two reasons, and both matter:
            // NumPy's own @TYPE@_matmul excludes any zero dim from its blas routes (it is the
            // `anyZeroDim` arm of the noblas fallback), so claiming them here would not be the
            // faithful port; and NumSharp's per-element loop currently THROWS on them, so
            // answering would make `np.matmul` succeed or fail depending on whether this package
            // happens to be installed. A backend may change which implementation runs and how fast
            // — never whether the call works. (The engine-side defect is real and separate: see
            // OpenBugs — np.matmul(zeros((0,3,4)), zeros((0,4,5))) should be shape (0,3,5).)
            if (dm == 0 || dn == 0 || dp == 0)
                return false;

            for (int i = 0; i < nd - 2; i++)
                if (cs.dimensions[i] == 0)
                    return false;

            if (typeCode == NPTypeCode.Single)
                MatmulBatched<float, SingleBlas>(left, right, result, dm, dn, dp);
            else if (typeCode == NPTypeCode.Double)
                MatmulBatched<double, DoubleBlas>(left, right, result, dm, dn, dp);
            else
                MatmulBatched<Complex, ComplexBlas>(left, right, result, dm, dn, dp);

            return true;
        }

        private static void MatmulBatched<T, TOps>(NDArray left, NDArray right, NDArray result,
            long dm, long dn, long dp)
            where T : unmanaged, INumberBase<T>
            where TOps : struct, IBlasType<T>
        {
            var ls = left.Shape;
            var rs = right.Shape;
            var cs = result.Shape;
            int nd = cs.NDim;
            int nb = nd - 2;

            long is1M = ls.strides[nd - 2], is1N = ls.strides[nd - 1];
            long is2N = rs.strides[nd - 2], is2P = rs.strides[nd - 1];
            long osM = cs.strides[nd - 2], osP = cs.strides[nd - 1];

            long count = 1;
            for (int i = 0; i < nb; i++)
                count *= cs.dimensions[i];

            if (count == 0 || cs.size == 0)
                return;

            // ONE plan for the whole stack — this is the hoist.
            var plan = BuildMatmulPlan<T>(is1M, is1N, is2N, is2P, osM, osP, dm, dn, dp);
            try
            {
                T* p1 = (T*)left.Address + ls.offset;
                T* p2 = (T*)right.Address + rs.offset;
                T* po = (T*)result.Address + cs.offset;

                var coord = new long[nb];
                for (long e = 0; e < count; e++)
                {
                    long o1 = 0, o2 = 0, oo = 0;
                    for (int i = 0; i < nb; i++)
                    {
                        o1 += coord[i] * ls.strides[i];
                        o2 += coord[i] * rs.strides[i];
                        oo += coord[i] * cs.strides[i];
                    }

                    MatmulCore<T, TOps>(ref plan, p1 + o1, is1M, is1N, p2 + o2, is2N, is2P,
                        po + oo, osM, osP, dm, dn, dp);

                    // C-order odometer over the stack dims, last axis fastest.
                    for (int i = nb - 1; i >= 0; i--)
                    {
                        if (++coord[i] < cs.dimensions[i])
                            break;

                        coord[i] = 0;
                    }
                }
            }
            finally
            {
                FreeMatmulPlan(ref plan);
            }
        }

        private static void Matmul2D<T, TOps>(NDArray left, NDArray right, NDArray result)
            where T : unmanaged, INumberBase<T>
            where TOps : struct, IBlasType<T>
        {
            var a = AsMat<T>(left);
            var b = AsMat<T>(right);
            var c = AsMat<T>(result);

            long dm = a.D0, dn = a.D1, dp = b.D1;
            var plan = BuildMatmulPlan<T>(a.S0, a.S1, b.S0, b.S1, c.S0, c.S1, dm, dn, dp);
            try
            {
                MatmulCore<T, TOps>(ref plan, a.Data, a.S0, a.S1, b.Data, b.S0, b.S1,
                    c.Data, c.S0, c.S1, dm, dn, dp);
            }
            finally
            {
                FreeMatmulPlan(ref plan);
            }
        }

        /// <summary>
        ///     Parity entry point for <c>np.dot</c>: mirrors <c>PyArray_MatrixProduct2</c> — the
        ///     cblas dispatcher for float/double operands of at most 2 dimensions, and the
        ///     <c>dotfunc</c>-per-output-element iterator route for anything higher.
        /// </summary>
        /// <param name="left">The left operand.</param>
        /// <param name="right">The right operand.</param>
        /// <param name="result">The product (a new array), or null when it declines.</param>
        /// <returns>False when the parity backend is off or cannot service this input.</returns>
        internal static bool TryDot(NDArray left, NDArray right, out NDArray result)
        {
            result = null;
            if (!OpenBlasNative.IsLoaded)
                return false;

            var typeCode = np._FindCommonArrayType(left.GetTypeCode, right.GetTypeCode);
            if (!IsSupported(typeCode))
                return false;

            NDArray a = null, b = null;
            try
            {
                a = AsCommon(left, typeCode);
                b = AsCommon(right, typeCode);

                // HAVE_CBLAS branch of PyArray_MatrixProduct2 — only for ndim <= 2.
                if (a.Shape.NDim <= 2 && b.Shape.NDim <= 2)
                {
                    if (typeCode == NPTypeCode.Single)
                        return TryDot2D<float, SingleBlas>(a, b, out result);
                    if (typeCode == NPTypeCode.Double)
                        return TryDot2D<double, DoubleBlas>(a, b, out result);
                    return TryDot2D<Complex, ComplexBlas>(a, b, out result);
                }

                if (a.Shape.NDim == 0 || b.Shape.NDim == 0)
                    return false; // np.multiply — exact either way, leave it to the engine

                if (typeCode == NPTypeCode.Single)
                    return TryDotND<float, SingleBlas>(a, b, out result);
                if (typeCode == NPTypeCode.Double)
                    return TryDotND<double, DoubleBlas>(a, b, out result);
                return TryDotND<Complex, ComplexBlas>(a, b, out result);
            }
            finally
            {
                Release(a, left);
                Release(b, right);
            }
        }

        /// <summary>
        ///     Port of the generic (non-cblas) tail of <c>PyArray_MatrixProduct2</c>
        ///     (multiarraymodule.c): for operands above 2-D, NumPy does NOT call gemm — it walks
        ///     every (row of a, column-plane of b) pair and calls the dtype's <c>dotfunc</c>, i.e.
        ///     the double-accumulating chunked <c>cblas_?dot</c>. Reproducing that is the only way
        ///     the N-D <c>np.dot</c> matches, since gemm and <c>?dot</c> round differently.
        /// </summary>
        private static bool TryDotND<T, TOps>(NDArray ap1, NDArray ap2, out NDArray result)
            where T : unmanaged, INumberBase<T>
            where TOps : struct, IBlasType<T>
        {
            result = null;
            var ops = default(TOps);

            var s1 = ap1.Shape;
            var s2 = ap2.Shape;
            int nd1 = s1.NDim, nd2 = s2.NDim;
            long l = s1.dimensions[nd1 - 1];
            int matchDim = nd2 > 1 ? nd2 - 2 : 0;
            if (s2.dimensions[matchDim] != l)
                return false;

            int nd = nd1 + nd2 - 2;
            var dimensions = new long[Math.Max(nd, 1)];
            int j = 0;
            for (int i = 0; i < nd1 - 1; i++)
                dimensions[j++] = s1.dimensions[i];
            for (int i = 0; i < nd2 - 2; i++)
                dimensions[j++] = s2.dimensions[i];
            if (nd2 > 1)
                dimensions[j++] = s2.dimensions[nd2 - 1];

            long is1 = s1.strides[nd1 - 1];
            long is2 = s2.strides[matchDim];

            var outShape = nd == 0 ? Shape.Scalar : new Shape(SubArray(dimensions, nd), copy: false);
            // fillZeros:false: the dot loop below writes every output cell (the empty-operand case has its own Zero).
            var outBuf = new NDArray(InfoOf<T>.NPTypeCode, outShape, fillZeros: false);
            result = outBuf;

            T* op = (T*)outBuf.Address + outBuf.Shape.offset;
            if (outShape.size == 0)
                return true;

            if (s1.size == 0 && s2.size == 0)
            {
                Zero(op, outShape.size);
                return true;
            }

            T* p1 = (T*)ap1.Address + s1.offset;
            T* p2 = (T*)ap2.Address + s2.offset;

            // PyArray_IterAllButAxis: every coordinate of the operand except the contracted axis,
            // in C order of the remaining axes.
            var it1 = new AxisSkippingIterator(s1, nd1 - 1);
            var it2 = new AxisSkippingIterator(s2, matchDim);

            for (long i = 0; i < it1.Count; i++)
            {
                long off1 = it1.OffsetAt(i);
                for (long k = 0; k < it2.Count; k++, op++)
                    ops.Dot(p1 + off1, is1, p2 + it2.OffsetAt(k), is2, op, l);
            }

            return true;
        }

        /// <summary>
        ///     Walks every coordinate of a shape except one axis, yielding the element offset of each
        ///     — NumPy's <c>PyArray_IterAllButAxis</c>, resolved by index so the two nested walks stay
        ///     independent (the inner one restarts for every outer step).
        /// </summary>
        private readonly struct AxisSkippingIterator
        {
            private readonly long[] _dims;
            private readonly long[] _strides;

            public readonly long Count;

            public AxisSkippingIterator(Shape shape, int skipAxis)
            {
                int nd = shape.NDim;
                int n = Math.Max(nd - 1, 0);
                _dims = new long[n];
                _strides = new long[n];
                long count = 1;
                int j = 0;
                for (int i = 0; i < nd; i++)
                {
                    if (i == skipAxis)
                        continue;

                    _dims[j] = shape.dimensions[i];
                    _strides[j] = shape.strides[i];
                    count *= _dims[j];
                    j++;
                }

                Count = count;
            }

            /// <summary>The element offset of the <paramref name="index"/>-th coordinate (C order).</summary>
            public long OffsetAt(long index)
            {
                long offset = 0;
                for (int i = _dims.Length - 1; i >= 0; i--)
                {
                    long dim = _dims[i];
                    if (dim == 0)
                        return 0;

                    long coord = index % dim;
                    index /= dim;
                    offset += coord * _strides[i];
                }

                return offset;
            }
        }
    }
}
