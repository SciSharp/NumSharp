using System;
using System.Runtime.CompilerServices;

namespace NumSharp
{
    public partial struct Shape
    {
        // Ports of NumPy's stride-permutation machinery (numpy/_core/src/multiarray/shape.c):
        // PyArray_CreateSortedStridePerm (single array) and PyArray_CreateMultiSortedStridePerm
        // (the multi-operand KEEPORDER vote PyArray_ConcatenateArrays lays its output out with).
        // Together they answer "which axis varies fastest in memory" — the full KEEPORDER
        // semantics that OrderResolver's binary C/F answer cannot express (a 3-D transpose keeps
        // its exact stride ORDER; a broadcast's stride-0 axes sort slowest). They live on Shape,
        // beside TryNocopyReshape, because they are pure dimension/stride computations — exactly
        // the concern this struct owns.
        //
        // Strides here are in ELEMENTS (NumSharp's convention; NumPy's are bytes). Every
        // comparison is a |stride| ordering WITHIN one array, so the unit scales out and the two
        // conventions produce identical permutations.

        /// <summary>
        ///     <c>PyArray_CreateSortedStridePerm</c>: axis indices sorted descending by |stride|,
        ///     equal magnitudes keeping their original axis order (NumPy's comparator tie-breaks
        ///     on the perm index — "C-order is the default in the face of ambiguity").
        /// </summary>
        private static int[] SortedStridePerm(long[] strides)
        {
            int ndim = strides.Length;
            var perm = new int[ndim];
            for (int i = 0; i < ndim; i++)
                perm[i] = i;

            // Stable insertion sort (ndim is tiny); strict '<' keeps equal-|stride| axes in
            // original order, matching the qsort comparator's perm tie-break.
            for (int i = 1; i < ndim; i++)
            {
                int ax = perm[i];
                long s = Math.Abs(strides[ax]);
                int j = i - 1;
                while (j >= 0 && Math.Abs(strides[perm[j]]) < s)
                {
                    perm[j + 1] = perm[j];
                    j--;
                }

                perm[j + 1] = ax;
            }

            return perm;
        }

        /// <summary>
        ///     Build the element strides of a freshly-allocated dense array of
        ///     <paramref name="dims"/> laid out along <paramref name="perm"/> — the allocation
        ///     step NumPy runs after either perm sort (<c>PyArray_NewLikeArray</c> KEEPORDER,
        ///     <c>PyArray_ConcatenateArrays</c>): the axis the perm ranks LAST varies fastest.
        /// </summary>
        internal static long[] StridesForPerm(long[] dims, int[] perm)
        {
            var strides = new long[dims.Length];
            long s = 1;
            for (int idim = dims.Length - 1; idim >= 0; idim--)
            {
                int iperm = perm[idim];
                strides[iperm] = s;
                s *= dims[iperm];
            }

            return strides;
        }

        /// <summary>
        ///     <c>PyArray_CreateMultiSortedStridePerm</c>: the stable insertion sort with
        ///     per-pair multi-operand ambiguity voting (KEEPORDER exactly as the NpyIter
        ///     resolves it). A size-1 axis never votes in any operand; the vote scans ALL
        ///     operands per pair and C-order wins conflicts between operands (<c>shouldswap</c>
        ///     is cleared even after the comparison stopped being ambiguous, but only ever SET
        ///     while it still is — both quirks are load-bearing and ported verbatim).
        /// </summary>
        internal static int[] MultiSortedStridePerm(Shape[] shapes, int ndim)
        {
            var perm = new int[ndim];
            for (int i = 0; i < ndim; i++)
                perm[i] = i;

            for (int i0 = 1; i0 < ndim; i0++)
            {
                int ipos = i0;
                int axJ0 = perm[i0];

                for (int i1 = i0 - 1; i1 >= 0; i1--)
                {
                    bool ambig = true, shouldSwap = false;
                    int axJ1 = perm[i1];

                    for (int k = 0; k < shapes.Length; k++)
                    {
                        ref readonly var sh = ref shapes[k];
                        if (sh.dimensions[axJ0] != 1 && sh.dimensions[axJ1] != 1)
                        {
                            if (Math.Abs(sh.strides[axJ0]) <= Math.Abs(sh.strides[axJ1]))
                                shouldSwap = false; // C-order wins conflicts, even when already decided
                            else if (ambig)
                                shouldSwap = true;  // only set swap while it's still ambiguous

                            ambig = false;
                        }
                    }

                    // Unambiguous: either shift the insertion point to i1 or stop looking.
                    if (!ambig)
                    {
                        if (shouldSwap)
                            ipos = i1;
                        else
                            break;
                    }
                }

                if (ipos != i0)
                {
                    for (int i1 = i0; i1 > ipos; i1--)
                        perm[i1] = perm[i1 - 1];
                    perm[ipos] = axJ0;
                }
            }

            return perm;
        }

        /// <summary>
        ///     The KEEPORDER shape for a fresh OWNED allocation mirroring THIS shape's memory
        ///     order (NumPy <c>PyArray_NewLikeArray</c> with <c>NPY_KEEPORDER</c> — what
        ///     <c>copy(order='K')</c>/<c>astype(order='K')</c> allocate). C-/F-contiguous
        ///     sources come back as plain C/F shapes; a 3-D transpose keeps its exact stride
        ///     order (a neither-contiguous owned array), and a broadcast's stride-0 axes sort
        ///     slowest (probed 2.4.2: copying a <c>(4, 3)</c> row-broadcast with order='K'
        ///     yields byte strides <c>(8, 32)</c> — F-contiguous).
        /// </summary>
        /// <returns>These dimensions with the strides of a dense buffer in this memory order, at offset 0; no array is shared with this
        ///     shape.</returns>
        internal readonly Shape KeepOrder()
        {
            var dims = (long[])dimensions.Clone();
            return new Shape(dims, StridesForPerm(dims, SortedStridePerm(strides)), copy: false);
        }

        /// <summary>
        ///     The layout NumPy's <c>*_like</c> functions allocate in — <c>PyArray_NewLikeArrayWithShape</c>
        ///     (<c>numpy/_core/src/multiarray/ctors.c</c>) behind <c>np.empty_like</c> / <c>zeros_like</c> /
        ///     <c>ones_like</c> / <c>full_like</c>: <c>'C'</c> and <c>'F'</c> as given; <c>'A'</c> is F when the prototype
        ///     is F-contiguous and not C-contiguous, else C; <c>'K'</c> (the default) is C for a C-contiguous prototype
        ///     or a result of another rank, F for an F-contiguous one, and otherwise the prototype's own axis order
        ///     (<c>PyArray_CreateSortedStridePerm</c>), so a transposed prototype gives a transposed result and a
        ///     broadcast one (its stride-0 axes sort innermost) gives an F result.
        /// </summary>
        /// <param name="prototype">The array whose layout is kept.</param>
        /// <param name="order">NumPy's order code (<c>C</c>, <c>F</c>, <c>A</c>, <c>K</c>, either case).</param>
        /// <param name="dims">The result's dimensions (the prototype's, or the <c>shape=</c> argument). The returned shape
        ///     ADOPTS this array — pass a fresh one.</param>
        /// <returns>A fresh, offset-0, dense shape of <paramref name="dims"/>.</returns>
        /// <exception cref="ArgumentException">An order code other than C, F, A or K (<see cref="OrderResolver"/>'s text).</exception>
        /// <remarks>
        ///     Resolving <c>'K'</c> to C-or-F alone (<see cref="OrderResolver.Resolve"/>) is wrong for a permuted or
        ///     broadcast prototype: NumPy keeps the permutation, so <c>np.zeros_like(a.transpose(1, 2, 0))</c> is laid out
        ///     like the transpose and <c>np.zeros_like(np.broadcast_to(row, (3, 4)))</c> is F-contiguous (probed 2.4.2).
        /// </remarks>
        internal static Shape NewLikeLayout(in Shape prototype, char order, long[] dims)
        {
            switch (order)
            {
                case 'C':
                case 'c':
                    return new Shape(dims, copy: false);
                case 'F':
                case 'f':
                    return new Shape(dims, 'F', copy: false);
                case 'A':
                case 'a':
                    return new Shape(dims, prototype.IsFContiguous && !prototype.IsContiguous ? 'F' : 'C', copy: false);
                case 'K':
                case 'k':
                    // NumPy's "simple KEEPORDER" cases first; only a neither-contiguous prototype of the same rank sorts.
                    if (prototype.IsContiguous || dims.Length != prototype.NDim)
                        return new Shape(dims, copy: false);
                    if (prototype.IsFContiguous)
                        return new Shape(dims, 'F', copy: false);
                    return new Shape(dims, StridesForPerm(dims, SortedStridePerm(prototype.strides)), copy: false);
                default:
                    // The house error for an unknown order code.
                    OrderResolver.Resolve(order, prototype);
                    throw new ValueError($"order must be one of 'C', 'F', 'A', or 'K' (got '{order}')");
            }
        }

        /// <summary>
        ///     The output shape <c>PyArray_ConcatenateArrays</c> allocates: dims =
        ///     <paramref name="outDims"/>, strides built along the multi-operand KEEPORDER vote
        ///     over <paramref name="inputs"/>. All-C inputs yield C; all-F (not also C) yield F;
        ///     stacked F operands — (1, m, n) expansions whose size-1 axis never votes — yield
        ///     the NEITHER-contiguous perm NumPy produces (probed 2.4.2:
        ///     <c>np.stack([f, f])</c> of F-contiguous (3, 4) → byte strides (96, 8, 24)).
        /// </summary>
        internal static Shape ConcatOutputShape(long[] outDims, Shape[] inputs)
        {
            // All-C fast path — parity-exact AND load-bearing for perf: when every input is
            // C-contiguous the vote's answer is the identity perm by construction (a C pair
            // compares no-swap; a size-1 axis pair is ambiguous, and ambiguity resolves to the
            // original C order). But the insertion sort cannot EXIT early through ambiguity, so
            // size-1-dominated shapes — np.r_'s uncapped ndmin=100000 padding — degrade it to
            // O(ndim²·narrays) (measured 12 s; NumPy never sees this only because it caps ndim
            // at 64). The flags check answers the same thing in O(ndim·narrays).
            bool allC = true;
            for (int k = 0; k < inputs.Length && allC; k++)
                allC = inputs[k].IsContiguous;

            var dims = (long[])outDims.Clone();
            if (allC)
                return new Shape(dims, copy: false);

            return new Shape(dims, StridesForPerm(dims, MultiSortedStridePerm(inputs, dims.Length)), copy: false);
        }

        /// <summary>
        ///     The layout NumPy's ufunc machinery allocates its output in — NpyIter's: the operands are broadcast over
        ///     <paramref name="dims"/> (<c>npyiter_fill_axisdata</c>), the iterator axes sorted by
        ///     <c>npyiter_find_best_axis_ordering</c>, and the output laid out dense along that order
        ///     (<c>npyiter_new_temp_array</c>). Use it wherever NumSharp reproduces the RESULT of a chain of NumPy ufunc
        ///     calls with one kernel: the result's strides (and so its C/F flags) are then NumPy's, not whatever order
        ///     the kernel happened to write in.
        /// </summary>
        /// <param name="dims">The broadcast output shape (the operands must broadcast to it; not checked). The returned
        ///     shape ADOPTS this array as its dimensions — pass a fresh one (or one nobody will ever write to): a Shape is
        ///     immutable only as long as the arrays it holds are.</param>
        /// <param name="operands">The ufunc's INPUT operands (0-d ones and NumPy scalars included: they never vote).
        ///     Each is read through its own dims/strides, right-aligned against <paramref name="dims"/>. An array
        ///     converts implicitly; a single operand needs no array (<c>new ReadOnlySpan&lt;Shape&gt;(in s)</c>).</param>
        /// <returns>A fresh, offset-0, dense shape of <paramref name="dims"/>.</returns>
        /// <remarks>
        ///     <para><b>How it differs from the other two votes in this file.</b> An operand's stride counts as 0 — it
        ///     abstains — on every axis where the broadcast extent is 1, the operand lacks the axis, its own extent is 1,
        ///     OR its stride really is 0 (an <c>np.broadcast_to</c> view): <c>npyiter_fill_axisdata</c> writes the
        ///     stride as is and the sort skips zero strides. <see cref="MultiSortedStridePerm"/> (concatenate's vote)
        ///     abstains only on extent-1 axes, so a broadcast view's stride-0 axis there sorts innermost, and
        ///     <see cref="KeepOrder"/> (<c>np.copy</c>'s order='K') sorts it innermost as well — which is why a copy of a
        ///     row-broadcast is F-contiguous while a ufunc over it (<c>np.broadcast_to(a, (3, 4)) + 0</c>) is C (probed
        ///     2.4.2).</para>
        ///     <para><b>The sort.</b> A stable insertion sort over the iterator's axes, innermost first (NpyIter keeps
        ///     its AXISDATA reversed from C order): an axis moves inward past another when, for the first operand that
        ///     sees both (neither stride 0), its |stride| is smaller; any LATER operand whose |strides| say otherwise
        ///     cancels the move ("C-order wins conflicts between operands"); a pair no operand sees is skipped and the
        ///     scan continues outward. Ported line for line — the conflict and skip rules are what make, e.g., a
        ///     transposed series broadcast against an F-ordered x come out with the series' axes outermost.</para>
        ///     <para><b>Allocation.</b> The innermost sorted axis gets stride 1, each further one the product of the
        ///     extents inside it — so an extent-1 axis gets whatever stride its sorted position gives it (NumPy's own
        ///     answer for it is path-dependent: its trivial-loop fast path fills C/F strides instead; flags never read
        ///     an extent-1 axis's stride). Strides are in ELEMENTS, NumSharp's convention; every comparison is within
        ///     one operand, so NumPy's byte strides sort identically.</para>
        ///     <para><b>Cost.</b> It runs on every call that lays out a non-C result (the polynomial evaluation and
        ///     mapdomain paths), so its only heap allocation is the strides array the result keeps: the vote table and
        ///     the permutation live on the stack up to <see cref="NpyIterStackLimit"/> entries, and the dims are adopted
        ///     rather than copied.</para>
        /// </remarks>
        internal static Shape NpyIterOutputShape(long[] dims, ReadOnlySpan<Shape> operands)
        {
            int nd = dims.Length;
            if (nd == 0)
                return NewScalar();
            int nop = operands.Length;

            // npyiter_fill_axisdata: the stride each operand contributes per ITERATOR axis i (array axis nd-1-i);
            // 0 = abstains (the four broadcast cases of the remarks). Stack-resident for any realistic rank × operand
            // count; the heap fallback keeps an absurd rank (NumSharp has no 64-dimension cap) from blowing the stack.
            int cells = nop * nd;
            Span<long> istr = cells <= NpyIterStackLimit ? stackalloc long[cells] : new long[cells];
            for (int iop = 0; iop < nop; iop++)
            {
                var od = operands[iop].dimensions;
                var os = operands[iop].strides;
                int ond = od.Length;
                for (int iax = 0; iax < nd; iax++)
                {
                    int ax = nd - 1 - iax;
                    int k = ax - (nd - ond);
                    istr[iop * nd + iax] = dims[ax] == 1 || k < 0 || od[k] == 1 ? 0 : os[k];
                }
            }

            // npyiter_find_best_axis_ordering: perm[i] = the iterator axis at sorted position i (innermost first).
            Span<int> perm = nd <= NpyIterStackLimit ? stackalloc int[nd] : new int[nd];
            for (int i = 0; i < nd; i++)
                perm[i] = i;
            for (int axI0 = 1; axI0 < nd; axI0++)
            {
                int axIpos = axI0;
                int axJ0 = perm[axI0];
                for (int axI1 = axI0 - 1; axI1 >= 0; axI1--)
                {
                    bool ambig = true, shouldSwap = false;
                    int axJ1 = perm[axI1];
                    for (int iop = 0; iop < nop; iop++)
                    {
                        long s0 = istr[iop * nd + axJ0], s1 = istr[iop * nd + axJ1];
                        if (s0 != 0 && s1 != 0)
                        {
                            // NumPy: "Set swap even if it's not ambiguous already, because in the case of conflicts
                            // between different operands, C-order wins" — and only SET it while still ambiguous.
                            if (Math.Abs(s1) <= Math.Abs(s0))
                                shouldSwap = false;
                            else if (ambig)
                                shouldSwap = true;
                            ambig = false;
                        }
                    }

                    // Unambiguous: move the insertion point or stop; ambiguous: keep scanning outward.
                    if (!ambig)
                    {
                        if (shouldSwap)
                            axIpos = axI1;
                        else
                            break;
                    }
                }

                if (axIpos != axI0)
                {
                    for (int axI1 = axI0; axI1 > axIpos; axI1--)
                        perm[axI1] = perm[axI1 - 1];
                    perm[axIpos] = axJ0;
                }
            }

            // npyiter_new_temp_array (no op_axes): dense strides, innermost sorted axis first.
            var strides = new long[nd];
            long stride = 1;
            for (int idim = 0; idim < nd; idim++)
            {
                int ax = nd - 1 - perm[idim];
                strides[ax] = stride;
                stride *= dims[ax];
            }

            return new Shape(dims, strides, copy: false);
        }

        /// <summary>
        ///     The layout NumPy 2.4.2 allocates an elementwise ufunc's fresh output in — the one rule every fresh elementwise
        ///     result follows. np.clip allocates with this method; the binary, unary and comparison engines, which write C
        ///     and relabel, decide the same rule in two steps (<c>DefaultEngine.TrivialLoopLaysOut</c>, then
        ///     <c>DefaultEngine.TryKOrderPlan</c>). With no <c>where=</c> mask and a single output, NumPy first
        ///     tries its trivial loop (<c>try_trivial_single_output_loop</c>, <c>ufunc_object.c</c>): when every non-0-d input
        ///     has one shape and each input of two or more dimensions is C- or F-contiguous with the very same pair of flags,
        ///     it allocates the result itself, F-ordered when that pair is F-only and C-ordered otherwise. Every other call
        ///     goes through NpyIter, which allocates the output in its inputs' memory order
        ///     (<see cref="NpyIterOutputShape"/>).
        /// </summary>
        /// <param name="dims">The broadcast output shape (the inputs must broadcast to it; not checked). Adopted by the
        ///     returned shape: pass a fresh array, or one nobody will ever write to.</param>
        /// <param name="inputs">The ufunc's input operands, 0-d ones included (they never decide the layout). Each is read
        ///     through its own dims, strides and C/F flags.</param>
        /// <param name="trivialLoopEligible">Whether NumPy may try the trivial loop at all: true only for a call with no
        ///     mask and one output in which no input of two or more dimensions needs a cast to the loop dtype or is unaligned
        ///     (<c>check_for_trivial_loop</c> copies such a 0-d or short 1-D input and refuses the trivial loop for any
        ///     other). False sends the decision straight to NpyIter's order — divmod, modf, frexp (two outputs) and every
        ///     masked call.</param>
        /// <returns>A fresh, offset-0, dense shape of <paramref name="dims"/>; the 0-d shape when <paramref name="dims"/> is
        ///     empty.</returns>
        /// <remarks>
        ///     <para><b>Why both allocators matter.</b> They agree on the memory order of every axis longer than one, and
        ///     differ on the strides of extent-1 axes: the trivial loop fills plain C/F strides, NpyIter gives an extent-1
        ///     axis the stride of its sorted position (probed 2.4.2: <c>np.negative</c> of an int32 F-ordered (2,1,3) array
        ///     has byte strides (4,8,8), <c>np.sqrt</c> of the same array — an int32 input cast to the float64 loop, so
        ///     NpyIter — has (8,48,16)). Only <c>.strides</c> shows the difference: the C/F flags never read an extent-1
        ///     axis.</para>
        ///     <para><b>The flag pair is compared whole.</b> NumPy refuses the trivial loop when two N-D inputs' (C, F) flag
        ///     pairs differ, so an F-only input next to a C-only one (<c>F + C</c>) goes to NpyIter, where C order wins the
        ///     conflict. An input contiguous in both orders has at most one axis longer than one, so every same-shape input
        ///     beside it is contiguous in both orders too, and the result is C (plain C strides).</para>
        ///     <para><b>Zero-size outputs.</b> NumPy then zeroes every stride of the allocation (<c>PyArray_NewFromDescr</c>);
        ///     this method still returns the dense strides — the zero-size rule belongs to the allocator, not to the
        ///     order decision.</para>
        /// </remarks>
        internal static Shape UfuncOutputShape(long[] dims, ReadOnlySpan<Shape> inputs, bool trivialLoopEligible)
        {
            if (dims.Length == 0)
                return NewScalar();
            if (trivialLoopEligible && TrivialLoopIsFortran(inputs, out bool fortran))
                return PlainInputOrAdopt(dims, inputs, fortran);
            return NpyIterOutputShape(dims, inputs);
        }

        /// <summary>
        ///     The trivial loop's C or F result layout, reusing an input's own shape when that input already is exactly it:
        ///     the same dims, offset 0, a buffer of exactly its elements and the plain strides of the order (extent-1 axes
        ///     included). The C bypass reuses its operand's shape the same way (<c>CanonicalResultShape</c>), which saves
        ///     the strides allocation and the flag walks of a fresh <c>new Shape(dims, order, copy: false)</c> on every small call.
        /// </summary>
        /// <param name="dims">The result's dims; adopted when no input is reused.</param>
        /// <param name="inputs">The ufunc's inputs (the trivial-loop test passed).</param>
        /// <param name="fortran">Whether the trivial loop allocates F (else C).</param>
        /// <returns>A dense, offset-0 shape of <paramref name="dims"/> in the requested order. A reused input shape may
        ///     carry its own WRITEABLE / ALIGNED bits; the allocators lay every shape out through
        ///     <see cref="ForFreshAllocation"/>, which makes a fresh result writeable.</returns>
        private static Shape PlainInputOrAdopt(long[] dims, ReadOnlySpan<Shape> inputs, bool fortran)
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                ref readonly var s = ref inputs[i];
                if (s.offset == 0 && s.bufferSize == s.size && s.size > 0 && SameDimensions(s.dimensions, dims)
                    && (fortran ? s.IsFContiguous : s.IsContiguous) && HasPlainStrides(s, fortran))
                    return s;
            }

            // copy: false adopts the result's own dims array (the caller built it for this result and never writes it).
            return fortran ? new Shape(dims, 'F', copy: false) : new Shape(dims, copy: false);
        }

        /// <summary>
        ///     Whether a shape's strides are exactly the plain C (or F) strides of its dims, extent-1 axes included — what
        ///     <c>new Shape(dims, copy: false)</c> / <c>new Shape(dims, 'F', copy: false)</c> build. A contiguous shape can fail it: the
        ///     flags never read an extent-1 axis, so a <c>newaxis</c> view's stride 0 there passes the contiguity test, and
        ///     a result reusing such a shape would report that stride where NumPy's fresh array has the plain one.
        /// </summary>
        /// <param name="s">The shape.</param>
        /// <param name="fortran">Compare against the F strides (else C).</param>
        /// <returns>True when a fresh allocation of the same dims would have these very strides.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool HasPlainStrides(in Shape s, bool fortran)
        {
            var d = s.dimensions;
            var st = s.strides;
            long expected = 1;
            if (fortran)
            {
                for (int k = 0; k < d.Length; k++)
                {
                    if (st[k] != expected)
                        return false;
                    expected *= d[k];
                }
            }
            else
            {
                for (int k = d.Length - 1; k >= 0; k--)
                {
                    if (st[k] != expected)
                        return false;
                    expected *= d[k];
                }
            }

            return true;
        }

        /// <summary>
        ///     The operand test of NumPy's <c>try_trivial_single_output_loop</c> for a freshly allocated output: 0-d inputs
        ///     are skipped (they broadcast with step 0), every other input must have the first one's rank and dimensions,
        ///     and each input of two or more dimensions must be C- or F-contiguous with exactly the (C, F) flag pair the
        ///     first such input fixed (a 1-D input may have any stride and fixes nothing).
        /// </summary>
        /// <param name="inputs">The input operands' shapes, in operand order.</param>
        /// <param name="fortran">When this returns true: whether NumPy allocates the result F-ordered — only when the
        ///     shared flag pair is F-only (<c>operation_order == NPY_ARRAY_F_CONTIGUOUS</c>).</param>
        /// <returns>True when NumPy takes the trivial loop; false when it falls through to NpyIter.</returns>
        internal static bool TrivialLoopIsFortran(ReadOnlySpan<Shape> inputs, out bool fortran)
        {
            fortran = false;
            int operationNdim = 0;
            long[] operationShape = null;
            int operationOrder = 0;   // 0 = not fixed yet; else C (1) | F (2), read off the flags as NumPy does
            for (int i = 0; i < inputs.Length; i++)
            {
                ref readonly var s = ref inputs[i];
                int nd = s.dimensions.Length;
                if (nd == 0)
                    continue;   // a 0-d input broadcasts with a 0 step and never decides anything

                // The first non-0-d input fixes the operation's shape; any other shape is a broadcast.
                if (operationNdim == 0)
                {
                    operationNdim = nd;
                    operationShape = s.dimensions;
                }
                else if (nd != operationNdim || !SameDimensions(s.dimensions, operationShape))
                {
                    return false;
                }

                if (nd == 1)
                    continue;   // a 1-D input is walked with its own stride and fixes no order

                int order = (s.IsContiguous ? 1 : 0) | (s.IsFContiguous ? 2 : 0);
                if (order == 0)
                    return false;   // an N-D input must be contiguous
                if (operationOrder == 0)
                    operationOrder = order;
                else if (operationOrder != order)
                    return false;   // the whole pair is compared: C-only beside F-only is NpyIter's case
            }

            fortran = operationOrder == 2;
            return true;
        }

        /// <summary>
        ///     Whether two dimension arrays describe the same shape. The engine's layout decision uses it to skip a
        ///     broadcast whose only product would be the dims it already has.
        /// </summary>
        /// <param name="a">The first dims.</param>
        /// <param name="b">The second dims.</param>
        /// <returns>True when both have the same rank and every extent matches.</returns>
        internal static bool SameDimensions(long[] a, long[] b)
        {
            if (a.Length != b.Length)
                return false;
            for (int k = 0; k < a.Length; k++)
            {
                if (a[k] != b[k])
                    return false;
            }
            return true;
        }

        /// <summary>
        ///     The layout NumPy allocates a single-axis reduction's result in — <c>npyiter_new_temp_array</c> over the
        ///     reduction iterator: the input's axes sorted by NpyIter's rule (<see cref="NpyIterOutputShape"/>'s vote, the
        ///     input the only voter — the allocated result has no strides yet, so it cannot vote), then the result laid out
        ///     dense along that order, the reduced axis dropped (or kept with extent 1, which takes the running stride without
        ///     growing it).
        /// </summary>
        /// <param name="outputDims">The result's dims: the input's without <paramref name="axis"/>, or (the keepdims form)
        ///     the input's with <paramref name="axis"/> set to 1 — told apart by their length. Adopted by the returned
        ///     shape: pass a fresh array.</param>
        /// <param name="input">The reduced array's shape (any layout; a stride-0 or extent-1 axis abstains from the
        ///     vote, as in NpyIter).</param>
        /// <param name="axis">The reduced axis, already normalized.</param>
        /// <returns>A fresh, offset-0, dense shape of <paramref name="outputDims"/>.</returns>
        /// <remarks>
        ///     A C-contiguous input gives a C result and an F-contiguous one an F result, as before; what this adds is every
        ///     other order — a transposed 3-D input reduced along one axis leaves the other two in the input's memory order
        ///     (probed 2.4.2: <c>np.max(np.ones((2, 3, 4)).transpose(2, 0, 1), axis=1)</c> has element strides (1, 4)), where
        ///     a C-only allocation reordered them.
        /// </remarks>
        internal static Shape ReductionOutputShape(long[] outputDims, Shape input, int axis)
            => ReductionOutputShape(outputDims, input, axis, null);

        /// <summary>
        ///     <see cref="ReductionOutputShape(long[], Shape, int)"/> for a reduction with a <c>where=</c> mask: NumPy's
        ///     reduction iterator (<c>PyUFunc_ReduceWrapper</c>) holds the mask as its third operand, so the mask votes in
        ///     <c>npyiter_find_best_axis_ordering</c> next to the input, and where the two disagree on a pair of axes C order
        ///     wins (probed 2.4.2: a <c>(4, 4, 3)</c> input of element strides <c>(1, 12, 4)</c> reduced along axis 1 under a
        ///     C-ordered mask gives a C result, element strides <c>(3, 3, 1)</c>; the input alone votes for <c>(1, 12, 4)</c>).
        /// </summary>
        /// <param name="outputDims">The result's dims (see the overload). Adopted: pass a fresh array.</param>
        /// <param name="input">The reduced array's shape.</param>
        /// <param name="axis">The reduced axis, already normalized.</param>
        /// <param name="where">The mask's shape — broadcast to <paramref name="input"/>'s dims or of fewer / extent-1 axes,
        ///     whose stride-0 or extent-1 axes abstain as in NpyIter — or null when there is no mask.</param>
        /// <returns>A fresh, offset-0, dense shape of <paramref name="outputDims"/>.</returns>
        internal static Shape ReductionOutputShape(long[] outputDims, Shape input, int axis, Shape? where)
        {
            int nd = input.NDim;
            bool keepdimsForm = outputDims.Length == nd;
            // The voters: the input, then the mask (the allocated result has no strides yet and cannot vote).
            Shape full;
            if (where is { } mask)
                full = NpyIterOutputShape((long[])input.dimensions.Clone(), new[] { input, mask });
            else
                full = NpyIterOutputShape((long[])input.dimensions.Clone(), new ReadOnlySpan<Shape>(in input));
            int[] outerFirst = full.DenseAxisOrder();

            // npyiter_new_temp_array: strides assigned walking the iteration order innermost first; a dropped reduced axis
            // takes none, every other result axis the running stride.
            var strides = new long[outputDims.Length];
            long stride = 1;
            for (int i = outerFirst.Length - 1; i >= 0; i--)
            {
                int ax = outerFirst[i];
                int r = keepdimsForm ? ax : ax == axis ? -1 : ax > axis ? ax - 1 : ax;
                if (r < 0)
                    continue;
                strides[r] = stride;
                stride *= outputDims[r];
            }

            return new Shape(outputDims, strides, copy: false);
        }

        /// <summary>
        ///     Largest vote table (operands × rank) and permutation <see cref="NpyIterOutputShape"/> keeps on the stack —
        ///     256 longs = 2 KB, far above any ufunc's operand count times a realistic rank; beyond it the tables go to
        ///     the heap rather than risk the stack.
        /// </summary>
        /// <summary>
        ///     Whether this shape stores its elements exactly as <paramref name="layout"/> does — the same stride on every
        ///     axis with more than one element (an extent-1 axis's stride addresses nothing). The index transforms
        ///     (np.ravel_multi_index, np.unravel_index) read an int64 operand in place when it is laid out like their
        ///     result, and copy it otherwise.
        /// </summary>
        /// <param name="layout">A dense layout of the same dimensions.</param>
        /// <returns>True when reading this shape's buffer linearly from its first element visits the elements in
        ///     <paramref name="layout"/>'s order.</returns>
        internal bool IsLaidOutAs(in Shape layout)
        {
            var dims = dimensions;
            var want = layout.strides;
            for (int k = 0; k < dims.Length; k++)
            {
                if (dims[k] > 1 && strides[k] != want[k])
                    return false;
            }
            return true;
        }

        private const int NpyIterStackLimit = 256;

        /// <summary>
        ///     The axes of a DENSE layout (no stride-0 axis of extent &gt; 1 — e.g. one <see cref="NpyIterOutputShape"/>
        ///     built) in memory order, outermost first: <c>np.transpose(a, perm)</c> of an array laid out this way is
        ///     C-contiguous, and a C-contiguous buffer of the transposed dims IS this layout's buffer — the identity
        ///     that lets a kernel which can only write C order produce this layout by writing the transposed view.
        /// </summary>
        /// <returns>The permutation, outermost axis first (length <see cref="NDim"/>).</returns>
        /// <remarks>
        ///     Ties — an extent-1 axis shares its stride with a neighbour — keep their original order (a stable sort).
        ///     An extent-1 axis is only ever read at index 0, so where it lands does not change any element's address:
        ///     every non-unit axis has a distinct stride in a dense layout, and their relative order is all that the
        ///     identity above needs.
        /// </remarks>
        internal int[] DenseAxisOrder()
        {
            int nd = dimensions.Length;
            var perm = new int[nd];
            for (int i = 0; i < nd; i++)
                perm[i] = i;
            // Stable insertion sort by stride, descending: ranks are tiny, and stability is what keeps ties put.
            for (int i = 1; i < nd; i++)
            {
                int a = perm[i];
                long s = strides[a];
                int j = i - 1;
                while (j >= 0 && strides[perm[j]] < s)
                {
                    perm[j + 1] = perm[j];
                    j--;
                }
                perm[j + 1] = a;
            }
            return perm;
        }

        /// <summary>
        ///     <c>PyArray_Ravel</c>'s KEEPORDER view test: sorted by |stride| (<see cref="SortedStridePerm"/>), the axes
        ///     of more than one element must have the strides of a dense C layout — 1, then the product of the faster axes'
        ///     extents — compared SIGNED, so a negative or a stride-0 (broadcast) axis never qualifies.
        /// </summary>
        /// <returns>True when a 1-D view starting at the array's first element reads every element in memory order.</returns>
        internal bool IsDenseInSomeAxisOrder(int initialStride = 1)
        {
            var perm = SortedStridePerm(strides);
            long expected = initialStride;
            for (int i = perm.Length - 1; i >= 0; i--)
            {
                int axis = perm[i];
                long extent = dimensions[axis];
                if (extent == 1)
                    continue; // a size-one axis is never stepped, so its stride does not matter
                if (strides[axis] != expected)
                    return false;
                expected *= extent;
            }
            return true;
        }
    }
}
