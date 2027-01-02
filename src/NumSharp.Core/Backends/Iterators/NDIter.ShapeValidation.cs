using System;
using System.Globalization;

namespace NumSharp.Backends.Iteration
{
    public unsafe ref partial struct NDIterRef
    {
        /// <summary>
        ///     The shape pass of NumPy's <c>npyiter_fill_axisdata</c>: the operands broadcast together, each through its
        ///     <c>op_axes</c> map when it has one, into the iteration shape — which starts as the <c>itershape</c> (a negative
        ///     entry deduced from the operands) — and every refusal raised with NumPy's text, in NumPy's order (operands in
        ///     order, each operand's axes outermost first).
        /// </summary>
        /// <param name="op">The operands (null entries are outputs to allocate and take no part).</param>
        /// <param name="nop">The operand count.</param>
        /// <param name="op_axes">The per-operand axis maps, or null.</param>
        /// <param name="itershape">The requested iteration shape, or null.</param>
        /// <param name="broadcast">Receives the broadcast iteration shape. Its length IS the iterator rank (NumPy's
        ///     <c>npyiter_calculate_ndim</c>: the caller uses the explicit iteration rank or the operands' largest rank).</param>
        /// <exception cref="ValueError">NumPy's shape-pass texts: "input operand has more dimensions than allowed by the
        ///     axis remapping" (an unmapped operand of a higher rank); "Iterator input op_axes[{i}][{j}] (=={axis}) is not a
        ///     valid axis of op[{i}], which has {n} dimensions " (trailing space; NumPy prints the entry's index REVERSED,
        ///     <c>ndim - j - 1</c>, which is reproduced); and the broadcast error of <see cref="BroadcastError"/>.</exception>
        /// <remarks>
        ///     <para>
        ///     This is where np.nditer first knows the iteration shape, so it is also what lets an <c>itershape</c> carry
        ///     negative ("deduce it") entries: the engine takes the shape computed here. The engine checks the same broadcast
        ///     again with its own (house) wording, which np.nditer never reaches: this pass runs first, at NumPy's point in
        ///     the construction — after every per-operand check, before the common dtype.
        ///     </para>
        ///     <para>
        ///     An <c>itershape</c> entry of 1 must stay 1: an operand extent that broadcasts it to more is a broadcast error
        ///     (<c>itershape=(1, 3)</c> over a <c>(2, 3)</c> operand), checked after every operand, as NumPy checks it.
        ///     </para>
        /// </remarks>
        internal static void FillAxisDataShapePass(NDArray[] op, int nop, int[][] op_axes, long[] itershape,
                                                  Span<long> broadcast)
        {
            int ndim = broadcast.Length;
            for (int idim = 0; idim < ndim; idim++)
                broadcast[idim] = itershape is null || itershape[idim] < 0 ? 1 : itershape[idim];

            for (int iop = 0; iop < nop; iop++)
            {
                NDArray operand = op[iop];
                if (operand is null)
                    continue;
                long[] dims = operand.Shape.dimensions;
                int ondim = dims.Length;
                int[] axes = op_axes?[iop];
                if (axes is null)
                {
                    // Unmapped (also every operand of an itershape-only call): right-aligned against the iterator rank.
                    if (ondim > ndim)
                        throw new ValueError("input operand has more dimensions than allowed by the axis remapping");
                    for (int idim = 0; idim < ondim; idim++)
                    {
                        ref long bshape = ref broadcast[idim + ndim - ondim];
                        long extent = dims[idim];
                        if (bshape == 1)
                            bshape = extent;
                        else if (bshape != extent && extent != 1)
                            throw BroadcastError(op, nop, ndim, op_axes, itershape);
                    }
                }
                else
                {
                    for (int idim = 0; idim < ndim; idim++)
                    {
                        // A reduction entry broadcasts as the axis it encodes here (its length is the stride pass's).
                        int i = NDIterUtils.GetOpAxis(axes[idim], out _);
                        if (i < 0)
                            continue;
                        if (i >= ondim)
                            throw new ValueError(
                                string.Create(CultureInfo.InvariantCulture, $"Iterator input op_axes[{iop}][{ndim - idim - 1}] (=={i}) is not a valid axis of op[{iop}], " +
                                $"which has {ondim} dimensions "));
                        ref long bshape = ref broadcast[idim];
                        long extent = dims[i];
                        if (bshape == 1)
                            bshape = extent;
                        else if (bshape != extent && extent != 1)
                            throw BroadcastError(op, nop, ndim, op_axes, itershape);
                    }
                }
            }

            if (itershape is not null)
            {
                for (int idim = 0; idim < ndim; idim++)
                {
                    if (itershape[idim] == 1 && broadcast[idim] != 1)
                        throw BroadcastError(op, nop, ndim, op_axes, itershape);
                }
            }
        }

        /// <summary>
        ///     NumPy's <c>broadcast_error</c> text: every given operand's shape, followed by a space — or, once
        ///     <c>op_axes</c> or <c>itershape</c> is given, "remapped shapes [original->remapped]" with each mapped operand
        ///     as <c>original->remapped</c> and the requested shape after.
        /// </summary>
        /// <param name="op">The operands (null entries are skipped).</param>
        /// <param name="nop">The operand count.</param>
        /// <param name="ndim">The iterator rank.</param>
        /// <param name="op_axes">The per-operand axis maps, or null.</param>
        /// <param name="itershape">The requested iteration shape, or null.</param>
        /// <returns>The error to throw.</returns>
        /// <remarks>
        ///     The texts, as NumPy 2.4.2 prints them: "operands could not be broadcast together with shapes (2,) (3,) ";
        ///     "operands could not be broadcast together with remapped shapes [original->remapped]: (2,3)->(2,3) (4,3) "
        ///     (an unmapped operand prints only its shape); "... [original->remapped]: (2,3)  and requested shape (4,3)"
        ///     (the requested shape after the separator's space, so two spaces). A remapped shape lists the operand extent of
        ///     each map entry in order, an entry naming no operand axis as NumPy's unknown dimension (dropped when leading,
        ///     <c>newaxis</c> after), and a negative itershape entry prints the same way. An itershape always arrives with
        ///     op_axes from np.nditer (NumPy's wrapper fills op_axes with None entries), so NumPy's plain "shapes ... and
        ///     requested shape" form, reachable only from its C API, does not occur.
        /// </remarks>
        private static ValueError BroadcastError(NDArray[] op, int nop, int ndim, int[][] op_axes, long[] itershape)
        {
            System.Text.StringBuilder sb = new();
            if (op_axes is null && itershape is null)
            {
                sb.Append("operands could not be broadcast together with shapes ");
                for (int iop = 0; iop < nop; iop++)
                {
                    if (op[iop] is not null)
                        sb.Append(NumSharp.Shape.ConvertShapeToString(op[iop].Shape.dimensions)).Append(' ');
                }

                return new ValueError(sb.ToString());
            }

            sb.Append("operands could not be broadcast together with remapped shapes [original->remapped]: ");
            long[] remdims = new long[ndim];
            for (int iop = 0; iop < nop; iop++)
            {
                if (op[iop] is null)
                    continue;
                long[] dims = op[iop].Shape.dimensions;
                int[] axes = op_axes?[iop];
                sb.Append(NumSharp.Shape.ConvertShapeToString(dims)).Append(axes is null ? " " : "->");
                if (axes is null)
                    continue;
                for (int idim = 0; idim < ndim; idim++)
                {
                    int i = NDIterUtils.GetOpAxis(axes[idim], out _);
                    remdims[idim] = i >= 0 && i < dims.Length ? dims[i] : -1;
                }

                sb.Append(NumSharp.Shape.ConvertShapeToString(remdims)).Append(' ');
            }

            if (itershape is not null)
                sb.Append(" and requested shape ").Append(NumSharp.Shape.ConvertShapeToString(itershape));
            return new ValueError(sb.ToString());
        }
    }
}
