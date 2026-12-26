using System;
using System.Collections.Generic;
using System.Threading;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.StatementOperand.cs — one operand of a NumPy statement that np.evaluate runs on its own
// =============================================================================
//
// np.evaluate promises the answer of the unfused NumPy sequence, and fuses that sequence into one kernel. Some calls in it
// have to stay NumPy's own statement:
//   • a float32 / float64 fmax / fmin, whose bits depend on the inner-loop calls NumPy makes for it (NDExpr.Statements.cs);
//   • a value that calls a delegate and that several of these statements read: NumPy computes it once (NDExpr.Statements.cs);
//   • a weighted average whose weights do not have the values' shape: np.average lines them up with the axis by their OWN
//     shape (or refuses them), which a broadcast of all the leaves has already lost (DefaultEngine.EvaluateWeightedAverage).
// Such a call takes its operands as NumPy holds them at that point: a leaf array as it is, a literal as the Python scalar,
// a computed sub-tree as the array its own statements make. That last one is evaluated over exactly the inputs the
// sub-tree reads, so it has its own shape, and in the layout NumPy's ufunc allocates (DefaultEngine.StatementOperand).
// np.real and np.imag of complex numbers make no array: the call gets the view of what they are taken from.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// A part of an expression that is evaluated over exactly the inputs it reads: one that it does not read joins neither its broadcast
    /// nor its iterator.
    /// </summary>
    /// <param name="Tree">The part, over positional leaves 0..<c>Inputs.Length - 1</c> in the order in which it reads them first.</param>
    /// <param name="Inputs">The evaluation's input behind each of these leaves; empty for a part of literals only.</param>
    internal sealed record NDExprPart(NDExpr Tree, int[] Inputs)
    {
        /// <summary>Renumbers the leaves of a part.</summary>
        /// <param name="tree">The part, over the evaluation's positional inputs (its array leaves already bound).</param>
        /// <returns>The part over inputs of its own. The time and the memory of a copy: ask for it when it is evaluated, not for every
        ///     part of a plan (<see cref="FirstUse"/>).</returns>
        internal static NDExprPart Of(NDExpr tree)
        {
            var inputs = new List<int>();
            var number = new Dictionary<int, int>();
            var renumber = new NDExprBindContext
            {
                InputRewrite = leaf =>
                {
                    if (!number.TryGetValue(leaf.Index, out int k))
                    {
                        number.Add(leaf.Index, k = inputs.Count);
                        inputs.Add(leaf.Index);
                    }

                    return NDExpr.Input(k);
                },
            };
            NDExpr renumbered;
            try
            {
                renumbered = tree.BindArrays(renumber);
            }
            catch (InsufficientExecutionStackException)
            {
                // The pass that ran out of stack goes on with what it had rebuilt; the inputs keep their numbers.
                renumbered = NDExprStack.OnLargeStack(() => tree.BindArrays(renumber));
            }

            return new NDExprPart(renumbered, inputs.ToArray());
        }

        /// <summary>
        /// A part that is renumbered when it is first evaluated.
        /// </summary>
        /// <param name="known">Where it is kept.</param>
        /// <param name="tree">The part, over the evaluation's inputs.</param>
        /// <returns>The part over inputs of its own.</returns>
        /// <remarks>
        /// The plan of a graph's program evaluates every value again in each statement that reads it, so each of its operands holds all that
        /// lies below it. Copying them at the build took time with the square of the graph, half a minute for 24,000 nodes, and most calls
        /// run another plan, which evaluates shared values first (NDExpr.SharedValues.cs).
        /// </remarks>
        internal static NDExprPart FirstUse(ref NDExprPart known, NDExpr tree)
        {
            var part = Volatile.Read(ref known);
            if (part is not null)
                return part;
            // Two threads may both make it, to the same effect: the first one's is kept, whose root knows its program then.
            part = Of(tree);
            return Interlocked.CompareExchange(ref known, part, null) ?? part;
        }

        /// <summary>The arrays it reads.</summary>
        /// <param name="all">The evaluation's inputs.</param>
        /// <returns>Its own operand list.</returns>
        internal NDArray[] OperandsIn(NDArray[] all)
        {
            var own = new NDArray[Inputs.Length];
            for (int i = 0; i < own.Length; i++)
                own[i] = all[Inputs[i]];
            return own;
        }
    }

    /// <summary>
    /// One operand of a NumPy statement np.evaluate runs on its own (see the file header): a positional input of the
    /// evaluation (an original input, or an earlier stage's result), a literal, or a computed sub-tree evaluated over just
    /// the inputs it reads. Immutable; built once per program and shared by its calls.
    /// </summary>
    internal sealed class NDExprStatementOperand
    {
        /// <summary>The input index when the operand is a bare positional leaf; -1 otherwise.</summary>
        internal readonly int Input;

        /// <summary>The literal when the operand is a constant (the Python scalar NumPy would see); null otherwise.</summary>
        internal readonly ConstNode Literal;

        private readonly NDExpr _computed;   // the sub-tree over the evaluation's inputs; null for a leaf or a literal
        private NDExprPart _part;

        /// <summary>Whether the operand is a computed sub-tree, neither a leaf nor a literal.</summary>
        internal bool IsComputed => _computed is not null;

        /// <summary>The computed sub-tree over the inputs it reads; null for a leaf or a literal. Made when it is first asked for: ask
        /// <see cref="IsComputed"/> what kind of operand this is.</summary>
        internal NDExprPart Part => _computed is null ? null : NDExprPart.FirstUse(ref _part, _computed);

        /// <summary>For a sub-tree that is np.real or np.imag of something: that something, an operand of its own, which
        /// NumPy's sequence has as an array and the function reads through a view. Null for any other operand.</summary>
        internal readonly NDExprStatementOperand Viewed;

        /// <summary>Whether <see cref="Viewed"/> is read by its imaginary parts.</summary>
        internal readonly bool ViewsImaginaryParts;

        /// <summary>
        /// Whether the sub-tree runs the caller's own code (<see cref="NDExprContent.Call"/>): a route that reads the operand
        /// more than once must then hold it in an array.
        /// </summary>
        internal bool HoldsCall => _computed is not null && _computed.Holds(NDExprContent.Call);

        /// <summary>Stores the parts; only <see cref="Of"/> builds an operand.</summary>
        /// <param name="input">The leaf's input index, or -1.</param>
        /// <param name="literal">The literal, or null.</param>
        /// <param name="computed">The computed sub-tree, or null.</param>
        /// <param name="viewed">What the sub-tree is a part of, or null.</param>
        /// <param name="imaginary">Whether the imaginary part.</param>
        private NDExprStatementOperand(int input, ConstNode literal, NDExpr computed, NDExprStatementOperand viewed = null, bool imaginary = false)
        {
            Input = input;
            Literal = literal;
            _computed = computed;
            Viewed = viewed;
            ViewsImaginaryParts = imaginary;
        }

        /// <summary>
        /// Classifies a bound sub-tree: a positional leaf, a literal, or a computed one, which gets inputs of its own when it is first
        /// evaluated (<see cref="Part"/>).
        /// </summary>
        /// <param name="tree">The sub-tree, over the evaluation's positional inputs (its array leaves already
        /// bound).</param>
        /// <returns>The classified operand.</returns>
        internal static NDExprStatementOperand Of(NDExpr tree)
        {
            if (tree is InputNode leaf)
                return new NDExprStatementOperand(leaf.Index, null, null);
            if (tree is ConstNode literal)
                return new NDExprStatementOperand(-1, literal, null);

            // The real part of a real array is the array: only the innermost part of a part has something to view.
            var part = tree as UnaryNode;
            while (part is { Op: UnaryOp.Real } && part.OperandAt(0) is UnaryNode { Op: UnaryOp.Real or UnaryOp.Imag } inner)
                part = inner;
            // (np.imag of a real or an imaginary part is an array of zeros, and a number has no memory to view)
            NDExprStatementOperand viewed = part is { Op: UnaryOp.Real or UnaryOp.Imag } && part.OperandAt(0) is not (ConstNode or UnaryNode { Op: UnaryOp.Real or UnaryOp.Imag })
                ? Of(part.OperandAt(0))
                : null;
            return new NDExprStatementOperand(-1, null, tree, viewed, viewed is not null && part.Op == UnaryOp.Imag);
        }

        /// <summary>
        /// Whether the operand reads an input that streams through the iterator. When a call's streamed inputs all share one
        /// shape, this is the question "does the operand have that shape?": a literal, and a sub-tree over literals and
        /// hoisted 0-d arrays only, is a 0-d value whatever stands beside it.
        /// </summary>
        /// <param name="isParam">Per input of the evaluation, whether it is a hoisted 0-d parameter
        /// (<see cref="NDExprProgram.IsParam"/>); null when none is.</param>
        /// <returns>True when at least one streamed input is read.</returns>
        internal bool ReadsStreamedInput(bool[] isParam)
        {
            if (Literal is not null)
                return false;
            if (!IsComputed)
                return isParam is null || !isParam[Input];
            foreach (int input in Part.Inputs)
                if (isParam is null || !isParam[input])
                    return true;
            return false;
        }
    }
}
