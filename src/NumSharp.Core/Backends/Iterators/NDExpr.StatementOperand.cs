using System.Collections.Generic;

// =============================================================================
// NDExpr.StatementOperand.cs — one operand of a NumPy statement that np.evaluate runs on its own
// =============================================================================
//
// np.evaluate promises the answer of the unfused NumPy sequence, and fuses that sequence into one kernel. Some calls in it
// have to stay NumPy's own statement:
//   • a float32 / float64 fmax / fmin, whose bits depend on the inner-loop calls NumPy makes for it (NDExpr.FMaxStages.cs);
//   • a weighted average whose weights do not have the values' shape: np.average lines them up with the axis by their OWN
//     shape (or refuses them), which a broadcast of all the leaves has already lost (DefaultEngine.EvaluateWeightedAverage).
// Such a call takes its operands as NumPy holds them at that point: a leaf array as it is, a literal as the Python scalar,
// a computed sub-tree as the array its own statements make. That last one is evaluated over exactly the inputs the
// sub-tree reads, so it has its own shape, and in the layout NumPy's ufunc allocates (DefaultEngine.StatementOperand).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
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

        /// <summary>The computed sub-tree over positional leaves 0..<c>Inputs.Length - 1</c>; null for a leaf or a
        /// literal.</summary>
        internal readonly NDExpr Tree;

        /// <summary>For <see cref="Tree"/>: the evaluation's input index behind each of the sub-tree's positional leaves, in
        /// leaf order; empty for a sub-tree of literals only. Null for a leaf or a literal.</summary>
        internal readonly int[] Inputs;

        /// <summary>
        /// Whether the sub-tree runs the caller's own code (a <see cref="CallNode"/>). NumPy evaluates the operand once, so
        /// a route that reads the operand more than once must hold it in an array when this is set: a delegate with a state
        /// or a random source answers the second pass differently.
        /// </summary>
        internal readonly bool HoldsCall;

        /// <summary>Stores the parts; only <see cref="Of"/> builds an operand.</summary>
        /// <param name="input">The leaf's input index, or -1.</param>
        /// <param name="literal">The literal, or null.</param>
        /// <param name="tree">The renumbered sub-tree, or null.</param>
        /// <param name="inputs">The sub-tree's input map, or null.</param>
        /// <param name="holdsCall">Whether the sub-tree holds a delegate call.</param>
        private NDExprStatementOperand(int input, ConstNode literal, NDExpr tree, int[] inputs, bool holdsCall)
        {
            Input = input;
            Literal = literal;
            Tree = tree;
            Inputs = inputs;
            HoldsCall = holdsCall;
        }

        /// <summary>
        /// Classifies a bound sub-tree: a positional leaf, a literal, or a computed one, which is renumbered so that its
        /// leaves are 0..m-1 in first-reference order — evaluated later over exactly those m operands, so an input it does
        /// not read neither joins its broadcast nor its iterator.
        /// </summary>
        /// <param name="tree">The sub-tree, over the evaluation's positional inputs (its array leaves already
        /// bound).</param>
        /// <returns>The classified operand.</returns>
        internal static NDExprStatementOperand Of(NDExpr tree)
        {
            if (tree is InputNode leaf)
                return new NDExprStatementOperand(leaf.Index, null, null, null, false);
            if (tree is ConstNode literal)
                return new NDExprStatementOperand(-1, literal, null, null, false);

            var map = new List<int>();
            var renumber = new NDExprBindContext
            {
                InputRewrite = node =>
                {
                    int k = map.IndexOf(node.Index);
                    if (k < 0)
                    {
                        map.Add(node.Index);
                        k = map.Count - 1;
                    }
                    return NDExpr.Input(k);
                },
            };
            var renumbered = tree.BindArrays(renumber);
            return new NDExprStatementOperand(-1, null, renumbered, map.ToArray(), renumber.HoldsCall);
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
            if (Tree is null)
                return isParam is null || !isParam[Input];
            foreach (int input in Inputs)
                if (isParam is null || !isParam[input])
                    return true;
            return false;
        }
    }
}
