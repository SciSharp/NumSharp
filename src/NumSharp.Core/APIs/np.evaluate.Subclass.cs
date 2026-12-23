using System;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

// =============================================================================
// np.evaluate.Subclass.cs — an expression over a matrix or a chararray
// =============================================================================
//
// np.evaluate(m * 2 + a) stands for np.add(np.multiply(m, 2), a), and NumPy's functions answer with the class of their operands:
// a matrix here. The values, the dtype and the shape do not depend on the class, so the fused engine computes them as for any
// array, and this file adds what the statements would have added:
//
//   • an elementwise expression: the class is carried from statement to statement (NDExpr.KeepsSubclass: the ufuncs carry it,
//     np.where and np.select make a plain array), and the operand it comes from wraps the result, as npy_find_array_wrap picks
//     one among the inputs of a ufunc;
//   • a reduction: NumPy's function calls the matrix's METHOD, which keeps two dimensions (np.sum(m, 0) is 1 x N) and refuses the
//     keywords it does not have. The function is called here, on the reduced operand as an array of its class. One inside the
//     expression is evaluated first, for its shape decides the rest: m - mean(m, 1) of a square matrix takes the mean of each row
//     from that row, where over a plain array the means line up with the columns.
//
// It lies above the engine because the functions' class rules are woven into np.* (Backends/Subclass). Plain operands pay a flag
// of the expression and an exact type test per positional operand.
// =============================================================================

namespace NumSharp
{
    /// <summary>
    ///     np.evaluate where an operand is an array subclass (<see cref="NDMatrix"/>, <see cref="NDCharArray"/>): the answer has
    ///     the class that NumPy's statements would give it.
    /// </summary>
    internal static class NDExprOverSubclass
    {
        /// <summary>Whether an evaluation has such an operand.</summary>
        /// <param name="expr">The expression; null is for the evaluation to refuse.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>True when the answer may have a class to give.</returns>
        internal static bool Applies(NDExpr expr, NDArray[] operands)
            => expr is not null && expr.Holds(NDExprContent.Subclass) || NDSubclass.IsOperand(operands);

        /// <summary>
        ///     The whole of np.evaluate: the engine over plain arrays, and the class of the statements' results where an operand
        ///     has one.
        /// </summary>
        /// <param name="expr">The expression.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="where">The write mask, or null.</param>
        /// <param name="dtype">The requested result dtype, or null.</param>
        /// <param name="casting">The cast rule for <paramref name="out"/>, or null.</param>
        /// <param name="order">The layout of a fresh result.</param>
        /// <returns><paramref name="out"/> when given, else a fresh array of the statements' class.</returns>
        /// <exception cref="Exception">Whatever np.evaluate raises.</exception>
        /// <remarks>Subclass-aware, so NumSharp.Build does not weave np.evaluate: the woven path would hand it plain views of the
        ///     operand list and of <paramref name="out"/>, and an expression's own arrays, which it cannot see, as they
        ///     are.</remarks>
        [SubclassAware]
        internal static NDArray Evaluate(NDExpr expr, NDArray[] operands, NDArray @out = null, NDArray where = null, DType dtype = null, string casting = null, char order = 'K')
            => Applies(expr, operands)
                ? WithClass(expr, operands, @out, where, dtype, casting, order)
                : np.ResolveEngine(expr, operands).Evaluate(expr, operands, @out, where, dtype, casting, order);

        /// <summary><see cref="Evaluate"/> over operands that have a class.</summary>
        /// <param name="expr">The expression.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="where">The write mask, or null.</param>
        /// <param name="dtype">The requested result dtype, or null.</param>
        /// <param name="casting">The cast rule for <paramref name="out"/>, or null.</param>
        /// <param name="order">The layout of a fresh result.</param>
        /// <returns><paramref name="out"/> when given, else a fresh array of the statements' class.</returns>
        /// <exception cref="ValueError">A matrix result has more than two axes longer than 1 (<c>shape too large to be a
        ///     matrix.</c>).</exception>
        /// <exception cref="TypeError">A reduction of a matrix has a keyword its method does not take (<c>matrix.sum() got an
        ///     unexpected keyword argument 'keepdims'</c>).</exception>
        /// <exception cref="Exception">Whatever np.evaluate raises over plain arrays.</exception>
        /// <remarks>The scope takes back the plain result a matrix is a view of, and the arrays a reduction was computed
        ///     from.</remarks>
        [NDScoped]
        private static NDArray WithClass(NDExpr expr, NDArray[] operands, NDArray @out, NDArray where, DType dtype, string casting, char order)
        {
            if (NDExprStatementPlan.ReducesInside(expr))
            {
                _ = expr.GetProgram(operands);   // the refusals of the expression itself come before any part of it is computed
                expr = OverItsReductions(expr, operands);
                operands = null;
            }

            // where=, dtype= and order= are refused for a reduction, by the engine.
            if (expr.Holds(NDExprContent.Reduction) && where is null && dtype is null && order is 'K' or 'k')
            {
                var reduced = Reduce(expr, operands, casting is null ? @out : null);
                if (reduced is not null)
                {
                    if (@out is null || ReferenceEquals(reduced, @out))
                        return reduced;
                    // casting= is np.evaluate's own keyword: the function's answer, copied under that rule.
                    np.copyto(@out, reduced, casting);
                    return @out;
                }
            }

            var result = np.ResolveEngine(expr, operands).Evaluate(expr, operands, @out, where, dtype, casting, order);
            return NDSubclass.ArrayWrap(result, @out, WrapperOf(expr, operands), null, null);
        }

        /// <summary>
        ///     Evaluates the reductions inside an expression, each as np.evaluate would (<see cref="Evaluate"/>), and puts their
        ///     answers in their places.
        /// </summary>
        /// <param name="expr">The expression.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>The rest of the expression. It embeds its arrays, the answers among them.</returns>
        /// <exception cref="Exception">Whatever a reduction raises.</exception>
        /// <remarks>A value that calls a delegate and has several readers is evaluated here as well, so that they all read one
        ///     array.</remarks>
        private static NDExpr OverItsReductions(NDExpr expr, NDArray[] operands)
        {
            var once = NDExprStack.WithRoom(() => NDExprSharedNodes.CallsReadByStatements(expr, static _ => false));
            var context = new NDExprBindContext { KeepsLeaves = true };
            if (operands is not null)
                context.InputRewrite = leaf => NDExpr.Arr(operands[leaf.Index]);

            // The rebuilding may start over on a larger stack; an evaluation runs once.
            foreach (var node in NDExprStack.WithRoom(() => NDExprSharedNodes.OperandsFirst(expr, out _)))
            {
                if (ReferenceEquals(node, expr) || !(node is ReduceNode or WeightedAverageNode || once is not null && once.Contains(node)))
                    continue;
                var over = NDExprStack.WithRoom(() => node.BindArrays(context));
                context.Rebuilt.Set(node, NDExpr.Arr(Evaluate(over, null)));
            }

            return NDExprStack.WithRoom(() => expr.BindArrays(context));
        }

        /// <summary>The operand whose class the result of an elementwise expression has.</summary>
        /// <param name="expr">The expression; null for an argument that was left out.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>The operand; null for a plain result, whether no operand is a subclass or a statement left the class
        ///     behind.</returns>
        private static NDArray WrapperOf(NDExpr expr, NDArray[] operands)
        {
            if (expr is null || !Applies(expr, operands))
                return null;
            var wrappers = new NDExprNodeMap<NDArray>();   // of the nodes that compute: leaves have no identity
            if (expr.IsLeaf)
                return Of(expr);
            foreach (var node in NDExprStack.WithRoom(() => NDExprSharedNodes.OperandsFirst(expr, out _)))
            {
                if (!node.KeepsSubclass(operands))
                    continue;
                NDArray wrapper = null;
                for (int k = 0; k < node.OperandCount; k++)
                    wrapper = NDSubclass.WrapperOf(wrapper, Of(node.OperandAt(k)));
                if (wrapper is not null)
                    wrappers.Set(node, wrapper);
            }

            return Of(expr);

            // A plain leaf gives no wrapper: NDSubclass asks for the class of what it is handed.
            NDArray Of(NDExpr node) => node.IsLeaf ? NDSubclass.WrapperOf(LeafArray(node, operands), null) : wrappers.TryGet(node, out var wrapper) ? wrapper : null;
        }

        /// <summary>The array behind a leaf.</summary>
        /// <param name="node">The node.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>The caller's array; null for a node that is no array leaf, and for a position that the evaluation will
        ///     refuse.</returns>
        private static NDArray LeafArray(NDExpr node, NDArray[] operands)
            => node is ArrayNode leaf ? leaf.Array
                : node is InputNode input && operands is not null && input.Index < operands.Length ? operands[input.Index]
                : null;

        /// <summary>
        ///     Runs the function of a reduction over a subclass operand.
        /// </summary>
        /// <param name="expr">The expression, a reduction at its root.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null.</param>
        /// <returns>The function's answer; null when its operands are plain (<c>Sum(Where(m > 0, m, 0))</c>), which the engine
        ///     streams.</returns>
        /// <exception cref="NotSupportedException">A kind without a function here (a new kind's missing arm).</exception>
        /// <exception cref="Exception">Whatever the function or the reduced expression raises.</exception>
        /// <remarks>Subclass-aware, with a stack frame of its own: this is the one place where library code hands a function a matrix
        ///     on purpose, and the caller audit of the tests (<see cref="NDSubclass.AuditInternalCallers"/>) stops here.</remarks>
        [SubclassAware]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static NDArray Reduce(NDExpr expr, NDArray[] operands, NDArray @out)
        {
            // The statements before the reduction, the arguments' ones included, decide.
            var node = expr as ReduceNode;
            var average = expr as WeightedAverageNode;
            var arguments = node?.Arguments;
            NDExpr values = node is not null ? node.StatementOperand : average?.Values;
            if (values is null || WrapperOf(values, operands) is null && WrapperOf(average?.Weights, operands) is null && WrapperOf(arguments?.Initial, operands) is null
                && WrapperOf(arguments?.Where, operands) is null && WrapperOf(arguments?.Mean, operands) is null)
                return null;

            NDArray x = ValueOf(values, operands), result;
            if (average is not null)
            {
                np.AverageResult averaged = np.average(x, average.Axis, ValueOf(average.Weights, operands), keepdims: average.Keepdims);
                return Into(@out, averaged);
            }

            NDArray initial = ValueOf(arguments!.Initial, operands), where = ValueOf(arguments.Where, operands), mean = ValueOf(arguments.Mean, operands);
            var axis = arguments.Axis;
            var dtype = arguments.Dtype;
            bool keepdims = arguments.Keepdims;
            if (node!.IsCountNonzero)
                return Into(@out, np.count_nonzero(x, axis, keepdims));
            if (arguments.IsAverage)
                return Into(@out, (NDArray)np.average(x, axis, null, keepdims: keepdims));
            result = node.Kind switch
            {
                NDExprReduceKind.Sum => node.IsNanFamily ? np.nansum(x, axis, dtype, @out, keepdims, initial, where) : np.sum(x, axis, dtype, @out, keepdims, initial, where),
                NDExprReduceKind.Prod => node.IsNanFamily ? np.nanprod(x, axis, dtype, @out, keepdims, initial, where) : np.prod(x, axis, dtype, @out, keepdims, initial, where),
                NDExprReduceKind.Mean => np.mean(x, axis, dtype, @out, keepdims, where),
                NDExprReduceKind.NanMean => np.nanmean(x, axis, dtype, @out, keepdims, where),
                NDExprReduceKind.Var => np.var(x, axis, dtype, @out, arguments.Ddof, keepdims, where, mean, arguments.Correction),
                NDExprReduceKind.Std => np.std(x, axis, dtype, @out, arguments.Ddof, keepdims, where, mean, arguments.Correction),
                NDExprReduceKind.Min => np.min(x, axis, @out, keepdims, initial, where),
                NDExprReduceKind.Max => np.max(x, axis, @out, keepdims, initial, where),
                NDExprReduceKind.NanMin => np.nanmin(x, axis, @out, keepdims, initial, where),
                NDExprReduceKind.NanMax => np.nanmax(x, axis, @out, keepdims, initial, where),
                NDExprReduceKind.Ptp => np.ptp(x, axis, @out, keepdims),
                NDExprReduceKind.Any => np.any(x, axis, @out, keepdims, where),
                NDExprReduceKind.All => np.all(x, axis, @out, keepdims, where),
                NDExprReduceKind.ArgMax => np.argmax(x, axis, @out, keepdims),
                NDExprReduceKind.ArgMin => np.argmin(x, axis, @out, keepdims),
                _ => throw new NotSupportedException($"np.evaluate has no function for the reduction {node.Kind} of a matrix."),
            };
            return ReferenceEquals(result, @out) ? result : DefaultEngine.AsOwnWriteableResult(result);
        }

        /// <summary>The value of a statement's operand.</summary>
        /// <param name="node">The operand, or null.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>Null for null, the caller's array for a leaf, else a new array for this evaluation's scope.</returns>
        private static NDArray ValueOf(NDExpr node, NDArray[] operands)
            => node is null ? null
                : node is ConstNode literal ? literal.ToOperandArray()
                : LeafArray(node, operands) ?? np.evaluate(node, operands);

        /// <summary>The answer of a function that has no <c>out=</c>, in the caller's.</summary>
        /// <param name="out">The caller's array, or null.</param>
        /// <param name="answer">The answer.</param>
        /// <returns><paramref name="out"/>, or <paramref name="answer"/> as an array of its own.</returns>
        /// <exception cref="UFuncOutputCastingError">The dtype does not go into <paramref name="out"/>.</exception>
        private static NDArray Into(NDArray @out, NDArray answer)
        {
            if (@out is null)
                return DefaultEngine.AsOwnWriteableResult(answer);
            np.copyto(@out, answer);
            return @out;
        }
    }
}
