using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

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
//     from that row, where over a plain array the means line up with the columns;
//   • a function over whole arrays (np.cumsum, np.take: NDExpr.ArrayFunctions.cs): the same. The engine calls its own member for plain
//     arrays; np.* is called here, on arrays of their class;
//   • an operator that a class has for itself: the `*` of a matrix is the matrix product, and a chararray has its own comparisons, `+`,
//     `*` and `%`. The class's operator is called here, on the values of its operands, and the rest of the expression stays one loop.
//     Whether a node is an operator or its function, `m * q` or np.multiply(m, q), it knows itself (NDExpr.IsOperator).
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
                ? WithClass(expr?.ExpandExtensions(), operands, @out, where, dtype, casting, order)
                : np.ResolveEngine(expr, operands).Evaluate(expr, operands, @out, where, dtype, casting, order);

        /// <summary>
        ///     np.evaluate of several expressions: the engine over plain arrays, or one by one where an operand has a class.
        /// </summary>
        /// <param name="exprs">The expressions.</param>
        /// <param name="operands">The operands of positional expressions, or null.</param>
        /// <param name="out">Per expression the caller's result array or null, or null for none.</param>
        /// <returns>The results.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="exprs"/> or one of them is null.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> does not have one entry per expression.</exception>
        /// <exception cref="Exception">Whatever np.evaluate raises for one of them.</exception>
        /// <remarks>Subclass-aware for the reason that <see cref="Evaluate(NDExpr, NDArray[], NDArray, NDArray, DType, string, char)"/>
        ///     is.</remarks>
        [SubclassAware]
        internal static NDArray[] Evaluate(NDExpr[] exprs, NDArray[] operands, NDArray[] @out)
        {
            NDArray first = operands is { Length: > 0 } ? operands[0] : null;
            bool hasClass = NDSubclass.IsOperand(operands);
            foreach (var expr in exprs ?? Array.Empty<NDExpr>())
            {
                first ??= expr?.FirstArray();
                hasClass |= expr is not null && expr.Holds(NDExprContent.Subclass);
            }

            return hasClass ? OneByOne(exprs, operands, @out) : (first?.TensorEngine ?? TensorEngine.Default).Evaluate(exprs, operands, @out);
        }

        /// <summary>np.evaluate of a pair of expressions.</summary>
        /// <param name="exprs">The expressions.</param>
        /// <param name="operands">The operands of positional expressions, or null.</param>
        /// <param name="out">Per expression the caller's result array or null, or null for none.</param>
        /// <returns>The two results.</returns>
        /// <exception cref="Exception">What <see cref="Evaluate(NDExpr[], NDArray[], NDArray[])"/> raises.</exception>
        /// <remarks>np.evaluate returns this one's answer as it is. If it built the pair itself, NumSharp.Build would find no
        ///     subclass-aware computation behind it, weave it, and hand it plain views of <paramref name="operands"/>.</remarks>
        [SubclassAware]
        internal static (NDArray First, NDArray Second) Evaluate((NDExpr First, NDExpr Second) exprs, NDArray[] operands, NDArray[] @out)
        {
            var results = Evaluate(new[] { exprs.First, exprs.Second }, operands, @out);
            return (results[0], results[1]);
        }

        /// <summary>np.evaluate of a triple of expressions, a computation of its own for the reason that the pair's is.</summary>
        /// <param name="exprs">The expressions.</param>
        /// <param name="operands">The operands of positional expressions, or null.</param>
        /// <param name="out">Per expression the caller's result array or null, or null for none.</param>
        /// <returns>The three results.</returns>
        /// <exception cref="Exception">What <see cref="Evaluate(NDExpr[], NDArray[], NDArray[])"/> raises.</exception>
        [SubclassAware]
        internal static (NDArray First, NDArray Second, NDArray Third) Evaluate((NDExpr First, NDExpr Second, NDExpr Third) exprs, NDArray[] operands, NDArray[] @out)
        {
            var results = Evaluate(new[] { exprs.First, exprs.Second, exprs.Third }, operands, @out);
            return (results[0], results[1], results[2]);
        }

        /// <summary>Evaluates several expressions over operands that have a class: each by itself, and a value that calls a delegate and
        ///     has several readers before them.</summary>
        /// <param name="exprs">The expressions.</param>
        /// <param name="operands">The operands of positional expressions, or null.</param>
        /// <param name="out">Per expression the caller's result array or null, or null for none.</param>
        /// <returns>The results, each of the class that its statements give it.</returns>
        /// <exception cref="ArgumentNullException">One of the expressions is null.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> does not have one entry per expression.</exception>
        /// <exception cref="Exception">Whatever np.evaluate raises for one of them.</exception>
        /// <remarks>An <c>out=</c> is written when all are computed, for any of them may be read by the next expression. The arrays that
        ///     stand in for them are plain ones: an <c>out=</c> of a class takes values, and gives none of its own.</remarks>
        [NDScoped]
        private static NDArray[] OneByOne(NDExpr[] exprs, NDArray[] operands, NDArray[] @out)
        {
            if (@out is not null && @out.Length != exprs.Length)
                throw new ValueError(FormattableString.Invariant(
                    $"np.evaluate: out= must have one entry per expression, null for a fresh result ({exprs.Length} expressions, {@out.Length} entries)."));
            // Keep each binding stable across callbacks and the final copies into out=.
            operands = (NDArray[])operands?.Clone();
            @out = (NDArray[])@out?.Clone();
            NDExpr together = new TupleNode((NDExpr[])exprs.Clone()).ExpandExtensions();
            var inPlace = OnlyInPlace(together, operands);
            if (NDExprStack.WithRoom(() => NDExprSharedNodes.CallsReadByStatements(together, static node => node is TupleNode, inPlace)) is not null)
            {
                together = OverItsStatements(together, operands, withRoot: false);
                operands = null;
            }

            var results = new NDArray[exprs.Length];
            for (int i = 0; i < results.Length; i++)
                results[i] = Evaluate(together.OperandAt(i), operands, @out?[i] is { } target ? NDArray.empty_like(target, null, default, 'K', null) : null);
            for (int i = 0; i < results.Length; i++)
                if (@out?[i] is { } target)
                {
                    UnmanagedStorage.Copyto(target, results[i], NPY_CASTING.NPY_SAME_KIND_CASTING);
                    results[i] = target;
                }

            return results;
        }

        /// <summary><see cref="Evaluate(NDExpr, NDArray[], NDArray, NDArray, DType, string, char)"/> over operands that have a class.</summary>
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
        /// <exception cref="Exception">Whatever np.evaluate raises over plain arrays, and the operators of the classes.</exception>
        /// <remarks>The scope takes back the plain result a matrix is a view of, and the arrays a reduction was computed
        ///     from.</remarks>
        [NDScoped]
        private static NDArray WithClass(NDExpr expr, NDArray[] operands, NDArray @out, NDArray where, DType dtype, string casting, char order)
        {
            // A reduction can call a delegate before OverItsStatements binds later inputs.
            if (operands is not null && expr.Holds(NDExprContent.Call))
                operands = (NDArray[])operands.Clone();
            bool hasKeywords = where is not null || dtype is not null || order is not ('K' or 'k');
            bool ofAClass = MayHoldAnOperatorOfAClass(expr, operands);
            if (ofAClass || NDExprStatementPlan.ReducesInside(expr) || expr.Holds(NDExprContent.ArrayFunction) && (expr is not ArrayFunctionNode { Function.IsNumSharpsOwn: false } || hasKeywords))
            {
                // The refusals of the expression itself come before any part of it is computed. An operator that belongs to a class has
                // its own, so of an expression with one only the operand list is checked.
                if (!ofAClass || operands is not null || expr.Holds(NDExprContent.Input))
                    _ = expr.GetProgram(operands);
                expr = OverItsStatements(expr, operands, withRoot: hasKeywords, ofAClass);
                operands = null;

                // The last statement was such an operator: its answer is the result, and has its class.
                if (expr is ArrayNode { Array: var answer } && !hasKeywords && casting is null && @out is null)
                    return answer;
            }

            // where=, dtype= and order= are refused for a reduction, by the engine.
            if ((expr.Holds(NDExprContent.Reduction) || expr is ArrayFunctionNode) && !hasKeywords)
            {
                var reduced = Reduce(expr, operands, casting is null ? @out : null);
                if (reduced is not null)
                {
                    if (@out is null || ReferenceEquals(reduced, @out))
                        return reduced;
                    // casting= is np.evaluate's own keyword: the function's answer, copied under that rule.
                    UnmanagedStorage.Copyto(@out, reduced, DTypeCasting.ParseCasting(casting));
                    return @out;
                }
            }

            var result = np.ResolveEngine(expr, operands).Evaluate(expr, operands, @out, where, dtype, casting, order);
            return NDSubclass.ArrayWrap(result, @out, WrapperOf(expr, operands), null, null);
        }

        /// <summary>
        ///     Evaluates the reductions and the functions over whole arrays inside an expression, each as np.evaluate would
        ///     (<see cref="Evaluate"/>), and the operators that a class has for itself, and puts their answers in their places.
        /// </summary>
        /// <param name="expr">The expression.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <param name="withRoot">Whether a function over whole arrays at the root is one of them: its answer is still to be cast, masked or
        ///     laid out.</param>
        /// <param name="ofAClass">Whether an operator, the root's included, may be a class's
        ///     (<see cref="MayHoldAnOperatorOfAClass"/>).</param>
        /// <returns>The rest of the expression. It embeds its arrays, the answers among them; an answer alone when the root was such an
        ///     operator.</returns>
        /// <exception cref="Exception">Whatever a function or an operator raises.</exception>
        /// <remarks>A value that calls a delegate and has several readers is evaluated here as well, so that they all read one
        ///     array. An operator counts as such a reader, whether or not it turns out to be a class's. The exception is a value that is
        ///     shortened together with what stands beside it (<see cref="OnlyInPlace"/>): each reader computes that.</remarks>
        private static NDExpr OverItsStatements(NDExpr expr, NDArray[] operands, bool withRoot, bool ofAClass = false)
        {
            var inPlace = OnlyInPlace(expr, operands);
            var once = NDExprStack.WithRoom(() => NDExprSharedNodes.CallsReadByStatements(expr, static node => node is ArrayFunctionNode or TupleNode || node.IsOperator, inPlace));
            var context = new NDExprBindContext { KeepsLeaves = true };
            if (operands is not null)
                context.InputRewrite = leaf => NDExpr.Arr(operands[leaf.Index]);

            // The classes of the values so far: of an answer its own, and of what is not computed yet the one its operands give it.
            var kinds = ofAClass ? new NDExprNodeMap<NDSubclassKind>() : null;

            // The rebuilding may start over on a larger stack; an evaluation runs once.
            foreach (var node in NDExprStack.WithRoom(() => NDExprSharedNodes.OperandsFirst(expr, out _)))
            {
                var answer = kinds is not null && IsOfAClass(node) ? OfItsClass(node, context, inPlace) : null;
                if (answer is null && (node is ReduceNode or WeightedAverageNode or ArrayFunctionNode || once is not null && once.Contains(node))
                    && (!ReferenceEquals(node, expr) || withRoot && node is ArrayFunctionNode))
                {
                    var over = NDExprStack.WithRoom(() => node.BindArrays(context));
                    answer = Evaluate(over, null);
                }

                if (answer is not null)
                    context.Rebuilt.Set(node, NDExpr.Arr(answer));
                kinds?.Set(node, answer is not null ? NDSubclass.KindOf(answer) : KindOverOperands(node));
            }

            return NDExprStack.WithRoom(() => expr.BindArrays(context));

            NDSubclassKind KindOf(NDExpr node) => node.IsLeaf ? NDSubclass.KindOf(LeafArray(node, operands)) : kinds.TryGet(node, out var kind) ? kind : NDSubclassKind.None;

            bool IsOfAClass(NDExpr node)
            {
                if (node.IsOperator)
                    for (int i = 0; i < node.OperandCount; i++)
                        if (HasItsOwn(KindOf(node.OperandAt(i)), node))
                            return true;
                return false;
            }

            NDSubclassKind KindOverOperands(NDExpr node)
            {
                var kind = NDSubclassKind.None;
                for (int i = 0; i < node.OperandCount; i++)
                    kind = Wrapping(kind, KindOf(node.OperandAt(i)));
                return kind == NDSubclassKind.None || node.KeepsSubclass(operands) ? kind : NDSubclassKind.None;
            }
        }

        /// <summary>The values of an expression that no reader can have as an array of its own, because a <see cref="NDExpr.Shift"/> in them
        ///     shortens what stands beside them as well (<see cref="NDExprShifts"/>).</summary>
        /// <param name="expr">The expression, or a tuple of several.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>The values, or null when there are none.</returns>
        private static HashSet<NDExpr> OnlyInPlace(NDExpr expr, NDArray[] operands)
            => NDExprStack.WithRoom(() => NDExprShifts.OnlyInPlace(expr, leaf => LeafArray(leaf, operands)?.Shape ?? Shape.NewScalar()));

        /// <summary>
        ///     Whether an operator of an expression may belong to the class of an operand, so that it has to be looked for statement by
        ///     statement (<see cref="OverItsStatements"/>).
        /// </summary>
        /// <param name="expr">The expression.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>False when none does. True when one was found, or when the expression is too large to look through here. A reduction and
        ///     a function of a matrix count as matrices, and a chararray's comparison as a chararray, so what was found may turn out not to
        ///     be one.</returns>
        /// <remarks>Every evaluation over a matrix asks, so it allocates nothing: a node with several readers is visited by each of them,
        ///     which the limit of the visits keeps short.</remarks>
        private static bool MayHoldAnOperatorOfAClass(NDExpr expr, NDArray[] operands)
        {
            int visits = 256;
            bool found = false;
            KindOf(expr);
            return found;

            NDSubclassKind KindOf(NDExpr node)
            {
                if (node.IsLeaf)
                    return NDSubclass.KindOf(LeafArray(node, operands));
                found |= --visits < 0;
                var kind = NDSubclassKind.None;
                for (int i = 0; i < node.OperandCount && !found; i++)
                {
                    var operand = KindOf(node.OperandAt(i));
                    found |= node.IsOperator && HasItsOwn(operand, node);
                    kind = Wrapping(kind, operand);
                }

                return found || kind == NDSubclassKind.None || !node.KeepsSubclass(operands) ? NDSubclassKind.None : kind;
            }
        }

        /// <summary>The class of the two that wraps the result of a ufunc: a matrix's priority is the higher one.</summary>
        /// <param name="chosen">The class of the operands before.</param>
        /// <param name="next">The class of the next operand.</param>
        /// <returns>The class.</returns>
        private static NDSubclassKind Wrapping(NDSubclassKind chosen, NDSubclassKind next) => chosen == NDSubclassKind.None || next == NDSubclassKind.Matrix ? next : chosen;

        /// <summary>The answer of an operator that the class of an operand may have for itself.</summary>
        /// <param name="node">The operator.</param>
        /// <param name="context">The pass that rebuilds the expression. The values of the operands take their places in it, so whatever
        ///     else reads one reads the same array.</param>
        /// <param name="inPlace">The values that do not (<see cref="OnlyInPlace"/>), or null.</param>
        /// <returns>The answer; null where no value turns out to have such a class, as in <c>np.equal(t, "a") * 2</c> of a chararray: the
        ///     operator is the function then, and stays in the expression.</returns>
        /// <exception cref="ObjectDisposedException">An operand was disposed.</exception>
        /// <exception cref="Exception">Whatever the operator or one of its operands raises.</exception>
        private static NDArray OfItsClass(NDExpr node, NDExprBindContext context, HashSet<NDExpr> inPlace)
        {
            // A comparison with null has one operand, its left one, and the other value stays null: Python's None.
            var values = new NDArray[2];
            for (int i = 0; i < node.OperandCount; i++)
            {
                var operand = node.OperandAt(i);
                var over = NDExprStack.WithRoom(() => operand.BindArrays(context));
                var value = values[i] = ValueOf(over, null);
                if (value.IsDisposed)
                    throw DefaultEngine.OverADisposedArray("an operand of a matrix's or a chararray's operator");
                if (!operand.IsLeaf && inPlace?.Contains(operand) != true)
                    context.Rebuilt.Set(operand, NDExpr.Arr(value));
            }

            return HasItsOwn(NDSubclass.KindOf(values[0]), node) || HasItsOwn(NDSubclass.KindOf(values[1]), node) ? CallOperator(node, values[0], values[1]) : null;
        }

        /// <summary>Whether a class has an operator for itself.</summary>
        /// <param name="kind">The class.</param>
        /// <param name="node">The operator.</param>
        /// <returns>True for the <c>*</c> of a matrix, and for a chararray's comparisons, <c>+</c>, <c>*</c> and <c>%</c>. All others are
        ///     ndarray's, the ufuncs.</returns>
        private static bool HasItsOwn(NDSubclassKind kind, NDExpr node) => kind switch
        {
            NDSubclassKind.Matrix => node is BinaryNode { Op: BinaryOp.Multiply },
            NDSubclassKind.CharArray => node is not BinaryNode arithmetic || arithmetic.Op is BinaryOp.Add or BinaryOp.Multiply or BinaryOp.Mod,
            _ => false,
        };

        /// <summary>Calls the operator of a class, the left operand's if both have one.</summary>
        /// <param name="node">The operator.</param>
        /// <param name="a">The value on its left.</param>
        /// <param name="b">The value on its right, or null for <c>None</c>.</param>
        /// <returns>The operator's answer.</returns>
        /// <exception cref="Exception">Whatever the operator raises.</exception>
        /// <remarks>C# finds an operator by the static types, so each is written out. Subclass-aware, with a stack frame of its own, like
        ///     <see cref="Reduce"/>.</remarks>
        [SubclassAware]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static NDArray CallOperator(NDExpr node, NDArray a, NDArray b)
        {
            bool isLeft = HasItsOwn(NDSubclass.KindOf(a), node);
            if ((isLeft ? a : b) is NDMatrix)
                return a is NDMatrix matrix ? matrix * b : a * (NDMatrix)b;

            // A C# string is Python's str there, which has methods of its own, and not an array of one. (The cast keeps it a string: the
            // two arms would otherwise meet in NDArray, which a string converts to.)
            object x = a.WasPythonStr ? (object)a.PythonStrText : a, y = b is { WasPythonStr: true } ? (object)b.PythonStrText : b;
            NDCharArray left = isLeft ? (NDCharArray)a : null, right = isLeft ? null : (NDCharArray)b;
            if (node is BinaryNode binary)
                return binary.Op switch
                {
                    BinaryOp.Add => left is not null ? left + y : x + right,
                    BinaryOp.Multiply => left is not null ? left * y : x * right,
                    _ => left is not null ? left % y : x % right,
                };
            return (node is ComparisonNode comparison ? comparison.Op : ((NDExprCompareWithNone)((FunctionNode)node).Function).Op) switch
            {
                ComparisonOp.Equal => left is not null ? left == y : x == right,
                ComparisonOp.NotEqual => left is not null ? left != y : x != right,
                ComparisonOp.Less => left is not null ? left < y : x < right,
                ComparisonOp.LessEqual => left is not null ? left <= y : x <= right,
                ComparisonOp.Greater => left is not null ? left > y : x > right,
                _ => left is not null ? left >= y : x >= right,
            };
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
        ///     Runs the function of a reduction, or one over whole arrays, on operands of a class.
        /// </summary>
        /// <param name="expr">The expression, such a function at its root.</param>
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
            if (expr is ArrayFunctionNode { Function.IsNumSharpsOwn: true })
            {
                var wrapper = WrapperOf(expr, operands);
                if (wrapper is null)
                    return null;
                var own = NDSubclass.ArrayWrap(np.ResolveEngine(expr, operands).Evaluate(expr, operands), null, wrapper, null, null);
                return @out is null ? own : Into(@out, own);
            }

            if (expr is ArrayFunctionNode call)
            {
                var given = new NDArray[call.OperandCount];
                bool any = false;
                for (int i = 0; i < given.Length; i++)
                    any |= WrapperOf(call.OperandAt(i), operands) is not null;
                if (!any)
                    return null;
                for (int i = 0; i < given.Length; i++)
                    given[i] = ValueOf(call.OperandAt(i), operands);
                var answer = CallOver(call.Function, given, @out);
                if (@out is not null)
                    return ReferenceEquals(answer, @out) ? answer : Into(@out, answer);

                // np.diff without a difference to take gives its operand back, which is not the caller's to write into. (Any other
                // answer with a class is a view too, of a buffer that nothing else holds.)
                foreach (var operand in given)
                    if (NDMemOverlap.SolveMayShareMemory(answer, operand, maxWork: 0) != MemOverlap.No)
                        return np.copy(answer, 'K', subok: true);
                return DefaultEngine.AsOwnWriteableResult(answer);
            }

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
                NDExprReduceKind.NanVar => np.nanvar(x, axis, dtype, @out, arguments.Ddof, keepdims, where, mean, arguments.Correction),
                NDExprReduceKind.NanStd => np.nanstd(x, axis, dtype, @out, arguments.Ddof, keepdims, where, mean, arguments.Correction),
                NDExprReduceKind.NanArgMax => np.nanargmax(x, axis, @out, keepdims),
                NDExprReduceKind.NanArgMin => np.nanargmin(x, axis, @out, keepdims),
                NDExprReduceKind.Median => np.median(x, axis, @out, keepdims: keepdims),
                NDExprReduceKind.NanMedian => np.nanmedian(x, axis, @out, keepdims: keepdims),
                _ => throw new NotSupportedException($"np.evaluate has no function for the reduction {node.Kind} of a matrix."),
            };
            return ReferenceEquals(result, @out) ? result : DefaultEngine.AsOwnWriteableResult(result);
        }

        /// <summary>
        ///     Calls the np.* function of a function over whole arrays, which follows the class of what it is given.
        /// </summary>
        /// <param name="function">The function.</param>
        /// <param name="given">Its operands, a matrix among them.</param>
        /// <param name="out">NumPy's <c>out=</c>, or null; a function that has none leaves it to the caller.</param>
        /// <returns>The function's answer.</returns>
        /// <exception cref="NotSupportedException">A function without its call here (a new one's missing arm).</exception>
        /// <exception cref="Exception">Whatever the function raises.</exception>
        /// <remarks>Subclass-aware, with a stack frame of its own, like <see cref="Reduce"/>.</remarks>
        [SubclassAware]
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static NDArray CallOver(NDExprArrayFunction function, NDArray[] given, NDArray @out)
        {
            var x = given[0];
            return function switch
            {
                NDExprIsIn f => np.isin(x, given[1], f.IsUnique, f.IsInverted, f.Kind),
                NDExprArrayNanToNum f => np.nan_to_num(x, nan: f.Fill(given, 0), posinf: f.Fill(given, 1), neginf: f.Fill(given, 2)),
                NDExprTake f => np.take(x, given[1], f.Axis, @out, f.Mode),
                NDExprScan { SkipsNaN: false } f => f.Total == NDExprReduceKind.Sum ? np.cumsum(x, f.Axis, f.Dtype, @out) : np.cumprod(x, f.Axis, f.Dtype, @out),
                NDExprScan f => f.Total == NDExprReduceKind.Sum ? np.nancumsum(x, f.Axis, f.Dtype, @out) : np.nancumprod(x, f.Axis, f.Dtype, @out),
                NDExprCumulative f => f.Total == NDExprReduceKind.Sum
                    ? np.cumulative_sum(x, f.Axis, f.Dtype, @out, f.HasInitial)
                    : np.cumulative_prod(x, f.Axis, f.Dtype, @out, f.HasInitial),
                NDExprDiff f => np.diff(x, f.N, f.Axis, f.HasPrepend ? given[1] : null, f.HasAppend ? given[^1] : null),
                NDExprEdiff1d f => np.ediff1d(x, f.HasEnd ? given[1] : null, f.HasBegin ? given[^1] : null),
                NDExprTrapezoid f => np.trapezoid(x, f.HasX ? given[1] : null, f.Dx, f.Axis),
                NDExprUnwrap f => np.unwrap(x, f.Discont, f.Axis, f.HasPeriod ? given[1] : null),
                NDExprQuantile { SkipsNaN: false } f => f.IsPercentile
                    ? np.percentile(x, given[1], f.Axis, @out, false, f.Method, f.Keepdims, given.Length > 2 ? given[2] : null)
                    : np.quantile(x, given[1], f.Axis, @out, false, f.Method, f.Keepdims, given.Length > 2 ? given[2] : null),
                NDExprQuantile f => f.IsPercentile
                    ? np.nanpercentile(x, given[1], f.Axis, @out, false, f.Method, f.Keepdims, given.Length > 2 ? given[2] : null)
                    : np.nanquantile(x, given[1], f.Axis, @out, false, f.Method, f.Keepdims, given.Length > 2 ? given[2] : null),
                _ => throw new NotSupportedException($"np.evaluate has no function for np.{function.Name} of a matrix."),
            };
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
            DefaultEngine.ValidateOutCast(answer.typecode, @out.typecode, "evaluate", NPY_CASTING.NPY_SAME_KIND_CASTING);
            UnmanagedStorage.Copyto(@out, answer, NPY_CASTING.NPY_UNSAFE_CASTING);
            return @out;
        }
    }
}
