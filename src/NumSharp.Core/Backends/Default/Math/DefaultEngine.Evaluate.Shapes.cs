using System;
using System.Collections.Generic;
using System.Runtime.ExceptionServices;
using System.Text;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // Operands that do not fit together, as NumPy reports them
        // =============================================================================
        //
        // A fused pass broadcasts every array of an expression at once, and all it can say about a mismatch is that they do not
        // fit. NumPy runs statement after statement and names the operands of the first one that fails: for a * b + c over
        // (3,), (4,) and (2, 3) that is "(3,) (4,) ". So when an evaluation has failed, and only then, the statements are gone
        // through in NumPy's order with their operands' shapes. That happens once, at the entry, over the whole expression: the
        // parts an evaluation is divided into do not run in NumPy's order. For the same reason a statement of its own that is
        // refused for whatever reason (a reduction over an axis that is not there) asks first whether NumPy would have got to it:
        // a power of integers by a negative one, which only its kernel finds, may stand before it as well.
        // =============================================================================

        /// <summary>
        /// Evaluates a program for np.evaluate or a handle: refuses disposed arrays and words a shape error as NumPy does.
        /// </summary>
        /// <param name="program">The program.</param>
        /// <param name="operands">The arrays bound to its inputs.</param>
        /// <param name="supply">What the expression brings to its kernels besides arrays, or null when that is nothing or the
        /// caller has published it.</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="options">The resolved keywords.</param>
        /// <returns>The evaluated array, or <paramref name="out"/> holding it.</returns>
        /// <exception cref="ObjectDisposedException">An array of the call was disposed.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast: the text of NumPy's first statement that
        /// fails.</exception>
        /// <exception cref="ArgumentException"><paramref name="out"/> or the mask does not fit the operands.</exception>
        /// <remarks>A part of an expression is evaluated through <see cref="EvaluateCore"/> instead, so that its error reaches
        /// this method.</remarks>
        private NDArray EvaluateForCaller(NDExprProgram program, NDArray[] operands, NDExprSupply supply, NDArray @out, in NDEvaluateOptions options)
        {
            ThrowIfDisposed(operands, @out, options.Where);
            // (The statements that a shape error names have the views for operands.)
            if (program.Shifts is not null)
                return EvaluateShifted(program.Shifts, operands, supply, @out, options, isWhole: true);
            var outer = supply is null ? null : NDExprSupply.Enter(supply);
            try
            {
                return EvaluateCore(program, operands, @out, ResolveAnyOrder(program, operands, @out, options));
            }
            catch (IncorrectShapeException e)
            {
                ThrowWhatComesFirst(program, operands, @out, options.Where);
                // no statement of its own: a reduction's argument that does not fit, which the reduction has worded already
                ExceptionDispatchInfo.Throw(e);
                throw;
            }
            finally
            {
                if (supply is not null)
                    NDExprSupply.Leave(outer);
            }
        }

        /// <summary>
        /// The shape an evaluation with <c>out=</c> or <c>where=</c> iterates over.
        /// </summary>
        /// <param name="program">The program.</param>
        /// <param name="inputs">Every input of the call.</param>
        /// <param name="ops">Those that are not 0-d parameters.</param>
        /// <param name="inputShape">Their broadcast.</param>
        /// <param name="out">The <c>out=</c>, or null.</param>
        /// <param name="where">The <c>where=</c>, or null.</param>
        /// <returns>The row-major shape.</returns>
        /// <exception cref="ArgumentException">One of the two does not broadcast with the operands, or <paramref name="out"/>
        /// would have to be stretched: NumPy's texts, which name the operands of the last statement.</exception>
        private static Shape JointShape(NDExprProgram program, NDArray[] inputs, NDArray[] ops, Shape inputShape, NDArray @out, NDArray where)
        {
            try
            {
                return ResolveUfuncIterationShape(inputShape, ops, @out, where).Clean();
            }
            catch (ArgumentException e)
            {
                if (TryBroadcast(WithKeywords(new[] { inputShape }, @out, where), out _))
                    throw;   // a stretched out=, whose text names no operand
                Shape[] last = program.Bound is InputNode leaf ? new[] { inputs[leaf.Index].Shape } : Array.Empty<Shape>();
                foreach (var (_, operands) in StatementsOf(program, inputs))
                    last = operands;
                throw new ArgumentException(OperandsDoNotBroadcast(WithKeywords(last, @out, where)).Message, e);
            }
        }

        /// <summary>
        /// Raises the refusal that NumPy's statements come to first, once an evaluation has ended with another.
        /// </summary>
        /// <param name="program">The program of the expression.</param>
        /// <param name="inputs">Every input of the call.</param>
        /// <param name="out">The call's <c>out=</c>, or null.</param>
        /// <param name="where">The call's <c>where=</c>, or null.</param>
        /// <param name="before">Asks about the statements that NumPy runs before this node only; null for all of them.</param>
        /// <exception cref="IncorrectShapeException">A statement's operands do not broadcast.</exception>
        /// <exception cref="ValueError">An integer power before that has a negative exponent.</exception>
        /// <remarks>Returns when every statement's operands fit (an operand that the expression does not read was the cause),
        /// when the first that does not fit is a reduction or a function over whole arrays, which NumPy words in its own way, and
        /// which does so when it runs, and when the expression reads neighbours.</remarks>
        private void ThrowWhatComesFirst(NDExprProgram program, NDArray[] inputs, NDArray @out, NDArray where, NDExpr before = null)
        {
            // Beside a shift a statement has other shapes than its operands, which only the views know: what was raised stands.
            if (NDExprStack.WithRoom(() => NDExprShifts.AreIn(program.Bound)))
                return;

            // What fits, in order, and what of it another one reads.
            var fitting = new List<NDExpr>();
            var read = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            IncorrectShapeException misfit = null;
            foreach (var (node, operands) in StatementsOf(program, inputs))
            {
                if (ReferenceEquals(node, before))
                    break;
                if (!node.TryShapeOver(operands, out _))
                {
                    if (node is not (ReduceNode or WeightedAverageNode or ArrayFunctionNode))
                        misfit = node.Misfit(operands, program) ?? OperandsDoNotBroadcast(ReferenceEquals(node, program.Bound) ? WithKeywords(operands, @out, where) : operands);
                    break;
                }

                fitting.Add(node);
                for (int k = 0; k < node.OperandCount; k++)
                    read.Add(node.OperandAt(k));
            }

            // The largest parts are computed to find out, but nobody expects a call that fails to call a delegate: of a part that has
            // one, only what it reads.
            var types = program.IsText ? null : program.NodeTypes();
            var open = new Stack<NDExpr>();
            for (int i = fitting.Count - 1; i >= 0 && types is not null; i--)
                if (!read.Contains(fitting[i]))
                    open.Push(fitting[i]);
            var seen = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var harmless = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            while (open.TryPop(out var part))
            {
                if (!seen.Add(part))
                    continue;
                if (part.Holds(NDExprContent.Call))
                    for (int k = part.OperandCount - 1; k >= 0; k--)
                        open.Push(part.OperandAt(k));
                else if (NDExprTuplePlan.MayStop(part, types, harmless))
                    EvaluateCore(part.GetProgram(inputs, out var its), its, null).Dispose();
            }

            if (misfit is not null)
                throw misfit;
        }

        /// <summary>The operands of a ufunc call with its <c>out=</c> and <c>where=</c>, in the order NumPy lists them.</summary>
        /// <param name="operands">The inputs' shapes.</param>
        /// <param name="out">The <c>out=</c>, or null.</param>
        /// <param name="where">The <c>where=</c>, or null.</param>
        /// <returns>The shapes.</returns>
        private static Shape[] WithKeywords(Shape[] operands, NDArray @out, NDArray where)
        {
            var all = new List<Shape>(operands);
            if (@out is not null)
                all.Add(@out.Shape);
            if (where is not null)
                all.Add(where.Shape);
            return all.ToArray();
        }

        /// <summary>
        /// Goes through an expression's statements in the order NumPy runs them.
        /// </summary>
        /// <param name="program">The program of the expression.</param>
        /// <param name="inputs">Every input of the call.</param>
        /// <returns>Each node that computes something, with its operands' shapes: <c>()</c> for a number. The walk goes on only
        /// past a statement whose operands fit together.</returns>
        private static IEnumerable<(NDExpr Node, Shape[] Operands)> StatementsOf(NDExprProgram program, NDArray[] inputs)
        {
            var results = new NDExprNodeMap<Shape>();
            var nodes = NDExprStack.WithRoom(() => NDExprSharedNodes.OperandsFirst(program.Bound, out _));
            foreach (var node in nodes)
            {
                var operands = new Shape[node.OperandCount];
                for (int k = 0; k < operands.Length; k++)
                {
                    var operand = node.OperandAt(k);
                    operands[k] = operand is InputNode leaf ? inputs[leaf.Index].Shape
                        : results.TryGet(operand, out var made) ? made
                        : Shape.NewScalar();
                }

                yield return (node, operands);
                if (!node.TryShapeOver(operands, out var result))
                    yield break;
                results.Set(node, result);
            }
        }

        /// <summary>Broadcasts shapes.</summary>
        /// <param name="shapes">The shapes.</param>
        /// <param name="result">Receives the joint shape when they fit.</param>
        /// <returns>False when two of them differ along an axis and neither has one element there.</returns>
        internal static bool TryBroadcast(Shape[] shapes, out Shape result)
        {
            int nd = 0;
            foreach (var shape in shapes)
                nd = Math.Max(nd, shape.NDim);
            var dims = new long[nd];
            Array.Fill(dims, 1L);
            result = default;
            foreach (var shape in shapes)
            {
                var own = shape.dimensions;
                for (int k = 0; k < own.Length; k++)
                {
                    ref long dim = ref dims[nd - own.Length + k];
                    if (own[k] == 1 || own[k] == dim)
                        continue;
                    if (dim != 1)
                        return false;
                    dim = own[k];
                }
            }

            result = new Shape(dims, copy: false);
            return true;
        }

        /// <summary>NumPy's error of a ufunc whose operands do not broadcast.</summary>
        /// <param name="operands">The operands' shapes, in the ufunc's order: the inputs, then <c>out=</c> and
        /// <c>where=</c>.</param>
        /// <returns>The exception, for the caller to throw. Its text ends in a space, as NumPy's does.</returns>
        internal static IncorrectShapeException OperandsDoNotBroadcast(IEnumerable<Shape> operands)
        {
            var text = new StringBuilder("operands could not be broadcast together with shapes ");
            foreach (var shape in operands)
                text.Append(shape.ToPythonTuple()).Append(' ');
            return new IncorrectShapeException(text.ToString());
        }
    }
}
