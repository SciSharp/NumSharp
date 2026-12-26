using System;
using System.Collections.Generic;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Layouts.cs — how the arrays of NumPy's statements lie in memory
// =============================================================================
//
// a * 2 + b is two statements to NumPy, and the first one makes an array. A fused kernel never makes it, but how it would have
// lain in memory still shows: in the strides of the final result, in the order np.sum adds the elements (and so in the last bits
// of the sum), and in which loop np.power runs (NDExpr.Steps.cs).
//
// A ufunc lays its result out in the order its operands have: the axes by falling stride, where an operand has no say about an
// axis it repeats along, and row-major order wins when two operands disagree. np.where and np.clip do the same. The layout
// therefore depends on the statements and not on the arrays the expression reads. Of a broadcast row r and a column-major b,
// r + b is column-major, because r has no say; r * 2 + b is row-major, because r * 2 is an array of its own, in row-major order.
//
// Five functions have another rule (NDExprLayout). The engine follows the statements only when the operands of a call leave the
// answer open (DefaultEngine.Evaluate.Layouts.cs): for most calls they all agree, and then every statement does.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>How the array that NumPy makes for one node lies in memory.</summary>
    internal enum NDExprLayout : byte
    {
        /// <summary>In the order of the operands: a ufunc, np.where, np.clip.</summary>
        LikeTheOperands = 0,

        /// <summary>Row-major whatever the operands are: np.select, which fills a new array and copies into it.</summary>
        RowMajor,

        /// <summary>By the operand's strides alone (astype and other copies). An axis the operand repeats along has stride 0 and
        ///     comes out innermost, where a ufunc would leave it in its place.</summary>
        SortedStrides,

        /// <summary>A view of the operand: np.real of real numbers.</summary>
        View,

        /// <summary>A view of every second number of the operand: np.real and np.imag of complex numbers.</summary>
        ViewOfHalves,

        /// <summary>Column-major when the operand is, else row-major: np.imag of real numbers, a new array of zeros, and np.round
        ///     to some decimals.</summary>
        RowMajorUnlessFortran,
    }

    public abstract partial class NDExpr
    {
        /// <summary>How the array NumPy makes for this node lies in memory.</summary>
        /// <param name="types">The typing pass's node→dtype table.</param>
        /// <returns><see cref="NDExprLayout.LikeTheOperands"/> for nearly every node.</returns>
        internal virtual NDExprLayout ResultLayout(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => NDExprLayout.LikeTheOperands;
    }

    public sealed partial class CastNode
    {
        /// <inheritdoc/>
        internal override NDExprLayout ResultLayout(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => NDExprLayout.SortedStrides;
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        internal override NDExprLayout ResultLayout(IReadOnlyDictionary<NDExpr, NPTypeCode> types)
            => _op == UnaryOp.Round ? NDExprLayouts.OfRound(types[_child], 0)
                : _op is not (UnaryOp.Real or UnaryOp.Imag) ? NDExprLayout.LikeTheOperands
                : types[_child] == NPTypeCode.Complex ? NDExprLayout.ViewOfHalves
                : _op == UnaryOp.Real ? NDExprLayout.View
                : NDExprLayout.RowMajorUnlessFortran;
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override NDExprLayout ResultLayout(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => NDExprLayouts.OfRound(types[_child], _decimals);
    }

    /// <summary>
    ///     The statements NumPy runs for one expression, as far as the layout of their results goes.
    /// </summary>
    /// <remarks>Immutable and shared by the calls of its program.</remarks>
    internal sealed class NDExprLayouts
    {
        /// <summary>One statement.</summary>
        /// <param name="Rule">How its result lies in memory.</param>
        /// <param name="Operands">What it reads that has axes: an input of the program, or -1 - the position of an earlier
        ///     statement. Literals and 0-d parameters are left out, for they have no say.</param>
        internal readonly record struct Statement(NDExprLayout Rule, int[] Operands);

        /// <summary>The statements, each after those it reads; the expression itself is the last. Empty for an expression that is
        ///     an input or reads no array.</summary>
        internal readonly Statement[] Statements;

        /// <summary>
        ///     Whether operands that all lie in one order give a result in that order. It is so when every statement goes by its
        ///     operands; np.select, np.imag and np.round to some decimals do not.
        /// </summary>
        internal readonly bool KeepOneOrder;

        /// <summary>Whether a statement looks at the strides of an operand that repeats itself (astype), which the others
        ///     ignore.</summary>
        internal readonly bool SortStrides;

        /// <summary>Whether the expression's value is a view: np.real, or np.imag of complex numbers. Any other expression with a
        ///     statement is an array of its own.</summary>
        internal bool IsView => Statements.Length > 0 && Statements[^1].Rule is NDExprLayout.View or NDExprLayout.ViewOfHalves;

        /// <summary>Whether NumPy makes no array on the way to the value: it is an input of the program, or a view of one, and lies
        ///     as the caller's array does.</summary>
        internal readonly bool LiesInAnInput;

        /// <summary>Whether the value is every second number of an array of complex ones, over which NumPy's loops go in steps of
        ///     two.</summary>
        internal readonly bool IsOfHalves;

        private readonly NDExprNodeMap<int> _positions;

        /// <summary>Stores the statements; only <see cref="Of"/> collects them.</summary>
        /// <param name="statements">The statements.</param>
        /// <param name="positions">Each node's position among them.</param>
        private NDExprLayouts(Statement[] statements, NDExprNodeMap<int> positions)
        {
            Statements = statements;
            _positions = positions;
            KeepOneOrder = true;
            foreach (var statement in statements)
            {
                KeepOneOrder &= statement.Rule is not (NDExprLayout.RowMajor or NDExprLayout.RowMajorUnlessFortran);
                SortStrides |= statement.Rule == NDExprLayout.SortedStrides;
            }

            // Through the views to what they view: a statement's result, or an input.
            int at = statements.Length - 1;
            for (; at >= 0 && statements[at].Rule is NDExprLayout.View or NDExprLayout.ViewOfHalves; at = -1 - statements[at].Operands[0])
                IsOfHalves |= statements[at].Rule == NDExprLayout.ViewOfHalves;
            LiesInAnInput = at < 0;
        }

        /// <summary>How the result of np.round lies: <c>PyArray_Round</c> copies complex numbers, and integers that keep all their
        ///     digits; without decimals it is the rint ufunc; otherwise it computes into <c>PyArray_Empty(...,
        ///     PyArray_ISFORTRAN(a))</c>.</summary>
        /// <param name="type">The dtype of the rounded array.</param>
        /// <param name="decimals">The decimals.</param>
        /// <returns>The rule.</returns>
        internal static NDExprLayout OfRound(NPTypeCode type, int decimals)
            => type == NPTypeCode.Complex || decimals >= 0 && (type.IsInteger() || type == NPTypeCode.Char) ? NDExprLayout.SortedStrides
                : decimals == 0 ? NDExprLayout.LikeTheOperands
                : NDExprLayout.RowMajorUnlessFortran;

        /// <summary>The position of the statement that makes a node's value.</summary>
        /// <param name="node">A node of the expression that reads an array.</param>
        /// <returns>Its position in <see cref="Statements"/>.</returns>
        /// <exception cref="KeyNotFoundException">The node is an input, or reads no array: a caller's mistake.</exception>
        internal int PositionOf(NDExpr node)
            => _positions.TryGet(node, out int at) ? at : throw new KeyNotFoundException($"{node.GetType().Name} is no statement of this expression.");

        /// <summary>
        ///     Lists the statements of an expression.
        /// </summary>
        /// <param name="root">The expression, bound.</param>
        /// <param name="types">The typing pass's table of it.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <returns>The statements.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprLayouts Of(NDExpr root, IReadOnlyDictionary<NDExpr, NPTypeCode> types, bool[] isParam)
        {
            var statements = new List<Statement>();
            var positions = new NDExprNodeMap<int>();
            var operands = new List<int>();
            foreach (var node in NDExprSharedNodes.OperandsFirst(root, out _))
            {
                operands.Clear();
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var operand = node.OperandAt(k);
                    if (operand is InputNode leaf)
                    {
                        if (isParam is null || !isParam[leaf.Index])
                            operands.Add(leaf.Index);
                    }
                    else if (!operand.IsLeaf && positions.TryGet(operand, out int at))
                        operands.Add(-1 - at);
                }

                if (operands.Count == 0)
                    continue;   // a number
                positions.Set(node, statements.Count);
                statements.Add(new Statement(node.ResultLayout(types), operands.ToArray()));
            }

            return new NDExprLayouts(statements.ToArray(), positions);
        }
    }
}
