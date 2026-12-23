using System;
using System.Collections.Generic;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // The memory order of the array NumPy's statements make
        // =============================================================================
        //
        // NDExpr.Layouts.cs says what decides it. Following every statement of every call would cost more than most kernels
        // over small arrays, and it is seldom needed:
        //   • no operand has anything against row-major order: then no statement has, and the result is row-major;
        //   • all operands have one shape and one order: every statement keeps it (but for np.select and np.imag).
        // What remains is a call whose operands disagree, or a column-major one beside a repeated one. There the statements are
        // followed one by one, over the strides alone.
        // =============================================================================

        /// <summary>
        /// The memory order of the result of an expression, as NumPy's statements would leave it.
        /// </summary>
        /// <param name="program">The expression's program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="ops">Those that are not 0-d parameters (<see cref="NDExprProgram.IteratorOperands"/>).</param>
        /// <param name="where">The call's <c>where=</c>, an operand of the last statement; null for none.</param>
        /// <param name="shape">The shape of the result.</param>
        /// <returns>The logical axes, outermost first, or null for row-major order: the usual answer.</returns>
        private static int[] NumPyMemoryOrder(NDExprProgram program, NDArray[] inputs, NDArray[] ops, NDArray where, Shape shape)
        {
            if (shape.NDim <= 1 || ops.Length == 0 || IsRowMajor(program, ops, where))
                return null;
            var layouts = program.Layouts;
            int[] order;
            if (layouts.Statements.Length == 0)
            {
                // The expression is one of the inputs, or a number, which has no say.
                var voters = new List<NDArray>(2);
                if (program.Bound is InputNode leaf)
                    voters.Add(inputs[leaf.Index]);
                if (where is not null)
                    voters.Add(where);
                order = NumPyIteratorAxisOrder(voters.ToArray(), shape);
            }
            else if (!layouts.KeepOneOrder || (order = SharedOrder(ops, where)) is null)
                order = FollowStatements(layouts, layouts.Statements.Length - 1, inputs, where, shape, out _);
            for (int i = 0; i < order.Length; i++)
                if (order[i] != i)
                    return order;
            return null;
        }

        /// <summary>
        /// The keywords of a call with <c>order='A'</c> replaced by the order it comes to: column-major when every operand of
        /// NumPy's last statement is F-contiguous, else row-major.
        /// </summary>
        /// <param name="program">The expression's program.</param>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="out">The call's <c>out=</c>, which keeps its own layout; null for a fresh result.</param>
        /// <param name="options">The keywords.</param>
        /// <returns>The keywords the evaluation runs with. A reduction's stay as they are, for it to refuse; so do those of a program
        /// over text, whose last statement answers for itself (<see cref="AnyOrderOfStage"/>), and of one that runs in statements:
        /// what its last one reads is known when the others have run (<see cref="EvaluateStatementPlan"/>).</returns>
        /// <exception cref="ArgumentException">The mask is no bool array, or the operands do not fit together: the refusals of the
        /// evaluation itself.</exception>
        /// <remarks>
        /// NumPy asks about the operands of the ufunc that is called with the keyword (<c>npyiter_apply_forced_iteration_order</c>),
        /// and those of the last statement are the results of the statements before it: <c>np.add(a * 2, b, order='A')</c> of
        /// column-major arrays with a gap is column-major, although no array of the expression is F-contiguous. A 1-D or a
        /// repeating operand counts as what its flags say. A function without the keyword (np.where) is held to the same rule.
        /// </remarks>
        private static NDEvaluateOptions ResolveAnyOrder(NDExprProgram program, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options)
        {
            if (options.Order is not ('A' or 'a') || @out is not null || program.TextPlan is not null || program.StatementPlan is not null || program.IsReduction)
                return options;
            if (options.HasWhere)
                ValidateWhereMask(options.Where);

            var ops = program.IteratorOperands(inputs);
            if (ops.Length == 0)
                return options.WithOrder('C');
            Shape shape = ResolveInputShape(ops);
            if (options.HasWhere)
                shape = JointShape(program, inputs, ops, shape, null, options.Where);

            bool isColumnMajor;
            if (shape.NDim <= 1)
                isColumnMajor = false;   // both orders are the same
            else if (program.Layouts.Statements.Length == 0)
                isColumnMajor = (program.Bound is not InputNode leaf || inputs[leaf.Index].Shape.IsFContiguous) && options.Where?.Shape.IsFContiguous != false;
            else
                isColumnMajor = FollowStatements(program.Layouts, program.Layouts.Statements.Length - 1, inputs, options.Where, shape, out _, isAny: true)[0] != 0;
            return options.WithOrder(isColumnMajor ? 'F' : 'C');
        }

        /// <summary>
        /// The array NumPy makes for one node of an expression, described: its shape, dense, in NumPy's memory order.
        /// </summary>
        /// <param name="program">The expression's program.</param>
        /// <param name="node">A node of <see cref="NDExprProgram.Bound"/> that computes something from arrays.</param>
        /// <param name="reads">The streamed inputs it is computed from.</param>
        /// <param name="inputs">Every input of the call.</param>
        /// <returns>The layout.</returns>
        /// <exception cref="IncorrectShapeException">The inputs it reads do not broadcast.</exception>
        private static Shape NumPyResultLayout(NDExprProgram program, NDExpr node, int[] reads, NDArray[] inputs)
        {
            var ops = Array.ConvertAll(reads, i => inputs[i]);
            Shape shape = ResolveInputShape(ops);
            if (shape.NDim <= 1 || IsRowMajor(program, ops, null))
                return shape;
            FollowStatements(program.Layouts, program.Layouts.PositionOf(node), inputs, null, shape, out var layout);
            return layout;
        }

        /// <summary>
        /// Whether no operand has anything against row-major order, so that no statement over them has.
        /// </summary>
        /// <param name="program">The program they are operands of.</param>
        /// <param name="ops">The operands.</param>
        /// <param name="where">The mask, or null.</param>
        /// <returns>True when each one's strides fall from the first axis to the last, axes it is repeated along left out.</returns>
        private static bool IsRowMajor(NDExprProgram program, NDArray[] ops, NDArray where)
        {
            foreach (var op in ops)
            {
                // astype puts an axis with stride 0 innermost, so to it a repeated row is not in row-major order.
                if (!StridesFall(op.Shape) || op.Shape.IsBroadcasted && program.Layouts.SortStrides)
                    return false;
            }

            return where is null || StridesFall(where.Shape);
        }

        /// <summary>Whether an array's strides fall, in magnitude, from the first axis to the last.</summary>
        /// <param name="shape">The array's shape. Axes of one element or stride 0 are left out.</param>
        /// <returns>True for every row-major array and for its slices.</returns>
        private static bool StridesFall(in Shape shape)
        {
            if (shape.IsContiguous)
                return true;
            var dims = shape.dimensions;
            var strides = shape.strides;
            long outer = long.MaxValue;
            for (int k = 0; k < dims.Length; k++)
            {
                if (dims[k] == 1 || strides[k] == 0)
                    continue;
                long stride = Math.Abs(strides[k]);
                if (stride > outer)
                    return false;
                outer = stride;
            }

            return true;
        }

        /// <summary>
        /// The memory order of all operands, when they have the same dimensions, one order, and none repeats itself: the order of
        /// every statement over them.
        /// </summary>
        /// <param name="ops">The operands, at least one.</param>
        /// <param name="where">The mask, or null.</param>
        /// <returns>The logical axes, outermost first, or null when they differ.</returns>
        private static int[] SharedOrder(NDArray[] ops, NDArray where)
        {
            Shape first = ops[0].Shape;
            int[] order = NumPyIteratorAxisOrder(new[] { ops[0] }, first);
            foreach (var op in ops)
                if (!HasOrder(op.Shape, first, order))
                    return null;
            return where is null || HasOrder(where.Shape, first, order) ? order : null;

            static bool HasOrder(in Shape shape, in Shape first, int[] order)
            {
                if (shape.IsBroadcasted || !SameDims(shape, first))
                    return false;
                long outer = long.MaxValue;
                foreach (int axis in order)
                {
                    if (shape.dimensions[axis] == 1)
                        continue;
                    long stride = Math.Abs(shape.strides[axis]);
                    if (stride > outer)
                        return false;
                    outer = stride;
                }

                return true;
            }
        }

        /// <summary>Up to this many numbers per table, <see cref="FollowStatements"/> keeps its tables on the stack: a dozen arrays of
        /// four axes.</summary>
        private const int FollowOnStack = 48;

        /// <summary>
        /// Finds the memory order of a statement's result by way of the statements before it.
        /// </summary>
        /// <param name="layouts">The statements.</param>
        /// <param name="last">The position of the one asked about.</param>
        /// <param name="inputs">Every input of the call; those the statement depends on broadcast into
        /// <paramref name="shape"/>.</param>
        /// <param name="where">The call's <c>where=</c> when <paramref name="last"/> takes it, or null.</param>
        /// <param name="shape">The shape of its result.</param>
        /// <param name="layout">Receives the result's shape with its strides, dense.</param>
        /// <param name="isAny">Whether that statement is called with <c>order='A'</c>; the ones before it keep NumPy's default.</param>
        /// <returns>The logical axes, outermost first.</returns>
        private static int[] FollowStatements(NDExprLayouts layouts, int last, NDArray[] inputs, NDArray where, in Shape shape, out Shape layout, bool isAny = false)
        {
            int nd = shape.NDim;
            var dims = shape.dimensions;
            var statements = layouts.Statements;
            // Per array its strides, the last axis first as NpyIter keeps them: the inputs, then the statements' results, then the
            // mask. And per axis whether the array is longer than one element along it, for a repeated axis has stride 0 as well.
            int arrays = inputs.Length + last + 2, cells = arrays * nd;
            Span<long> strides = cells <= FollowOnStack ? stackalloc long[FollowOnStack] : new long[cells];
            Span<bool> isLong = cells <= FollowOnStack ? stackalloc bool[FollowOnStack] : new bool[cells];
            Span<long> votes = stackalloc long[FollowOnStack];
            Span<int> order = nd <= FollowOnStack ? stackalloc int[FollowOnStack] : new int[nd];
            order = order[..nd];
            for (int i = 0; i < inputs.Length; i++)
                ReadStrides(inputs[i].Shape, strides.Slice(i * nd, nd), isLong.Slice(i * nd, nd));
            if (where is not null)
                ReadStrides(where.Shape, strides.Slice((arrays - 1) * nd, nd), isLong.Slice((arrays - 1) * nd, nd));

            for (int s = 0; s <= last; s++)
            {
                var (rule, operands) = statements[s];
                var own = strides.Slice((inputs.Length + s) * nd, nd);
                var axes = isLong.Slice((inputs.Length + s) * nd, nd);
                var first = strides.Slice(ArrayOf(operands[0]) * nd, nd);
                foreach (int operand in operands)
                {
                    var theirs = isLong.Slice(ArrayOf(operand) * nd, nd);
                    for (int d = 0; d < nd; d++)
                        axes[d] |= theirs[d];
                }

                for (int d = 0; d < nd; d++)
                    order[d] = d;
                if (isAny && s == last)
                {
                    bool isColumnMajor = where is null || IsColumnMajor(strides.Slice((arrays - 1) * nd, nd), isLong.Slice((arrays - 1) * nd, nd), dims);
                    foreach (int operand in operands)
                        isColumnMajor &= IsColumnMajor(strides.Slice(ArrayOf(operand) * nd, nd), isLong.Slice(ArrayOf(operand) * nd, nd), dims);
                    if (isColumnMajor)
                        order.Reverse();
                }
                else switch (rule)
                {
                    case NDExprLayout.View or NDExprLayout.ViewOfHalves when s != last:
                        // Not a new array. In numbers of its own dtype, each step over a complex number is a step over two.
                        for (int d = 0; d < nd; d++)
                            own[d] = rule == NDExprLayout.View ? first[d] : 2 * first[d];
                        continue;
                    case NDExprLayout.RowMajor:
                    case NDExprLayout.RowMajorUnlessFortran when !IsColumnMajor(first, axes, dims):
                        break;
                    case NDExprLayout.RowMajorUnlessFortran:
                        order.Reverse();
                        break;
                    case NDExprLayout.SortedStrides:
                        SortByStride(first, axes, order);
                        break;
                    default:
                    {
                        // NpyIter's vote, over a table of the operands' strides axis by axis. The mask is an operand of the last one.
                        int voters = operands.Length + (s == last && where is not null ? 1 : 0);
                        if (votes.Length < voters * nd)
                            votes = new long[voters * nd];
                        for (int k = 0; k < voters; k++)
                        {
                            var theirs = strides.Slice((k < operands.Length ? ArrayOf(operands[k]) : arrays - 1) * nd, nd);
                            for (int d = 0; d < nd; d++)
                                votes[d * voters + k] = theirs[d];
                        }

                        SortAxesByVote(votes, voters, order);
                        break;
                    }
                }

                // Dense, from the innermost axis outwards.
                long stride = 1;
                foreach (int d in order)
                {
                    if (!axes[d])
                        continue;
                    own[d] = stride;
                    stride *= dims[nd - 1 - d];
                }
            }

            var outermostFirst = new int[nd];
            for (int i = 0; i < nd; i++)
                outermostFirst[i] = nd - 1 - order[nd - 1 - i];
            layout = DenseLayout(dims, outermostFirst);
            return outermostFirst;

            // The position in the tables of an operand: an input, or -1 - a statement.
            int ArrayOf(int operand) => operand >= 0 ? operand : inputs.Length - 1 - operand;
        }

        /// <summary>Reads an array's strides along the axes of a result it broadcasts into.</summary>
        /// <param name="shape">The array's shape.</param>
        /// <param name="strides">Receives them, the last axis first; left at 0 for an axis the array does not have, or has one
        /// element along.</param>
        /// <param name="longAxes">Receives whether the array is longer than one element along each axis.</param>
        private static void ReadStrides(in Shape shape, Span<long> strides, Span<bool> longAxes)
        {
            int own = shape.NDim;
            for (int d = 0; d < own && d < strides.Length; d++)
            {
                if (shape.dimensions[own - 1 - d] == 1)
                    continue;
                strides[d] = shape.strides[own - 1 - d];
                longAxes[d] = true;
            }
        }

        /// <summary>Whether an array is dense in column-major order.</summary>
        /// <param name="strides">Its strides, the last axis first.</param>
        /// <param name="longAxes">Per axis, whether it is longer than one element along it.</param>
        /// <param name="dims">The dimensions of the result, whose axes these are, the first axis first.</param>
        /// <returns>NumPy's F_CONTIGUOUS flag.</returns>
        private static bool IsColumnMajor(ReadOnlySpan<long> strides, ReadOnlySpan<bool> longAxes, long[] dims)
        {
            long expected = 1;
            for (int d = strides.Length - 1; d >= 0; d--)
            {
                if (!longAxes[d])
                    continue;
                if (strides[d] != expected)
                    return false;
                expected *= dims[strides.Length - 1 - d];
            }

            return true;
        }

        /// <summary>
        /// Orders axes by falling stride, NumPy's <c>PyArray_CreateSortedStridePerm</c>: of two equal strides the earlier axis
        /// is outside, and an axis with stride 0 comes last.
        /// </summary>
        /// <param name="strides">The strides, the last axis first.</param>
        /// <param name="longAxes">Per axis, whether the array is longer than one element along it; the others stay where they
        /// are.</param>
        /// <param name="order">The axes, innermost first, in their own order; receives the sorted ones.</param>
        private static void SortByStride(ReadOnlySpan<long> strides, ReadOnlySpan<bool> longAxes, Span<int> order)
        {
            for (int i = 1; i < order.Length; i++)
            {
                int axis = order[i];
                if (!longAxes[axis])
                    continue;
                int to = i;
                for (int k = i - 1; k >= 0; k--)
                {
                    if (!longAxes[order[k]])
                        continue;
                    // The outer of the two goes further inside only for a smaller stride.
                    if (Math.Abs(strides[order[k]]) <= Math.Abs(strides[axis]))
                        break;
                    to = k;
                }

                for (int k = i; k > to; k--)
                    order[k] = order[k - 1];
                order[to] = axis;
            }
        }

        /// <summary>A dense array's shape in a given memory order, NumPy's <c>npyiter_new_temp_array</c>.</summary>
        /// <param name="dims">The dimensions, kept by reference.</param>
        /// <param name="order">The axes, outermost first; null for row-major order.</param>
        /// <returns>The shape, strides in elements and all positive.</returns>
        private static Shape DenseLayout(long[] dims, int[] order)
        {
            if (order is null)
                return new Shape(dims, copy: false);
            var strides = new long[dims.Length];
            long stride = 1;
            for (int i = dims.Length - 1; i >= 0; i--)
            {
                strides[order[i]] = stride;
                stride *= dims[order[i]];
            }

            return new Shape(dims, strides, copy: false);
        }
    }
}
