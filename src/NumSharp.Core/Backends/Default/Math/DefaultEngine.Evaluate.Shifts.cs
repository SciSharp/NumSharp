using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // An expression that reads its operands' neighbours, over views of them (NDExpr.Shifts.cs)
        // =============================================================================

        /// <summary>
        /// Evaluates an expression with shifts: the one that it is over views of the call's operands.
        /// </summary>
        /// <param name="shifts">The expression over views.</param>
        /// <param name="inputs">The call's inputs.</param>
        /// <param name="supply">What the evaluation brings to its kernels besides arrays, or null when that is nothing or is published
        /// already.</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="options">The resolved keywords.</param>
        /// <param name="isWhole">Whether this is np.evaluate's whole expression and not a part of one: a shape error then names the operands
        /// of NumPy's first statement that fails.</param>
        /// <returns>The evaluated array, or <paramref name="out"/> holding it.</returns>
        /// <exception cref="AxisError">A shift's operand does not have its axis.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="Exception">Whatever the evaluation raises.</exception>
        private NDArray EvaluateShifted(NDExprShifts shifts, NDArray[] inputs, NDExprSupply supply, NDArray @out, in NDEvaluateOptions options, bool isWhole)
        {
            var views = shifts.Over(inputs);
            try
            {
                var program = shifts.Tree.GetProgram(views, out var ordered);
                return isWhole ? EvaluateForCaller(program, ordered, supply, @out, options) : EvaluateCore(program, ordered, @out, options);
            }
            finally
            {
                ReleaseViews(views, inputs, kept: null);
            }
        }

        /// <summary>
        /// <see cref="StatementOperand"/> of a sub-tree with shifts. One that is an array read at another place, and nothing else, is that
        /// view: nothing is computed.
        /// </summary>
        /// <param name="shifts">The sub-tree over views.</param>
        /// <param name="inputs">The arrays that it reads.</param>
        /// <param name="owned1">Receives an array this call created and must dispose, or null.</param>
        /// <param name="owned2">Receives the buffer behind a view in <paramref name="owned1"/>, or null: dispose it after the view.</param>
        /// <returns>The operand.</returns>
        /// <exception cref="AxisError">A shift's operand does not have its axis.</exception>
        /// <exception cref="IncorrectShapeException">The sub-tree's operands do not broadcast.</exception>
        private NDArray ShiftedOperand(NDExprShifts shifts, NDArray[] inputs, out NDArray owned1, out NDArray owned2)
        {
            var views = shifts.Over(inputs);
            NDArray operand = null;
            try
            {
                operand = StatementOperand(shifts.Operand, views, out owned1, out owned2);
                // By reference: NDArray.Equals compares the elements.
                if (owned1 is null && !Array.Exists(inputs, input => ReferenceEquals(input, operand)))
                    owned1 = operand;
                return operand;
            }
            finally
            {
                ReleaseViews(views, inputs, operand);
            }
        }

        /// <summary>Disposes the views that an evaluation made of its inputs.</summary>
        /// <param name="views">The views, some of them the inputs themselves.</param>
        /// <param name="inputs">The inputs, which stay the caller's.</param>
        /// <param name="kept">A view that is needed longer, or null.</param>
        private static void ReleaseViews(NDArray[] views, NDArray[] inputs, NDArray kept)
        {
            foreach (var view in views)
                if (!ReferenceEquals(view, kept) && !Array.Exists(inputs, input => ReferenceEquals(input, view)))
                    view.Dispose();
        }
    }
}
