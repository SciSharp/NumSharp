using System;
using System.Collections.Generic;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // Which loop NumPy runs for a power or a clip inside an expression
        // =============================================================================
        //
        // np.power and np.clip over float32 / float64 have a loop for an exponent, or bounds, whose step is 0
        // (NDExpr.Steps.cs). np.power and np.clip here find out from the arrays they are given whether NumPy's call sees such
        // steps. A node of an expression has no arrays: some of its operands are the caller's, the others would be the results
        // of NumPy's earlier statements. Those can be described without being computed. A ufunc's result is dense, has the
        // shape its operands broadcast to and lies in their memory order (KeepOrderLayout), and nothing else about it enters
        // the decision (DefaultEngine.UfuncInnerSteps.cs).
        // =============================================================================

        /// <summary>
        /// Whether NumPy's loop finds the step 0 in every operand it looks at, in the ufunc call that a node of an expression
        /// stands for.
        /// </summary>
        /// <param name="node">The node.</param>
        /// <param name="inputs">The evaluation's inputs.</param>
        /// <param name="out">The evaluation's <c>out=</c>, or null; an operand of the call when the node is the expression's
        /// root.</param>
        /// <param name="where">The evaluation's <c>where=</c>, or null, likewise.</param>
        /// <returns>True when NumPy runs its other loop. False too for operands that do not broadcast: the evaluation reports
        /// them, in its own order of checks.</returns>
        internal static bool StandsStillInNumPy(in NDExprStepNodes.Entry node, NDArray[] inputs, NDArray @out, NDArray where)
        {
            var shapes = new List<NDArray>(node.Reads.Length + 2);
            foreach (int input in node.Reads)
                shapes.Add(inputs[input]);
            if (!node.IsRoot)
                @out = where = null;
            if (@out is not null)
                shapes.Add(@out);
            if (where is not null)
                shapes.Add(where);

            var operands = new UfuncLoopOperand[node.Operands.Length];
            long[] dims;
            try
            {
                dims = BroadcastInputDims(shapes.ToArray());
                for (int k = 0; k < operands.Length; k++)
                {
                    var operand = node.Operands[k];
                    if (operand.Reads.Length == 0)
                        operands[k] = UfuncLoopOperand.Copy(Array.Empty<long>(), node.Loop);
                    else if (operand.IsLeaf)
                        operands[k] = UfuncLoopOperand.OfInput(inputs[operand.Reads[0]], node.Loop);
                    else
                    {
                        var read = Array.ConvertAll(operand.Reads, i => inputs[i]);
                        operands[k] = UfuncLoopOperand.Result(KeepOrderLayout(read, ResolveInputShape(read)), operand.Dtype);
                    }
                }
            }
            catch (IncorrectShapeException)
            {
                return false;
            }

            Span<long> steps = stackalloc long[operands.Length];
            NumPyUfuncInputSteps(operands, @out, where, node.Loop, dims, steps);
            for (int k = 0; k < steps.Length; k++)
                if ((node.Steps >> k & 1) != 0 && steps[k] != 0)
                    return false;
            return true;
        }
    }
}
