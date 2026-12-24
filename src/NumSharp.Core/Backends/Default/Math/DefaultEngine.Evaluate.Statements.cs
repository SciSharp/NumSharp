using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // The operands of a NumPy statement np.evaluate runs on its own (NDExpr.StatementOperand.cs)
        // =============================================================================
        //
        // A float fmax / fmin (DefaultEngine.Evaluate.StatementPlan.cs), a reduction and a weighted average whose operands do
        // not stream run NumPy's own function instead of a fused kernel. Its operands are what NumPy holds at
        // that point of the unfused sequence, with their OWN shapes: resolving them here, one at a time, is what lets the
        // function apply its shape rules, which a broadcast of every leaf of the tree has already erased.
        // =============================================================================

        /// <summary>
        /// One statement operand for this call: a positional input as it is, a literal as the 0-d operand NumPy's function
        /// sees (a Python scalar), or a computed sub-tree evaluated over exactly the operands it reads into the fresh array
        /// NumPy's own ufunc would allocate for it (<see cref="MaterializeChildNumPyLayout"/>: the K-order layout of its
        /// operands), so the statement sees NumPy's temporary — its shape, and the layout that decides a later loop's order.
        /// np.real and np.imag of complex numbers are views in NumPy, and the statement gets that view: of the caller's array, or of
        /// the temporary they are taken from.
        /// </summary>
        /// <param name="operand">The operand's description.</param>
        /// <param name="inputs">The evaluation's inputs (for a staged program, its original inputs, then the results of the
        /// stages run so far).</param>
        /// <param name="owned1">Receives an array this call created and must dispose (a literal, or the operand view), or
        /// null.</param>
        /// <param name="owned2">Receives the buffer behind a view in <paramref name="owned1"/>, or null: dispose it after
        /// the view.</param>
        /// <returns>The operand: for a positional input the caller's own array, for anything else the array in
        /// <paramref name="owned1"/>. Always a plain array: the engine's functions compute with NumPy's ndarray rules, and a
        /// numpy.matrix operand answers with its class's own only where the caller's call was np.sum(matrix) itself.</returns>
        /// <exception cref="IncorrectShapeException">A computed sub-tree's operands do not broadcast.</exception>
        /// <remarks>A sub-tree with a reduction at its root is that reduction's own evaluation.</remarks>
        private NDArray StatementOperand(NDExprStatementOperand operand, NDArray[] inputs, out NDArray owned1, out NDArray owned2)
        {
            owned1 = owned2 = null;
            if (operand.Input >= 0)
            {
                var leaf = inputs[operand.Input];
                var plain = NDSubclass.PlainView(leaf);
                if (!ReferenceEquals(plain, leaf))
                    owned1 = plain;
                return plain;
            }
            if (operand.Literal is not null)
                return owned1 = operand.Literal.ToOperandArray();

            // (none for a computed sub-tree of literals, whose value is the 0-d array NumPy makes of the Python number)
            var given = new NDArray[operand.Inputs.Length];
            for (int i = 0; i < given.Length; i++)
                given[i] = inputs[operand.Inputs[i]];
            var program = operand.Tree.GetProgram(given, out var ops);
            if (program.Shifts is not null)
                return ShiftedOperand(program.Shifts, ops, out owned1, out owned2);
            if (program.IsReduction || ops.Length == 0)
                return owned1 = EvaluateCore(program, ops, null);
            // One with statements of its own is there around a shift alone: otherwise they are statements of the plan that the operand
            // belongs to. Their results decide its shape, so it is evaluated as np.evaluate evaluates a whole expression.
            if (program.StatementPlan is not null)
                return owned1 = EvaluateCore(program, ops, null, NDEvaluateOptions.OfHandle);
            if (operand.Viewed is { } viewed && program.Layouts.IsView)
            {
                var whole = StatementOperand(viewed, inputs, out owned1, out owned2);
                // The real part of real numbers is the array itself. A call releases what it computed, so the caller's array becomes a
                // view here; anything else is this call's own already.
                if (whole.GetTypeCode != NPTypeCode.Complex && !operand.ViewsImaginaryParts)
                    return owned1 ??= new NDArray(whole.Storage.Alias()) { TensorEngine = whole.TensorEngine };
                // (Real numbers get here by way of np.real(np.imag(x)): their imaginary part is a new array of zeros, and that is what is viewed.)
                var part = operand.ViewsImaginaryParts ? whole.imag : whole.real;
                // The view keeps the memory. What it was taken from can go.
                owned1?.Dispose();
                owned2?.Dispose();
                owned2 = null;
                return owned1 = part;
            }

            var view = MaterializeChildNumPyLayout(program, ops, program.IteratorOperands(ops), out var buffer);
            owned1 = view;
            if (!ReferenceEquals(view, buffer))
                owned2 = buffer;
            return view;
        }

        /// <summary>
        /// The dimensions <see cref="StatementOperand"/>'s array will have, without computing it: a check of the caller's
        /// <c>out=</c> must come before any work, and over THIS operand's shape, not the broadcast of the whole tree.
        /// </summary>
        /// <param name="operand">The operand's description.</param>
        /// <param name="inputs">The evaluation's inputs.</param>
        /// <returns>The dimensions; empty for a 0-d operand. A leaf's own array: read it, never write into it.</returns>
        /// <exception cref="IncorrectShapeException">A computed sub-tree's operands do not broadcast.</exception>
        private static long[] StatementOperandDims(NDExprStatementOperand operand, NDArray[] inputs)
        {
            if (operand.Input >= 0)
                return inputs[operand.Input].Shape.dimensions;
            if (operand.Literal is not null || operand.Inputs.Length == 0)
                return Array.Empty<long>();

            // Hoisted 0-d arrays are among the inputs a sub-tree reads and add no dimension to the broadcast.
            var ops = new NDArray[operand.Inputs.Length];
            for (int i = 0; i < ops.Length; i++)
                ops[i] = inputs[operand.Inputs[i]];
            return BroadcastInputDims(ops);
        }
    }
}
