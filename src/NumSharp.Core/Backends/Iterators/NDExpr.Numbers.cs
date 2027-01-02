using System;
using System.Collections.Generic;
using System.Reflection.Emit;

// =============================================================================
// NDExpr.Numbers.cs — a formula of numbers is computed once, before the loop
// =============================================================================
//
// x * np.exp(k) with a 0-d k is one exponential and a loop of products. The fused loop had the exponential inside, once per
// vector of x: three times the time of x * e. 0-d operands are the recommended spelling of a coefficient that changes from
// call to call, and coefficients come in formulas: 1 / np.sqrt(2 * np.pi * sigma ** 2).
//
// So the largest parts of an expression that read no array (NDExprStillValues) are taken out of it before the loop is
// compiled. The loop reads such a number the way it reads a 0-d operand, from a local that holds the value and one that holds
// a vector of it (NDExprParamPlan), and the kernel's prologue computes it from the numbers the call passed.
//
// It is also what lets a tree have a vector body whose formula of numbers has none: x * np.lcm(j, k) is a product.
//
// A part that calls a DELEGATE stays where it is: a kernel's prologue runs once per inner loop of the iterator, and the
// delegate must run once per evaluation (NDExprStatementPlan sees to it).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     An expression with its formulas of numbers taken out: each has become an input of its own, a parameter whose value the
    ///     prologue computes.
    /// </summary>
    internal sealed class NDExprNumbers
    {
        /// <summary>The expression over the inputs it had and one more per formula.</summary>
        internal readonly NDExpr Tree;

        /// <summary>The dtype of each of those inputs, the formulas last.</summary>
        internal readonly NPTypeCode[] Types;

        /// <summary>Per input, whether it is a number: a hoisted 0-d operand or a formula.</summary>
        internal readonly bool[] IsParam;

        /// <summary>The formulas, over the same inputs. One may read the formulas before it, never one after it.</summary>
        private readonly NDExpr[] _formulas;

        /// <summary>Stores the parts; only <see cref="Of"/> takes an expression apart.</summary>
        /// <param name="tree">The expression.</param>
        /// <param name="types">The inputs' dtypes.</param>
        /// <param name="isParam">Which inputs are numbers.</param>
        /// <param name="formulas">The formulas.</param>
        private NDExprNumbers(NDExpr tree, NPTypeCode[] types, bool[] isParam, NDExpr[] formulas)
        {
            Tree = tree;
            Types = types;
            IsParam = isParam;
            _formulas = formulas;
        }

        /// <summary>The number of inputs the expression had: the first formula's input.</summary>
        private int First => Types.Length - _formulas.Length;

        /// <summary>The formula an input stands for.</summary>
        /// <param name="input">An input of <see cref="Tree"/>.</param>
        /// <returns>The formula; null for an input the expression had before.</returns>
        internal NDExpr FormulaOf(int input) => input < First ? null : _formulas[input - First];

        /// <summary>Takes the formulas out of an expression.</summary>
        /// <param name="root">The expression, bound and typed, without an np.select.</param>
        /// <param name="inputTypes">Every input's dtype, parameters included.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <returns>The parts, or null when no node is computed from numbers alone: the usual expression.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprNumbers Of(NDExpr root, NPTypeCode[] inputTypes, bool[] isParam, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            var still = NDExprStillValues.Of(root, isParam);
            if (still.IsEmpty)
                return null;

            // The largest: the ones that something else than another formula reads.
            var order = NDExprSharedNodes.OperandsFirst(root, out _);
            var taken = new NDExprNodeMap<int>();
            Take(root);
            foreach (var node in order)
                if (!IsFormula(node))
                    for (int k = 0; k < node.OperandCount; k++)
                        Take(node.OperandAt(k));
            if (taken.Count == 0)
                return null;

            // Numbered in the order they are computed in: a formula may contain another that the loop reads too.
            var nodes = new List<NDExpr>();
            foreach (var node in order)
                if (taken.TryGet(node, out _))
                {
                    taken.Set(node, inputTypes.Length + nodes.Count);
                    nodes.Add(node);
                }

            var context = new NDExprBindContext { NodeInstead = node => taken.TryGet(node, out int input) ? NDExpr.Input(input) : null };
            var all = new NPTypeCode[inputTypes.Length + nodes.Count];
            var numbers = new bool[all.Length];
            inputTypes.CopyTo(all, 0);
            isParam?.CopyTo(numbers, 0);
            var formulas = new NDExpr[nodes.Count];
            for (int i = 0; i < formulas.Length; i++)
            {
                all[inputTypes.Length + i] = types[nodes[i]];
                numbers[inputTypes.Length + i] = true;
                formulas[i] = nodes[i].BindNode(context);   // its operands go through the context, it does not
            }

            return new NDExprNumbers(root.BindArrays(context), all, numbers, formulas);

            bool IsFormula(NDExpr node) => !node.IsLeaf && still.Contains(node) && !node.Holds(NDExprContent.Call);

            void Take(NDExpr node)
            {
                if (IsFormula(node))
                    taken.Set(node, 0);
            }
        }

        /// <summary>Emits the value of a formula in the kernel's prologue.</summary>
        /// <param name="il">The kernel's IL stream; one value of the formula's dtype is left on its stack.</param>
        /// <param name="input">The formula's input.</param>
        /// <param name="plan">The parameter plan of <see cref="Tree"/>'s inputs.</param>
        /// <param name="values">The parameters' scalar locals, the ones before this formula's assigned.</param>
        /// <param name="literals">The locals of the literals that the evaluation brings, or null.</param>
        internal void EmitFormula(ILGenerator il, int input, NDExprParamPlan plan, LocalBuilder[] values, NDExprLiteralLocals literals)
        {
            var formula = FormulaOf(input);
            var type = formula.ResolveNumPyTypes(Types, out var types, IsParam);
            var shared = NDExprSharedLocals.For(NDExprSharedNodes.Of(formula, types));
            shared?.BeginBody(il);
            new NDExprCompileContext(Types, type, Array.Empty<LocalBuilder>(), vectorMode: false, types, NPTypeCode.Empty, plan.Slots, plan.ParamIndex, values)
            {
                Shared = shared, Still = NDExprStillValues.Of(formula, IsParam), Literals = literals,
            }.EmitScalar(il, formula);
        }
    }
}
