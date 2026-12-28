using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Kernels;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    private sealed partial class ReversePass
    {
        /// <summary>Hands a node's gradient to its operands.</summary>
        /// <param name="node">The node.</param>
        /// <param name="g">Its gradient.</param>
        /// <exception cref="NotSupportedException">The node has no derivative here.</exception>
        private void Pull(E node, E g)
        {
            if (Derivatives.TryGetValue(node, out var rules))
            {
                E whole = null;
                foreach (var rule in rules)
                {
                    if (!Reaches(rule.Input))
                        continue;
                    // A caller's rule may turn the gradient, or divide by its norm: it gets all the elements, where one number may stand
                    // for them between our own rules.
                    var arriving = rule.TakesAnyShape ? g : whole ??= InFull(g, node);
                    if (rule.Contribution(arriving, node) is not { } contribution)
                        continue;
                    bool handedThrough = ReferenceEquals(contribution, arriving);
                    if (!handedThrough)
                        contribution = _stepInputs is null ? WithoutOpenShifts(contribution, isOfARule: true) : WithinOneStep(contribution);
                    // It is the input's gradient, whatever shape the node has (a determinant's is a matrix). One that is larger is summed to
                    // the input's shape, as PyTorch does with what a Function returns.
                    if (!DefaultEngine.TryBroadcast(new[] { ShapeOf(contribution), ShapeOf(rule.Input) }, out var joint))
                        throw new NotSupportedException($"The gradient that {node} gives to an operand of shape {Shape.PythonTupleRepr(DimsOf(rule.Input))} has shape {Shape.PythonTupleRepr(DimsOf(contribution))}.");
                    // Keep the compact representation only after checking the shape the rule
                    // returned. The full shape tells Unbroadcast how many copies to sum.
                    if (handedThrough)
                        contribution = g;
                    // A rule can return a mask or a wider value even when its input and output
                    // share a dtype. Convert each contribution before adding paths (bool + bool is OR).
                    var target = TypeOf(rule.Input);
                    var reduced = Unbroadcast(contribution, joint, ShapeOf(rule.Input), target);
                    if (target.IsFloatingPoint() && !(ReferenceEquals(contribution, g) && target == TypeOf(node))
                        && !(reduced is CastNode cast && cast.Target == target))
                        reduced = E.Cast(reduced, target);
                    Accumulate(rule.Input, reduced);
                }

                return;
            }

            // The rules below are those of real numbers: a complex gradient would need conjugates. Integers and truth values are steps, flat
            // wherever they have a derivative, whichever node made them.
            var type = TypeOf(node);
            if (type == NPTypeCode.Complex)
                throw NoDerivative(node);
            if (!type.IsFloatingPoint())
                return;
            switch (node)
            {
                case UnaryNode unary:
                    Give(node, unary.Child, OfUnary(unary.Op, unary.Child, node, g));
                    break;
                case BinaryNode binary:
                    OfBinary(binary, binary.Op, node.OperandAt(0), node.OperandAt(1), g);
                    break;
                case MinMaxNode:
                    OfMinMax(node, ((MinMaxNode)node).IsMinimum, node.OperandAt(0), node.OperandAt(1), g);
                    break;
                case WhereNode where:
                    Give(node, where.Then, E.Where(where.Condition, g, 0));
                    Give(node, where.Else, E.Where(where.Condition, 0, g));
                    break;
                case SelectNode:
                    OfSelect(node, g);
                    break;
                case ClipNode:
                    OfClip(node, g);
                    break;
                case CastNode:
                    Give(node, node.OperandAt(0), g);   // which casts back
                    break;
                case FunctionNode function:
                    OfFunction(function, g);
                    break;
                case ReduceNode reduction:
                    OfReduction(reduction, g);
                    break;
                case WeightedAverageNode average:
                    OfAverage(average, g);
                    break;
                case ArrayFunctionNode function:
                    OfArrayFunction(function, g);
                    break;
                case RoundNode:
                    break;   // steps: flat wherever they have a derivative
                default:
                    throw NoDerivative(node);
            }
        }

        /// <summary>The refusal of a node without a rule.</summary>
        /// <param name="node">The node.</param>
        /// <returns>The exception.</returns>
        private static NotSupportedException NoDerivative(E node) => new($"No derivative for {node}. Use NDExpr.StopGradient to treat this branch as constant.");

        /// <summary>The gradient of a function of one operand.</summary>
        /// <param name="op">The function.</param>
        /// <param name="x">The operand.</param>
        /// <param name="y">The node: the function's value, where the derivative can use it.</param>
        /// <param name="g">The node's gradient.</param>
        /// <returns>The operand's gradient; null where it is zero.</returns>
        /// <exception cref="NotSupportedException">The function has no rule.</exception>
        private E OfUnary(UnaryOp op, E x, E y, E g)
        {
            switch (op)
            {
                case UnaryOp.Negate: return Negated(g);
                case UnaryOp.Positive: return g;
                case UnaryOp.Abs or UnaryOp.Fabs: return Times(g, E.Sign(x));
                case UnaryOp.Square: return Times(g, 2 * x);
                case UnaryOp.Sqrt: return Over(g, 2 * y);
                case UnaryOp.Cbrt: return Over(g, 3 * E.Square(y));
                case UnaryOp.Reciprocal: return Times(g, -E.Square(y));
                case UnaryOp.Exp: return Times(g, y);
                case UnaryOp.Exp2: return Times(g, y * Math.Log(2));
                case UnaryOp.Expm1: return Times(g, y + 1);
                case UnaryOp.Log: return Over(g, x);
                case UnaryOp.Log2: return Over(g, x * Math.Log(2));
                case UnaryOp.Log10: return Over(g, x * Math.Log(10));
                case UnaryOp.Log1p: return Over(g, x + 1);
                case UnaryOp.Sin: return Times(g, E.Cos(x));
                case UnaryOp.Cos: return Times(g, -E.Sin(x));
                case UnaryOp.Tan: return Times(g, 1 + E.Square(y));
                case UnaryOp.ASin: return Over(g, E.Sqrt(1 - E.Square(x)));
                case UnaryOp.ACos: return -Over(g, E.Sqrt(1 - E.Square(x)));
                case UnaryOp.ATan: return Over(g, E.Square(x) + 1);
                case UnaryOp.Sinh: return Times(g, E.Cosh(x));
                case UnaryOp.Cosh: return Times(g, E.Sinh(x));
                case UnaryOp.Tanh: return Times(g, 1 - E.Square(y));
                case UnaryOp.Asinh: return Over(g, E.Sqrt(E.Square(x) + 1));
                case UnaryOp.Acosh: return Over(g, E.Sqrt(E.Square(x) - 1));
                case UnaryOp.Atanh: return Over(g, 1 - E.Square(x));
                case UnaryOp.Deg2Rad: return Times(g, Math.PI / 180);
                case UnaryOp.Rad2Deg: return Times(g, 180 / Math.PI);
                // Steps: flat wherever they have a derivative.
                case UnaryOp.Sign or UnaryOp.Ceil or UnaryOp.Floor or UnaryOp.Round or UnaryOp.Rint or UnaryOp.Truncate or UnaryOp.Spacing: return null;
                default: throw NoDerivative(y);
            }
        }

        /// <summary>The gradients of a function of two operands.</summary>
        /// <param name="y">The node.</param>
        /// <param name="op">The function.</param>
        /// <param name="a">The first operand.</param>
        /// <param name="b">The second operand.</param>
        /// <param name="g">The node's gradient.</param>
        /// <exception cref="NotSupportedException">The function has no rule.</exception>
        private void OfBinary(E y, BinaryOp op, E a, E b, E g)
        {
            // A constant operand's gradient is not even built.
            bool first = Reaches(a), second = Reaches(b);
            switch (op)
            {
                case BinaryOp.Add:
                    Give(y, a, g);
                    Give(y, b, g);
                    break;
                case BinaryOp.Subtract:
                    Give(y, a, g);
                    Give(y, b, second ? Negated(g) : null);
                    break;
                case BinaryOp.Multiply:
                    Give(y, a, first ? Times(g, b) : null);
                    Give(y, b, second ? Times(g, a) : null);
                    break;
                case BinaryOp.Divide:
                    Give(y, a, first ? Over(g, b) : null);
                    Give(y, b, second ? -Times(g, y / b) : null);
                    break;
                case BinaryOp.Power:
                    OfPower(y, a, b, g);
                    break;
                case BinaryOp.Mod:
                    Give(y, a, g);
                    Give(y, b, second ? -Times(g, E.Floor(a / b)) : null);
                    break;
                case BinaryOp.Fmod:
                    Give(y, a, g);
                    Give(y, b, second ? -Times(g, E.Truncate(a / b)) : null);
                    break;
                case BinaryOp.ATan2:
                    // The origin has no angle. PyTorch gives it a gradient of 0, whose own derivative is NaN; so does this.
                    E square = E.Square(a) + E.Square(b), isOrigin = E.Equal(square, 0);
                    Give(y, a, first ? E.Where(isOrigin, 0, Times(g, b / square)) : null);
                    Give(y, b, second ? E.Where(isOrigin, 0, Times(g, -a / square)) : null);
                    break;
                case BinaryOp.Hypot:
                    Give(y, a, first ? Times(g, a / y) : null);
                    Give(y, b, second ? Times(g, b / y) : null);
                    break;
                case BinaryOp.LogAddExp:
                    Give(y, a, first ? Over(g, 1 + E.Exp(b - a)) : null);
                    Give(y, b, second ? Over(g, 1 + E.Exp(a - b)) : null);
                    break;
                case BinaryOp.LogAddExp2:
                    Give(y, a, first ? Over(g, 1 + E.Exp2(b - a)) : null);
                    Give(y, b, second ? Over(g, 1 + E.Exp2(a - b)) : null);
                    break;
                case BinaryOp.CopySign:
                    Give(y, a, first ? E.Where(E.Equal(a, 0), 0, Times(g, y / a)) : null);
                    break;   // the second gives its sign alone
                case BinaryOp.FMax or BinaryOp.FMin:
                    Give(y, a, first ? Taken(a, b) : null);
                    Give(y, b, second ? Taken(b, a) : null);
                    break;
                case BinaryOp.NextAfter:
                    Give(y, a, g);   // the first operand and a constant; the second gives a direction alone
                    break;
                case BinaryOp.Heaviside:
                    Give(y, b, second ? E.Where(E.Equal(a, 0), g, 0) : null);   // the second is the value at 0; the rest is a step
                    break;
                case BinaryOp.FloorDivide:
                    break;   // steps
                default:
                    throw NoDerivative(y);
            }

            // fmax and fmin pass a NaN by: the other operand is then the one taken. A tie goes to both in halves.
            E Taken(E x, E other) => E.Where((op == BinaryOp.FMax ? E.Greater(x, other) : E.Less(x, other)) | E.IsNaN(other), g, E.Where(E.Equal(x, other), Over(g, 2), 0));
        }

        // A definition alone does not turn a Python number into an array. Keep an
        // explicit rule for a captured variable, and a requested intermediate, as nodes.
        private ConstNode Literal(E value)
        {
            while (value.HasDefinition)
            {
                if (Reaches(value) || !Derivatives.TryGetValue(value, out var rules))
                    return null;
                var definition = value.Definition;
                foreach (var rule in rules)
                    if (!ReferenceEquals(rule.Input, definition))
                        return null;
                value = definition;
            }
            return value as ConstNode;
        }

        /// <summary>The gradients of a power, with PyTorch's answers where the logarithm or the division has none: an exponent of 0 is a constant,
        ///     and so is a base of 0 under an exponent that is not negative.</summary>
        /// <param name="y">The node.</param>
        /// <param name="a">The base.</param>
        /// <param name="b">The exponent.</param>
        /// <param name="g">The node's gradient.</param>
        private void OfPower(E y, E a, E b, E g)
        {
            if (Reaches(a))
            {
                if (Literal(b) is not { FloatValue: var n })
                    Give(y, a, E.Where(E.Equal(b, 0), 0, Times(g, b * E.Power(a, b - 1))));
                else if (n == 1)
                    Give(y, a, g);
                else if (n == 2)
                    Give(y, a, Times(g, 2 * a));
                else if (n != 0)
                    Give(y, a, Times(g, n * E.Power(a, n - 1)));
            }

            if (!Reaches(b))
                return;
            // The logarithm of a C# number is taken in C#: as a node it would be a NumPy float64, which widens a float32 gradient.
            if (Literal(a) is { FloatValue: not 0 and var c })
                Give(y, b, Times(g, y * Math.Log(c)));
            else
                Give(y, b, Times(g, E.Where(E.Equal(a, 0) & E.GreaterEqual(b, 0), 0, y * E.Log(a))));
        }

        /// <summary>The gradients of a minimum or maximum of two: all to the one that was taken, half to each at a tie, as torch.maximum has it. A
        ///     number as the other operand is a threshold (relu), which is strict.</summary>
        /// <param name="y">The node.</param>
        /// <param name="isMin">Whether it is a minimum.</param>
        /// <param name="a">The first operand.</param>
        /// <param name="b">The second operand.</param>
        /// <param name="g">The node's gradient.</param>
        private void OfMinMax(E y, bool isMin, E a, E b, E g)
        {
            Give(y, a, Reaches(a) ? ToTheExtreme(isMin, a, b, g) : null);
            Give(y, b, Reaches(b) ? ToTheExtreme(isMin, b, a, g) : null);
        }

        /// <summary>What one operand of a minimum or maximum receives.</summary>
        /// <param name="isMin">Whether it is a minimum.</param>
        /// <param name="x">The operand.</param>
        /// <param name="other">The other one.</param>
        /// <param name="g">The gradient of the result.</param>
        /// <returns>The gradient where the operand was taken, else 0. A NaN passes it on, as it passes itself on.</returns>
        private E ToTheExtreme(bool isMin, E x, E other, E g)
            => Literal(other) is not null ? E.Where(isMin ? E.GreaterEqual(x, other) : E.LessEqual(x, other), 0, g)
                : E.Where(isMin ? E.Greater(x, other) : E.Less(x, other), 0, E.Where(E.Equal(x, other), Over(g, 2), g));

        /// <summary>The gradients of <c>np.select</c>: to each choice where it was the one taken.</summary>
        /// <param name="y">The node.</param>
        /// <param name="g">Its gradient.</param>
        private void OfSelect(E y, E g)
        {
            int n = y.OperandCount / 2;
            var conditions = Enumerable.Range(0, n).Select(y.OperandAt).ToArray();
            for (int k = 0; k <= n; k++)
                if (Reaches(y.OperandAt(n + k)))
                    Give(y, y.OperandAt(n + k), E.Select(conditions, Enumerable.Range(0, n).Select(j => j == k ? g : 0.0).ToArray(), k == n ? g : 0.0));
        }

        /// <summary>The gradients of a clip: the operand's between the bounds, theirs outside. It is <c>minimum(maximum(x, low), high)</c>, with
        ///     what those two do at a bound, as torch.clamp has it.</summary>
        /// <param name="y">The node.</param>
        /// <param name="g">Its gradient.</param>
        private void OfClip(E y, E g)
        {
            E x = y.OperandAt(0), low = ((ClipNode)y).Lower, high = ((ClipNode)y).Upper;
            if ((low is null || Literal(low) is not null) && (high is null || Literal(high) is not null))
            {
                // Between two numbers: one test of the element instead of two selections after each other.
                var isInside = low is null ? E.Less(x, high) : high is null ? E.Greater(x, low) : E.Greater(x, low) & E.Less(x, high);
                Give(y, x, E.Where(isInside, g, 0));
                return;
            }

            E raised = low is null ? x : E.Max(x, low), ofRaised = high is null ? g : ToTheExtreme(true, raised, high, g);
            if (high is not null && Reaches(high))
                Give(y, high, ToTheExtreme(true, high, raised, g));
            if (low is not null && Reaches(low))
                Give(y, low, ToTheExtreme(false, low, x, ofRaised));
            if (Reaches(x))
                Give(y, x, low is null ? ofRaised : ToTheExtreme(false, x, low, ofRaised));
        }

        /// <summary>The gradients of the functions that an expression writes as its own nodes.</summary>
        /// <param name="y">The node.</param>
        /// <param name="g">Its gradient.</param>
        /// <exception cref="NotSupportedException">The function has no rule.</exception>
        private void OfFunction(FunctionNode y, E g)
        {
            E x = y.OperandAt(0);
            switch (y.Function)
            {
                case NDExprSinc:
                    var turn = Math.PI * x;
                    Give(y, x, E.Where(E.Equal(x, 0), 0, Times(g, (E.Cos(turn) - y) / x)));
                    break;
                case NDExprFloatPower:
                    OfPower(y, x, y.OperandAt(1), g);
                    break;
                case NDExprLdexp:
                    Give(y, x, E.Ldexp(g, y.OperandAt(1)));
                    break;
                case NDExprNanToNum:
                    Give(y, x, E.Where(E.IsFinite(x), g, 0));
                    break;
                default:
                    throw NoDerivative(y);
            }
        }

    }
}
