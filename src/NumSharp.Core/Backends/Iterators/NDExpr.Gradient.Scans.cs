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
        /// <summary>Something that a rule in the step of a scan gives a gradient to, though the value under the rule does not read it element by
        ///     element.</summary>
        /// <param name="Input">The array or node, of this pass.</param>
        /// <param name="Whole">The operand of the scan that reads it for that value, before the first step; null for an array that nothing in the
        ///     value reads, so that a delegate has to have captured it.</param>
        private readonly record struct Named(E Input, E Whole);

        /// <summary>The answers of <see cref="BesidesTheStep"/>, by scan.</summary>
        private readonly Dictionary<E, Named[]> _besidesTheStep = new(ReferenceEqualityComparer.Instance);

        /// <summary>Whether an expression reads the gradient or a value of one step; made when a rule in a step returns the first one.</summary>
        private NDExprSharedNodes.PostOrder<bool> _readsTheStep;

        /// <summary>How an expression of a step depends on the gradient that arrives there.</summary>
        private enum Dependence : byte
        {
            /// <summary>It does not.</summary>
            None,

            /// <summary>It is that gradient times something, which can be computed before the gradient is known.</summary>
            Proportional,

            /// <summary>In another way: a clipped gradient, its sign, its square.</summary>
            Otherwise,
        }

        /// <summary>
        ///     The gradients of a recurrence whose step holds reverse rules of the caller's, or classes of theirs.
        /// </summary>
        /// <param name="y">The node.</param>
        /// <param name="scan">The recurrence.</param>
        /// <param name="g">What its readers give each element, in full.</param>
        /// <param name="axis">The axis, not negative.</param>
        /// <param name="before">The element before each one, as an array.</param>
        /// <param name="source">The inputs of the step in their original and scan layouts.</param>
        /// <param name="types">The dtypes of the step's inputs.</param>
        /// <returns>What each step hands to the element before it, or null for nothing.</returns>
        /// <remarks>
        ///     <para>
        ///         Without such rules a step's gradient is the one that arrives times a factor, and the factors of all steps are computed first.
        ///         A rule need not be like that. One that clips has to see the gradient itself: clipped for an arriving 1 and multiplied by the
        ///         real one afterwards, it would not clip at all. So the step is differentiated for a gradient that has no value yet, an input
        ///         like its others. Where the answer turns out to be a multiple of it nevertheless, the factors do; where not, the answer
        ///         becomes the body of a scan that runs from the last step to the first.
        ///     </para>
        ///     <para>
        ///         Every input counts as an array of the scan's shape here, one element per step. An array that only a rule reads then lies
        ///         beside the steps as it is, element by element, where a step of one number would have to add it up.
        ///     </para>
        /// </remarks>
        /// <exception cref="NotSupportedException">A rule takes a step's values whole, or gives a gradient to what its value has read whole, or a
        ///     node on the way has no derivative.</exception>
        private E OfRuledRecurrence(E y, NDExprRecurrence scan, E g, int axis, E before, ScanInputs source, NPTypeCode[] types)
        {
            int inputs = scan.StepInputs.Length;
            var arriving = new InputNode(inputs, isCarried: false);

            // The element before, the operands that a variable reaches, and what only a rule names.
            var wanted = new List<E> { scan.StepInputs[scan.Carried] };
            for (int i = 0; i < inputs; i++)
                if (i != scan.Carried && Reaches(source.Original(i)))
                    wanted.Add(scan.StepInputs[i]);
            int own = wanted.Count;
            foreach (var (input, whole) in BesidesTheStep(y, scan))
                if (Reaches(input))
                    wanted.Add(whole is null ? input : throw new NotSupportedException($"A reverse rule inside NDExpr.Scan gives a gradient to {input}, and the value under it reads that as a part of {whole}, which was computed before the first step. A step has one element, so it cannot say what all of them receive: put {whole} under a NDExpr.CustomGradient of its own."));
            var given = new ReversePass(scan.Body, [.. scan.StepInputs, arriving], [.. types, TypeOf(y)], ShapeOf(y), this).Run(arriving, wanted.ToArray(), isPartial: true);

            E back = g, passed = null;
            if (given[0] is { } handedBack)
            {
                var dependence = DependenceOn(arriving, TypeOf(y));
                switch (dependence.Resolve(handedBack))
                {
                    case Dependence.None:
                        passed = InFull(Bound(handedBack, OverArrays(null)), y);
                        back = g + E.Shift(passed, -1, axis, fill: 0.0);
                        break;
                    case Dependence.Proportional:
                        E step = Bound(handedBack, OverArrays(Number(1, TypeOf(y))));
                        back = FromTheEnd(y, scan, g, step, axis);
                        passed = Times(back, step);
                        break;
                    default:
                        // The last step first: what arrives at an element is what its readers give it and what the step after it has just
                        // handed back, which in this order is the element before.
                        var reversed = new ReversedStep(y, scan, before, source, ShapeOf(y).NDim - axis);
                        var gradients = new Dictionary<E, E>(ReferenceEqualityComparer.Instance) { [arriving] = E.Flip(g, axis) + E.Prev };
                        E body = reversed.Bind(handedBack, gradients, node => dependence[node] == Dependence.None, this);
                        passed = E.Flip(E.Scan(body, 0.0, scan.Axis), axis);
                        back = g + E.Shift(passed, -1, axis, fill: 0.0);
                        break;
                }
            }

            var context = OverArrays(back);
            for (int i = 1; i < own; i++)
                if (given[i] is { } share)
                    source.GiveTo(this, ((InputNode)wanted[i]).Index, Bound(share, context));
            for (int i = own; i < given.Length; i++)
                if (given[i] is { } share)
                    Accumulate(wanted[i], Bound(share, context));
            return passed;

            NDExprBindContext OverArrays(E gradient) => StepsAsArrays(y, scan, before, source, arriving, gradient);
        }

        /// <summary>Writes a step in reverse order. Only the original scan and its inputs are shared by later reverse passes.</summary>
        private sealed class ReversedStep(E y, NDExprRecurrence scan, E before, ScanInputs source, int behind)
        {
            // Compute each independent expression in full before flipping it. For example,
            // a cumulative sum of the input would have a different value over the reversed input.
            public E Bind(E expression, Dictionary<E, E> gradients, Func<E, bool> independent, ReversePass pass)
            {
                var arrays = StepsAsArrays(y, scan, before, source);
                var turned = new Dictionary<E, E>(gradients, ReferenceEqualityComparer.Instance);
                var pending = new Stack<E>();
                var met = new HashSet<E>(ReferenceEqualityComparer.Instance);
                pending.Push(expression);
                while (pending.TryPop(out var node))
                {
                    if (node is ConstNode || gradients.ContainsKey(node) || !met.Add(node))
                        continue;
                    if (independent(node))
                    {
                        E there = Bound(node, arrays);
                        var dims = pass.ShapeOf(there).dimensions;
                        turned[node] = dims.Length >= behind && dims[^behind] != 1 ? E.Flip(there, dims.Length - behind) : there;
                        continue;
                    }
                    CheckStepOperation(node);
                    for (int i = 0; i < node.OperandCount; i++)
                        pending.Push(node.OperandAt(i));
                }

                return Bound(expression, new NDExprBindContext
                {
                    KeepsLeaves = true,
                    LeafRewrite = leaf => turned.GetValueOrDefault(leaf),
                    NodeInstead = node => turned.GetValueOrDefault(node),
                    NodeRewrite = (node, twin) => turned.ContainsKey(node) || !Derivatives.TryGetValue(node, out var rules)
                        ? null : WithRules(node, twin, rules, gradients),
                });
            }

            // A subclass routes the gradient to its definition, which is now the reversed
            // expression. Wait for the next derivative before asking it for a contribution.
            private E WithRules(E node, E twin, GradientRule[] rules, Dictionary<E, E> gradients)
            {
                if (rules.Length == 0)
                    return new RuledNode(twin, rules);
                if (!node.HasDefinition || !Array.TrueForAll(rules, rule => ReferenceEquals(rule.Input, node.Definition)))
                    return new RuledNode(twin, [new GradientRule(twin, static (_, _) => throw new NotSupportedException(
                        "A second derivative through NDExpr.Scan needs a nested reverse rule that targets its definition."))]);

                return new RuledNode(twin, Array.ConvertAll(rules, rule => rule with
                {
                    Input = twin,
                    Contribution = (upstream, output) =>
                    {
                        var result = rule.Contribution(upstream, node);
                        if (result is null || ReferenceEquals(result, upstream))
                            return result;

                        // The new gradient already runs in this order. Captured expressions
                        // still refer to the original step. Each caller owns its shape walk.
                        var known = new Dictionary<E, E>(gradients, ReferenceEqualityComparer.Instance)
                        {
                            [node] = output,
                            [node.Definition] = twin,
                            [upstream] = upstream,
                        };
                        var reads = new NDExprSharedNodes.PostOrder<(bool Gradient, bool Previous)>((part, children) =>
                        {
                            if (known.ContainsKey(part))
                                return (true, false);
                            // Prev is available as an array here, but the original rule
                            // only has one previous value. Check before substituting it.
                            bool previous = part is InputNode { IsCarried: true } || Array.Exists(children, static child => child.Previous);
                            if (previous)
                                CheckStepOperation(part);
                            return (Array.Exists(children, static child => child.Gradient), previous);
                        });
                        reads.Resolve(result);
                        return Bind(result, known, part => !reads[part].Gradient, new ReversePass(y));
                    },
                }));
            }
        }

        /// <summary>Writes an expression over other leaves or nodes.</summary>
        /// <param name="expression">The expression.</param>
        /// <param name="context">What takes the place of what. It keeps what it has written, for the next expression.</param>
        /// <returns>The new expression.</returns>
        private static E Bound(E expression, NDExprBindContext context) => NDExprStack.WithRoom(() => expression.BindArrays(context));

        /// <summary>The pass that writes an expression of a step over arrays, all steps side by side (<see cref="Bound"/>).</summary>
        /// <param name="y">The scan's node.</param>
        /// <param name="scan">The scan.</param>
        /// <param name="before">The element before each one, as an array.</param>
        /// <param name="source">The inputs of the step in their original and scan layouts.</param>
        /// <param name="arriving">The input that stands for the gradient, or null when there is none.</param>
        /// <param name="gradient">The gradient to put there.</param>
        /// <returns>The pass.</returns>
        private static NDExprBindContext StepsAsArrays(E y, NDExprRecurrence scan, E before, ScanInputs source, InputNode arriving = null, E gradient = null)
        {
            // A callback can return an expression with reverse rules of its own. Carry them
            // back to the array graph so a later derivative sees the same edges. Our own nodes in the step have some too.
            return new NDExprBindContext
            {
                KeepsLeaves = true,
                LeafRewrite = Leaf,
                ScanLeaf = Leaf,
                // What the step gives is y. Computed once more from the element before it would cost another pass, and would be a second node
                // with a part of the gradient that a second derivative has for y.
                NodeInstead = node => ReferenceEquals(node, scan.Body) ? y : null,
                NodeRewrite = static (_, twin) => ForAPartOfTheGradient(twin),
            };

            E Leaf(E leaf)
            {
                if (leaf is not InputNode read)
                    return null;
                if (ReferenceEquals(read, arriving))
                    return gradient;
                CheckStepInput(read, scan.StepInputs);
                return read.Index == scan.Carried ? before : source.AtStep(read.Index);
            }
        }

        /// <summary>
        ///     What stands in a first derivative for a value inside the step, which it computes for itself from the element before.
        /// </summary>
        /// <param name="twin">A node over arrays that stands for a node of the step.</param>
        /// <returns>It, under rules that refuse what they cannot answer; null when it has none of the caller's.</returns>
        /// <remarks>
        ///     A second derivative has one gradient for this node and another for the one inside the scan. Together they are the gradient of the
        ///     value. A rule that multiplies its gradient by something may be asked for each of them, but two clipped parts are not the clipped
        ///     sum.
        /// </remarks>
        private static E ForAPartOfTheGradient(E twin)
        {
            if (twin is not RuledNode || !twin.HasRulesOfTheCaller || !Derivatives.TryGetValue(twin, out var rules))
                return null;
            return new RuledNode(twin.OperandAt(0), Array.ConvertAll(rules, rule => rule with
            {
                Contribution = (g, node) =>
                {
                    var contribution = rule.Contribution(g, node);
                    bool isAdditive = contribution is null || ReferenceEquals(contribution, g) || IsNumber(contribution, out double value) && value == 0
                        || DependenceOn(g).Resolve(contribution) == Dependence.Proportional;
                    return isAdditive ? contribution
                        : throw new NotSupportedException($"A second derivative through NDExpr.Scan finds {node} in the step and in the first derivative, and would ask its reverse rule for each of the two. That is right for a rule that multiplies the gradient by something, and this one does not.");
                },
            }));
        }

        /// <summary>Says of the parts of an expression how they depend on a gradient.</summary>
        /// <param name="arriving">That gradient: the input that stands for it in a step, or the expression that a rule was given.</param>
        /// <param name="type">The dtype of the arriving gradient, when known.</param>
        /// <returns>The walk, which knows every node it has met.</returns>
        /// <remarks>It has to be right when it says "proportional". Where it does not see that, the result is the same and takes a loop instead
        ///     of a vector.</remarks>
        private static NDExprSharedNodes.PostOrder<Dependence> DependenceOn(E arriving, NPTypeCode type = NPTypeCode.Empty) => new((node, operands) =>
        {
            if (ReferenceEquals(node, arriving))
                return Dependence.Proportional;
            if (node.IsLeaf || Array.TrueForAll(operands, static operand => operand == Dependence.None))
                return Dependence.None;
            return node switch
            {
                UnaryNode { Op: UnaryOp.Negate or UnaryOp.Positive } => operands[0],
                // A narrowing cast must round the actual incoming value at each step.
                CastNode cast when cast.Target == type || cast.Target == NPTypeCode.Double
                    || cast.Target == NPTypeCode.Single && type == NPTypeCode.Half => operands[0],
                BinaryNode { Op: BinaryOp.Add or BinaryOp.Subtract } => operands[0] == operands[1] ? operands[0] : Dependence.Otherwise,
                BinaryNode { Op: BinaryOp.Multiply } => operands[0] == Dependence.None ? operands[1] : operands[1] == Dependence.None ? operands[0] : Dependence.Otherwise,
                BinaryNode { Op: BinaryOp.Divide } => operands[1] == Dependence.None ? operands[0] : Dependence.Otherwise,
                // One branch may be a 0: the gradient under a mask.
                WhereNode when operands[0] == Dependence.None && IsMultiple(node, 1, operands) && IsMultiple(node, 2, operands) => Dependence.Proportional,
                // Even a wrapper with an identity forward value can stop or transform
                // the next derivative. Keep it around the arriving gradient in the loop.
                _ => Dependence.Otherwise,
            };

            static bool IsMultiple(E node, int operand, Dependence[] operands)
                => operands[operand] == Dependence.Proportional || IsNumber(node.OperandAt(operand), out double value) && value == 0;
        });

        private static void CheckStepOperation(E node)
        {
            if (node is ReduceNode or WeightedAverageNode or ArrayFunctionNode)
                throw new NotSupportedException($"A reverse rule inside NDExpr.Scan belongs to one step: the gradient and what the step computes are one element each there, and {node} takes them whole. Do that with arrays that are there before the loop, or put the rule on the result of the scan.");
        }

        /// <summary>Checks what a rule in a step has returned.</summary>
        /// <param name="contribution">It.</param>
        /// <returns><paramref name="contribution"/>.</returns>
        /// <exception cref="NotSupportedException">It reduces, turns or shifts the gradient or a value of the step, of which there is one element
        ///     at a time. The body of a scan may not do that with <see cref="Prev"/> either.</exception>
        private E WithinOneStep(E contribution)
        {
            WithoutOpenShifts(contribution);
            _readsTheStep ??= new((node, operands) =>
            {
                // The arrays that the step reads are there in full before the loop, and a rule may take them whole.
                if (node is InputNode input)
                    return input.IsCarried || input.Index == _stepInputs.Length - 1;
                if (Array.IndexOf(operands, true) < 0)
                    return false;
                CheckStepOperation(node);
                return true;
            });
            _readsTheStep.Resolve(contribution);
            return contribution;
        }

        /// <summary>
        ///     What the rules in the step of a scan give a gradient to beside the elements that their values read. To the pass over the arrays
        ///     these are operands of the scan as well.
        /// </summary>
        /// <param name="y">The scan's node, one of this pass.</param>
        /// <param name="scan">The scan.</param>
        /// <returns>The arrays that delegates have captured, each once, and what the values read whole.</returns>
        private Named[] BesidesTheStep(E y, NDExprRecurrence scan)
        {
            if (!scan.Body.Holds(NDExprContent.Extension))
                return Array.Empty<Named>();
            if (_besidesTheStep.TryGetValue(y, out var known))
                return known;

            var order = new List<E>();
            new NDExprSharedNodes.PostOrder<bool>(static (_, _) => true).Resolve(scan.Body, order);
            var keys = new HashSet<object>(LeafKeys.Instance);
            var besides = new List<Named>();
            foreach (var node in order)
            {
                if (!Derivatives.TryGetValue(node, out var rules))
                    continue;
                foreach (var rule in rules)
                {
                    // A number has no gradient, and our own rules are for operands.
                    if (rule.TakesAnyShape || rule.Input is ConstNode || IsReadByElement(node, rule.Input, out var read))
                        continue;
                    // The rest of the step may read it all the same, and then its number is what the rule knows.
                    bool isInput = rule.Input is InputNode;
                    E input = isInput ? OperandOf(((InputNode)rule.Input).Index) : rule.Input;
                    E whole = read.ConvertAll(leaf => leaf.IsCarried ? null : OperandOf(leaf.Index)).Find(operand => operand is not null && IsPartOf(operand, input));
                    if (whole is not null || !isInput && keys.Add(LeafKeys.Of(input) ?? input))
                        besides.Add(new Named(input, whole));
                }
            }

            return _besidesTheStep[y] = besides.ToArray();

            E OperandOf(int input) => y.OperandAt(input < scan.Carried ? input : input - 1);
        }

        /// <summary>Whether something is read by a part of a step.</summary>
        /// <param name="node">The part.</param>
        /// <param name="input">A node of the step, one of its inputs, or an array or node that may be neither.</param>
        /// <param name="read">Receives the inputs of the step that the part reads, all of them where the answer is no.</param>
        /// <returns>True when it is.</returns>
        private static bool IsReadByElement(E node, E input, out List<InputNode> read)
        {
            // The nearest nodes first: a rule is nearly always for an operand.
            read = new List<InputNode>();
            var met = new HashSet<E>(ReferenceEqualityComparer.Instance);
            var next = new Queue<E>();
            next.Enqueue(node);
            while (next.TryDequeue(out var reader))
                for (int i = 0; i < reader.OperandCount; i++)
                {
                    var operand = reader.OperandAt(i);
                    if (IsTheSame(operand, input))
                        return true;
                    if (!met.Add(operand))
                        continue;
                    if (operand is InputNode leaf)
                        read.Add(leaf);
                    else
                        next.Enqueue(operand);
                }

            return false;
        }

        /// <summary>Whether an array or a node is an expression or is read by it.</summary>
        /// <param name="expression">The expression.</param>
        /// <param name="what">The array or node.</param>
        /// <returns>True when it is.</returns>
        private static bool IsPartOf(E expression, E what)
        {
            var met = new HashSet<E>(ReferenceEqualityComparer.Instance);
            var pending = new Stack<E>();
            pending.Push(expression);
            while (pending.TryPop(out var node))
            {
                if (IsTheSame(node, what))
                    return true;
                if (met.Add(node))
                    for (int i = 0; i < node.OperandCount; i++)
                        pending.Push(node.OperandAt(i));
            }

            return false;
        }

        /// <summary>Whether two nodes are one, or two leaves of one array or input.</summary>
        /// <param name="a">The first one.</param>
        /// <param name="b">The second one.</param>
        /// <returns>True when they are.</returns>
        private static bool IsTheSame(E a, E b) => ReferenceEquals(a, b) || LeafKeys.Of(a) is { } key && LeafKeys.Instance.Equals(key, LeafKeys.Of(b));

        /// <summary>
        ///     Makes operands of the requested intermediates that a scan computes in its step.
        /// </summary>
        /// <param name="wrt">The variables.</param>
        /// <returns>The variables, as nodes of the new <c>_root</c>.</returns>
        /// <remarks>
        ///     In <c>Scan(0.5 * Prev + z, 0)</c> the loop computes <c>z = x * w</c> from the elements of the two arrays, which are the operands of the
        ///     scan; <c>z</c> is none. A gradient by it would miss all that the scan does with it, without a word when something else reads it
        ///     too. The same scan over <c>z</c> as an array has the same value, and hands it its gradient.
        /// </remarks>
        /// <exception cref="NotSupportedException">The scan was built by a reverse rule inside another scan.</exception>
        private E[] OutOfTheSteps(E[] wrt)
        {
            if (!_root.Holds(NDExprContent.ArrayFunction) || Array.TrueForAll(wrt, variable => variable.IsLeaf))
                return wrt;
            var wanted = new HashSet<E>(Array.FindAll(wrt, variable => !variable.IsLeaf), ReferenceEqualityComparer.Instance);
            var order = new List<E>();
            new NDExprSharedNodes.PostOrder<bool>(static (_, _) => true).Resolve(_root, order);
            var scans = order.FindAll(node => node is ArrayFunctionNode { Function: NDExprRecurrence { Source: { } step } } && IsInTheStep(node, step));
            if (scans.Count == 0)
                return wrt;

            // One pass writes all of it, so what the scans and the rest of the expression share is still shared. With a ScanLeaf it carries
            // the reverse rules over to the nodes it builds. The scans come first, an inner one before the scan that reads it, each built on
            // this thread: that asks every node of its step for its operands, which a class of the caller's may compute.
            var instead = new Dictionary<E, E>(ReferenceEqualityComparer.Instance);
            var context = new NDExprBindContext { KeepsLeaves = true, ScanLeaf = static _ => null, NodeInstead = node => instead.GetValueOrDefault(node) };
            foreach (var node in scans)
            {
                var scan = (NDExprRecurrence)((ArrayFunctionNode)node).Function;
                E step = Bound(scan.Source, context), init = Bound(node.OperandAt(node.OperandCount - 1), context);
                instead.Add(node, NDExprRecurrence.Of(step, init, scan.Axis, new HashSet<E>(wanted.Select(TwinOf), ReferenceEqualityComparer.Instance)));
            }

            _root = Bound(_root, context);
            return Array.ConvertAll(wrt, TwinOf);

            E TwinOf(E node) => !node.IsLeaf && context.Rebuilt.TryGet(node, out var twin) ? twin : node;

            // What the step takes from before the loop is an operand already, and whatever lies below that is a node of the expression.
            bool IsInTheStep(E y, E step)
            {
                var met = new HashSet<E>(ReferenceEqualityComparer.Instance);
                for (int i = 0; i < y.OperandCount; i++)
                    met.Add(y.OperandAt(i));
                var pending = new Stack<E>();
                pending.Push(step);
                while (pending.TryPop(out var node))
                {
                    if (node.IsLeaf || !met.Add(node))
                        continue;
                    if (wanted.Contains(node))
                        return !step.Holds(NDExprContent.Input) ? true
                            : throw new NotSupportedException($"A gradient by {node} is wanted, which a reverse rule reads in a NDExpr.Scan of its own inside the step of another one.");
                    for (int i = 0; i < node.OperandCount; i++)
                        pending.Push(node.OperandAt(i));
                }

                return false;
            }
        }
    }
}
