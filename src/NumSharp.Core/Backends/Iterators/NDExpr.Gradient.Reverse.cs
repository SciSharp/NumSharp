using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    /// <summary>One walk from a result back to its variables.</summary>
    /// <remarks>
    ///     Gradients stay as small as they can: the gradient of a sum's operand is one number until something needs it in full. A node of
    ///     the forward expression that appears in a gradient (<c>exp(x)</c> in its own) is the same node, so an evaluation of both has it once.
    /// </remarks>
    private sealed partial class ReversePass
    {
        private E _root;
        private readonly InputNode[] _stepInputs;      // numbered inputs of one scan body
        private readonly NPTypeCode[] _inputTypes;
        private readonly Shape _stepShape;             // what each of them stands for: one element, or the elements of all steps
        private readonly ReversePass _outer;           // the pass over the arrays around that scan
        private OpenShifts _openShifts;                // made for the first expression with one
        private readonly List<E> _order = new();       // operands before what reads them, leaves left out
        private readonly NDExprSharedNodes.PostOrder<Shape> _shapes;
        private readonly Dictionary<E, E> _adjoints = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<object, E> _ofLeaves = new(LeafKeys.Instance);
        private readonly Dictionary<object, List<Repeated>> _repeated = new(LeafKeys.Instance);   // gradients that still have to be summed
        private readonly HashSet<E> _reached = new(ReferenceEqualityComparer.Instance);    // the nodes a variable reaches
        private readonly HashSet<object> _wantedLeaves = new(LeafKeys.Instance);
        private Dictionary<E, NPTypeCode> _types;       // of the bound twins of the nodes
        private NDExprNodeMap<E> _twins;                // node -> its bound twin

        /// <summary>Starts a walk over an expression of arrays.</summary>
        /// <param name="root">What is differentiated.</param>
        public ReversePass(E root) : this(root, null, null, default, null)
        {
        }

        /// <summary>Starts a walk over the step of a scan.</summary>
        /// <param name="root">The step.</param>
        /// <param name="stepInputs">Its inputs.</param>
        /// <param name="inputTypes">Their dtypes.</param>
        /// <param name="stepShape">The shape each of them counts as: () for one step, or the scan's for all steps side by side. With the
        ///     second, an array that a rule brings along meets the steps element by element.</param>
        /// <param name="outer">The pass over the arrays, which knows the nodes that are no part of the step.</param>
        public ReversePass(E root, InputNode[] stepInputs, NPTypeCode[] inputTypes, Shape stepShape, ReversePass outer)
        {
            _root = root;
            _stepInputs = stepInputs;
            _inputTypes = inputTypes;
            _stepShape = stepShape;
            _outer = outer;
            _shapes = new(ResolveShape);
        }

        /// <summary>Two leaves are one variable when they read the same array, or have the same number.</summary>
        private sealed class LeafKeys : IEqualityComparer<object>
        {
            /// <summary>The only one.</summary>
            public static readonly LeafKeys Instance = new();

            /// <summary>What a leaf is known by: its array, or its number. An NDArray's own <c>Equals</c> compares elements.</summary>
            /// <param name="leaf">The leaf.</param>
            /// <returns>The key; null for a literal.</returns>
            /// <remarks>The casts are needed: an int converts to an NDArray, so without them the switch is one of arrays and gives each number
            ///     as a new one.</remarks>
            public static object Of(E leaf) => leaf switch { ArrayNode array => (object)array.Array, InputNode input => (object)input.Index, _ => null };

            /// <inheritdoc/>
            public new bool Equals(object x, object y) => ReferenceEquals(x, y) || x is int one && y is int other && one == other;

            /// <inheritdoc/>
            public int GetHashCode(object key) => key is int index ? index : RuntimeHelpers.GetHashCode(key);
        }

        /// <summary>Walks.</summary>
        /// <param name="seed">The gradient of the result; null for 1.</param>
        /// <param name="wrt">The variables.</param>
        /// <param name="isPartial">Whether the caller wants a factor as it comes: null for zero, one number where all elements are the same. Else
        ///     every gradient has its variable's shape and dtype.</param>
        /// <returns>A gradient per variable.</returns>
        /// <exception cref="ArgumentException">A variable is not of a floating dtype.</exception>
        /// <exception cref="NotSupportedException">A node on the way has no derivative.</exception>
        public E[] Run(E seed, E[] wrt, bool isPartial)
        {
            if (_stepInputs is null)
                wrt = OutOfTheSteps(wrt);
            // An expression with a shift that has no fill is differentiated as the one over slices that an evaluation runs. The step of
            // a scan never has one: it is an operand of the scan there.
            if (_root.Holds(NDExprContent.Shift))
            {
                foreach (var variable in wrt)
                    if (!variable.IsLeaf)
                        WithSlices.Keep(variable);
                _root = WithoutOpenShifts(_root);
                wrt = Array.ConvertAll(wrt, variable => WithoutOpenShifts(variable));
            }

            foreach (var variable in wrt)
            {
                if (variable is ArrayNode { Array: { } array } && !array.typecode.IsFloatingPoint())
                    throw new ArgumentException($"A gradient needs a variable of a floating dtype, not {array.dtype}.", nameof(wrt));
                if (LeafKeys.Of(variable) is { } key)
                    _wantedLeaves.Add(key);
                else
                    _reached.Add(variable);
            }

            // Only the forward graph belongs in the order, never a VJP seed or a contribution.
            var shape = _shapes.Resolve(_root, _order);
            RefuseViewsOfVariables();
            if (!isPartial)
            {
                if (!TypeOf(_root).IsFloatingPoint())
                    throw new NotSupportedException("A gradient requires a real floating-point output.");
                if (seed is not null)
                    seed = WithoutOpenShifts(seed);
                if (seed is not null && !ShapeOf(seed).dimensions.AsSpan().SequenceEqual(shape.dimensions))
                    throw new ArgumentException("The VJP seed must have the same shape as the output.", nameof(seed));
                if (seed is not null)
                    seed = E.Cast(seed, TypeOf(_root));
                if (_reached.Count > 0)
                {
                    if (!_reached.IsSubsetOf(_order))
                        throw new ArgumentException("A requested intermediate must be a node of the expression.", nameof(wrt));
                    foreach (var v in _reached)
                        if (!TypeOf(v).IsFloatingPoint())
                            throw new ArgumentException("A gradient requires floating-point variables.", nameof(wrt));
                }
            }
            // A requested intermediate receives a gradient, but only needs a derivative rule if
            // one of its inputs also depends on a requested variable.
            HashSet<E> boundaries = null;
            foreach (var node in _order)
                if (Derivatives.TryGetValue(node, out var rules) ? Array.Exists(rules, rule => Reaches(rule.Input)) : AnyOperandReaches(node))
                    _reached.Add(node);
                else if (_reached.Contains(node))
                    (boundaries ??= new(ReferenceEqualityComparer.Instance)).Add(node);

            Accumulate(_root, seed ?? Number(1, TypeOf(_root)));
            for (int i = _order.Count - 1; i >= 0; i--)
            {
                if (!_reached.Contains(_order[i]))
                    continue;
                // Everything that reads the node has been here before it, so its gradient is complete.
                Settle(_order[i]);
                if (boundaries?.Contains(_order[i]) != true && _adjoints.TryGetValue(_order[i], out var g))
                    Pull(_order[i], g);
            }

            foreach (var variable in wrt)
                Settle(variable);

            return Array.ConvertAll(wrt, variable =>
            {
                var g = LeafKeys.Of(variable) is { } key ? _ofLeaves.GetValueOrDefault(key) : _adjoints.GetValueOrDefault(variable);
                return isPartial ? g : g is null ? E.BroadcastTo(E.Cast(0.0, TypeOf(variable)), ShapeOf(variable).dimensions) : InFull(g, variable);
            });
        }

        /// <summary>Refuses an expression that reads a variable through another array over the same memory, a slice or a transpose that was taken
        ///     before the expression was written. That array is a leaf of its own, so what is read through it would be missing from the gradient
        ///     without a word.</summary>
        /// <exception cref="NotSupportedException">There is such an array.</exception>
        private void RefuseViewsOfVariables()
        {
            if (_wantedLeaves.Count == 0)
                return;
            var read = new HashSet<NDArray>(ReferenceEqualityComparer.Instance);
            if (_root is ArrayNode root)
                read.Add(root.Array);
            foreach (var node in _order)
                for (int i = 0; i < node.OperandCount; i++)
                    if (node.OperandAt(i) is ArrayNode { Array: { } array })
                        read.Add(array);
            // Index each distinct buffer range once. Scanning every leaf for every parameter is
            // quadratic even for a network whose parameters all have separate storage.
            var inputs = read.ToArray();
            var ranges = new NDMemExtents(inputs);
            foreach (var variable in _wantedLeaves)
            {
                if (variable is not NDArray own)
                    continue;
                foreach (int index in ranges.Near(own))
                {
                    var array = inputs[index];
                    if (!ReferenceEquals(array, own) && NDMemOverlap.SolveMayShareMemory(array, own, -1) != MemOverlap.No)
                        throw new NotSupportedException($"The expression reads a variable of shape {Shape.PythonTupleRepr(own.Shape.dimensions)} through another array over the same memory, of shape {Shape.PythonTupleRepr(array.Shape.dimensions)}: that part would be missing from the gradient. Use NDExpr.Take for tracked indexing, or pass a copy for an independent input.");
                }
            }
        }

        // What is known of a node

        /// <summary>What writes the shifts without a fill as slices, made when an expression first has one.</summary>
        private OpenShifts WithSlices
        {
            get
            {
                if (_openShifts is not null)
                    return _openShifts;
                // It asks for shapes before the pass has its order, which lists the nodes that _shapes meets for the first time. So it has a
                // walk of its own: a node missing in the order would give its operands no gradient.
                var shapes = new NDExprSharedNodes.PostOrder<Shape>(ResolveShape);
                return _openShifts = new OpenShifts(node => shapes.Resolve(node));
            }
        }

        /// <summary>An expression whose nodes have shapes of their own: one that brings a shift without a fill along is written over slices.</summary>
        /// <param name="expression">The loss, a variable, a seed or what a rule returned.</param>
        /// <param name="isOfARule">Whether it is the last of these (<see cref="OpenShifts.Without"/>).</param>
        /// <returns>An expression of the same value; <paramref name="expression"/> itself when it has no such shift.</returns>
        /// <exception cref="NotSupportedException">It is a rule's inside a scan, where one step has nothing beside it, or see
        ///     <see cref="OpenShifts.Without"/>.</exception>
        private E WithoutOpenShifts(E expression, bool isOfARule = false)
        {
            if (!expression.Holds(NDExprContent.Shift))
                return expression;
            if (_stepInputs is not null)
                throw new NotSupportedException("A reverse rule inside NDExpr.Scan has one element of each array, and NDExpr.Shift without a fill reads the ones beside it. Give the shift a fill, or read it in the body of the scan.");
            return WithSlices.Without(expression, isOfARule);
        }

        /// <summary>Whether a variable is among what a node reads.</summary>
        /// <param name="node">The node.</param>
        /// <returns>True when its gradient is needed.</returns>
        private bool Reaches(E node) => LeafKeys.Of(node) is { } key ? _wantedLeaves.Contains(key) : _reached.Contains(node);

        /// <summary>Whether a variable reaches something that a node hands a gradient to: its operands, and for a scan what a rule in its body
        ///     names beside them.</summary>
        /// <param name="node">The node, one without rules of its own.</param>
        /// <returns>True when it does.</returns>
        private bool AnyOperandReaches(E node)
        {
            for (int i = 0; i < node.OperandCount; i++)
                if (Reaches(node.OperandAt(i)))
                    return true;
            return node is ArrayFunctionNode { Function: NDExprRecurrence scan } && Array.Exists(BesidesTheStep(node, scan), named => Reaches(named.Input));
        }

        /// <summary>The shape a node's value will have.</summary>
        /// <param name="node">The node, one of the result's or of a gradient's.</param>
        /// <returns>The shape.</returns>
        /// <exception cref="NotSupportedException">The operands do not fit together; the evaluation says it in NumPy's words.</exception>
        private Shape ShapeOf(E node) => _shapes.Resolve(node);

        /// <summary>The shape of a node whose operands are known. Every expression that the pass meets comes by here, so what cannot be
        ///     differentiated whatever it stands in is refused here too.</summary>
        /// <param name="node">The node.</param>
        /// <param name="operands">Its operands' shapes.</param>
        /// <returns>The shape.</returns>
        /// <exception cref="NotSupportedException">The operands do not fit together, or the node is an np.matrix or a positional input of a
        ///     rule's.</exception>
        private Shape ResolveShape(E node, Shape[] operands)
        {
            if (node is ArrayNode array)
            {
                // The rules multiply elements with `*`, and beside a matrix np.evaluate runs that as the matrix product: the loss's own
                // products and the ones that a rule adds. Its reductions keep two axes, and its class goes on to every result.
                if (NDSubclass.KindOf(array.Array) == NDSubclassKind.Matrix)
                    throw new NotSupportedException("Gradients are over plain arrays, and the expression reads an np.matrix, whose operator * is the matrix product and whose reductions keep two axes. Use np.asarray(m), a view of the same memory, as operand and as variable, and NDExpr.MatMul for a product.");
                return new Shape(array.Array.Shape.dimensions, copy: false);
            }

            if (node is InputNode input)
            {
                CheckStepInput(input, _stepInputs);
                return _stepShape;
            }
            if (node.IsLeaf)
                return Shape.NewScalar();
            if (!node.TryShapeOver(operands, out var shape))
                throw new NotSupportedException($"The operands of {node} do not go together: {string.Join(", ", operands.Select(o => Shape.PythonTupleRepr(o.dimensions)))}.");
            return shape;
        }

        // A positional leaf returned by a callback must not silently alias a numbered
        // input of the step, even when its index is in range.
        private static void CheckStepInput(InputNode input, InputNode[] stepInputs)
        {
            if (stepInputs is null || input.Index >= stepInputs.Length || !ReferenceEquals(stepInputs[input.Index], input))
                throw new NotSupportedException("A gradient contribution cannot introduce a positional input.");
        }

        /// <summary>The dtype of a node of the result.</summary>
        /// <param name="node">The node.</param>
        /// <returns>The dtype; a node that is no part of the result (a variable it does not read) says its own.</returns>
        private NPTypeCode TypeOf(E node)
        {
            if (node is ArrayNode array)
                return array.Array.typecode;
            if (_types is null)
                _types = NDExprStack.WithRoom(ResolveTypes);

            if (node is InputNode input)
                return _inputTypes[input.Index];
            // A node without an array below it is its own twin.
            if (!_twins.TryGet(node, out var twin))
                twin = node;
            // One that a rule in a step names, and that is no part of the step, is the outer pass's.
            return _outer is null || _types.ContainsKey(twin) ? _types[twin] : _outer.TypeOf(node);
        }

        /// <summary>The dtypes of the nodes of the result, all at once.</summary>
        /// <returns>The dtype of each bound twin.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread (<see cref="NDExprStack"/>).</exception>
        private Dictionary<E, NPTypeCode> ResolveTypes()
        {
            var context = new NDExprBindContext();
            var bound = _root.BindArrays(context);
            bound.ResolveNumPyTypes(_inputTypes ?? context.Operands.Select(a => a.typecode).ToArray(), out var types);
            _twins = context.Rebuilt;
            return types;
        }

        // Gradients on their way down

        // Near the loss a gradient is one number: 1, then -1 or 1 / N. Such a number carries its node's dtype, float32(1), for NumPy computes
        // numbers without one among themselves in float64, and everything that meets the result is float64 from there on. Arithmetic between
        // numbers is done here.

        /// <summary>A gradient that is one number.</summary>
        /// <param name="value">The number.</param>
        /// <param name="type">Its node's dtype.</param>
        /// <returns>The expression.</returns>
        private static E Number(double value, NPTypeCode type) => E.Cast(value, type);

        /// <summary>Whether an expression is a number.</summary>
        /// <param name="x">The expression.</param>
        /// <param name="value">Receives it.</param>
        /// <returns>False when it reads an array or computes something.</returns>
        private static bool IsNumber(E x, out double value)
        {
            var number = x as ConstNode ?? (x is CastNode ? x.OperandAt(0) as ConstNode : null);
            value = number?.FloatValue ?? 0;
            return number is not null;
        }

        /// <summary>The dtype a number of a gradient carries.</summary>
        /// <param name="g">The number.</param>
        /// <returns>Its dtype; float64 for a caller's own seed without one.</returns>
        private static NPTypeCode TypeOfNumber(E g) => g is CastNode cast ? cast.Target : NPTypeCode.Double;

        /// <summary>A gradient with the other sign.</summary>
        /// <param name="g">The gradient.</param>
        /// <returns>The expression.</returns>
        private static E Negated(E g) => IsNumber(g, out double value) ? Number(-value, TypeOfNumber(g)) : -g;

        /// <summary>A product, without a factor of 1.</summary>
        /// <param name="g">The gradient.</param>
        /// <param name="x">The factor.</param>
        /// <returns>The expression.</returns>
        private E Times(E g, E x)
            => IsNumber(x, out double factor) ? factor == 1 ? g : IsNumber(g, out double value) ? Number(value * factor, TypeOfNumber(g)) : g * x
                : IsNumber(g, out value) && value == 1 ? InTypeOfNumber(x, g) : g * x;

        /// <summary>A quotient, without a divisor of 1.</summary>
        /// <param name="g">The gradient.</param>
        /// <param name="x">The divisor.</param>
        /// <returns>The expression.</returns>
        private E Over(E g, E x)
            => IsNumber(x, out double divisor) ? divisor == 1 ? g : IsNumber(g, out double value) ? Number(value / divisor, TypeOfNumber(g)) : g / x
                : IsNumber(g, out value) && value == 1 ? 1.0 / InTypeOfNumber(x, g) : g / x;

        /// <summary>An operand that stands for its product with a gradient of 1, in the dtype the product would have. Without it the gradient of
        ///     <c>mask * x</c> is the mask itself, and the sum of two such gradients is NumPy's sum of truth values: 1 where 2 belongs.</summary>
        /// <param name="x">The operand, or an expression of the rules, which has its node's dtype already.</param>
        /// <param name="g">The gradient, a number.</param>
        /// <returns><paramref name="x"/> itself where the two have one dtype.</returns>
        private E InTypeOfNumber(E x, E g)
        {
            var type = TypeOfNumber(g);
            // Resolves the dtypes of the result, if nothing has yet: only its own nodes are known by them.
            TypeOf(_root);
            bool isOwn = x is ArrayNode or InputNode || _twins.TryGet(x, out _) || _types.ContainsKey(x);
            return isOwn && TypeOf(x) != type ? E.Cast(x, type) : x;
        }

        /// <summary>The sum of two gradients of one node.</summary>
        /// <param name="sum">What it has received.</param>
        /// <param name="g">What comes.</param>
        /// <returns>The expression.</returns>
        private static E Plus(E sum, E g) => IsNumber(sum, out double one) && IsNumber(g, out double other) ? Number(one + other, TypeOfNumber(sum)) : sum + g;

        /// <summary>Hands a gradient to an operand of an elementwise node: summed over the axes along which the operand was repeated, and in the
        ///     operand's dtype.</summary>
        /// <param name="node">The node.</param>
        /// <param name="operand">The operand.</param>
        /// <param name="contribution">The gradient as it is at the node's elements, or what broadcasts to it; null for zero.</param>
        private void Give(E node, E operand, E contribution)
        {
            if (contribution is null || !Reaches(operand))
                return;
            Shape from = ShapeOf(node), to = ShapeOf(operand);
            if (from.dimensions.AsSpan().SequenceEqual(to.dimensions))
            {
                // float64 computed with a float32 variable: its gradient is float32 again.
                Accumulate(operand, InTypeOf(operand, node, contribution));
                return;
            }

            // The operand was repeated, so its gradient is a sum. A weight that fifty layers share would get fifty of them, each a statement of
            // its own over arrays that may be tiny. What the layers give is added up first, inside one loop, and summed once (Settle).
            object key = LeafKeys.Of(operand) ?? operand;
            if (!_repeated.TryGetValue(key, out var groups))
                _repeated[key] = groups = new List<Repeated>();
            int at = groups.FindIndex(group => group.From.dimensions.AsSpan().SequenceEqual(from.dimensions) && TypeOf(group.Node) == TypeOf(node));
            if (at < 0)
                groups.Add(new Repeated(node, from, contribution));
            else
                groups[at] = groups[at] with { Sum = Plus(groups[at].Sum, contribution) };
        }

        /// <summary>What nodes of one shape and dtype have given to an operand that they repeat, before it is summed.</summary>
        /// <param name="Node">One of the nodes.</param>
        /// <param name="From">Their shape.</param>
        /// <param name="Sum">What they gave, over all their elements or what broadcasts to them.</param>
        private sealed record Repeated(E Node, Shape From, E Sum);

        /// <summary>Completes a gradient whose node was repeated: one sum per shape it was repeated to.</summary>
        /// <param name="node">The node or variable. Nothing that reads it is left to visit.</param>
        private void Settle(E node)
        {
            if (!_repeated.Remove(LeafKeys.Of(node) ?? node, out var groups))
                return;
            foreach (var (reader, from, sum) in groups)
                Accumulate(node, InTypeOf(node, reader, Unbroadcast(sum, from, ShapeOf(node), TypeOf(reader))));
        }

        /// <summary>A gradient in the dtype of the operand it goes to.</summary>
        /// <param name="operand">The operand.</param>
        /// <param name="node">The node that hands it down, whose dtype the gradient has.</param>
        /// <param name="g">The gradient.</param>
        /// <returns><paramref name="g"/> itself where the two have one dtype.</returns>
        private E InTypeOf(E operand, E node, E g)
        {
            var type = TypeOf(operand);
            return type == TypeOf(node) || !type.IsFloatingPoint() ? g : IsNumber(g, out double value) ? Number(value, type) : E.Cast(g, type);
        }

        /// <summary>Adds a gradient to what a node or a variable has received.</summary>
        /// <param name="node">The node.</param>
        /// <param name="contribution">The gradient; it broadcasts to the node's shape.</param>
        private void Accumulate(E node, E contribution)
        {
            if (LeafKeys.Of(node) is { } key)
                _ofLeaves[key] = _ofLeaves.TryGetValue(key, out var sum) ? Plus(sum, contribution) : contribution;
            else if (node is not ConstNode)
                _adjoints[node] = _adjoints.TryGetValue(node, out var sum) ? Plus(sum, contribution) : contribution;
        }

        /// <summary>The gradient of a broadcast: the sum over each axis along which one element was read many times.</summary>
        /// <param name="g">The gradient over the elements that were computed. It may itself have one element where they are all the same.</param>
        /// <param name="from">The shape of what was computed.</param>
        /// <param name="to">The operand's shape.</param>
        /// <param name="type">The gradient's dtype.</param>
        /// <returns>A gradient that broadcasts to <paramref name="to"/>.</returns>
        private E Unbroadcast(E g, Shape from, Shape to, NPTypeCode type)
        {
            // An empty sum is zero even if the compact gradient holds NaN or infinity.
            // Multiplying that representative element by the repeat count would give NaN.
            if (from.size == 0 && to.size != 0)
                return Number(0, type);
            long[] full = from.dimensions, own = to.dimensions, has = ShapeOf(g).dimensions;
            int lead = full.Length - own.Length, missing = full.Length - has.Length;
            List<int> gone = new(), kept = new();
            double times = 1;   // a sum over n equal elements that g has as one
            for (int i = missing; i < full.Length; i++)
                if (i < lead)
                    gone.Add(i - missing);
                else if (own[i - lead] != full[i] && has[i - missing] == full[i])
                    kept.Add(i - missing);
            for (int i = 0; i < full.Length; i++)
                if ((i < lead || own[i - lead] != full[i]) && (i < missing || has[i - missing] != full[i]))
                    times *= full[i];
            // The kept ones first, whose axes would be numbered anew without the others.
            if (kept.Count > 0)
                g = E.Sum(g, kept.ToArray(), keepdims: true);
            if (gone.Count > 0)
                g = E.Sum(g, gone.ToArray());
            // A number takes the dtype of the array beside it, and float16 ends at 65,504: a hundred thousand equal shares of 0.00001 would be
            // infinite instead of 1. (Integers are exact there up to 2048.)
            return type == NPTypeCode.Half && times > 2048 && !IsNumber(g, out _)
                ? E.Cast(E.Cast(g, NPTypeCode.Single) * times, NPTypeCode.Half)
                : Times(g, times);
        }

        /// <summary>A gradient with all its elements, in its node's dtype: what a function over whole arrays reads, and what a caller gets.</summary>
        /// <param name="g">The gradient.</param>
        /// <param name="node">Its node.</param>
        /// <returns>The gradient, repeated in a view when it was smaller.</returns>
        private E InFull(E g, E node)
        {
            // What is made of numbers has no dtype: an array of it would be float64 beside float32 variables. A caller's rule may return
            // it, and the factor of an operand may be such a number under a rule of its own, which is a node to the ones here.
            if (g.IsOfNumbers && g is not CastNode)
                g = E.Cast(g, TypeOf(node));
            long[] dims = ShapeOf(node).dimensions;
            return ShapeOf(g).dimensions.AsSpan().SequenceEqual(dims) ? g : E.BroadcastTo(g, dims);
        }

    }
}
