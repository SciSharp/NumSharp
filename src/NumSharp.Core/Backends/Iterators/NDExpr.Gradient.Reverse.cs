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
        private readonly E _root;
        private readonly Shape[] _inputShapes;          // of numbered inputs, for the body of a scan
        private readonly NPTypeCode[] _inputTypes;
        private readonly List<E> _order;                // operands before what reads them, leaves left out
        private readonly Dictionary<E, Shape> _shapes = new(ReferenceEqualityComparer.Instance);
        private readonly Stack<(E Parent, int Next)> _pendingShapes = new();
        private readonly Dictionary<E, E> _adjoints = new(ReferenceEqualityComparer.Instance);
        private readonly Dictionary<object, E> _ofLeaves = new(LeafKeys.Instance);
        private readonly Dictionary<object, List<Repeated>> _repeated = new(LeafKeys.Instance);   // gradients that still have to be summed
        private readonly HashSet<E> _reached = new(ReferenceEqualityComparer.Instance);    // the nodes a variable reaches
        private readonly HashSet<object> _wantedLeaves = new(LeafKeys.Instance);
        private Dictionary<E, NPTypeCode> _types;       // of the bound twins of the nodes
        private NDExprNodeMap<E> _twins;                // node -> its bound twin

        /// <summary>Starts a walk.</summary>
        /// <param name="root">What is differentiated.</param>
        /// <param name="inputShapes">The shapes of its numbered inputs, or null when its leaves are arrays.</param>
        /// <param name="inputTypes">Their dtypes, or null.</param>
        public ReversePass(E root, Shape[] inputShapes, NPTypeCode[] inputTypes)
        {
            _root = root;
            _inputShapes = inputShapes;
            _inputTypes = inputTypes;
            _order = root.IsLeaf ? new List<E>() : NDExprStack.WithRoom(() => NDExprSharedNodes.OperandsFirst(root, out _));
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
            foreach (var variable in wrt)
            {
                if (variable is ArrayNode { Array: { } array } && !IsFloating(array.typecode))
                    throw new ArgumentException($"A gradient needs a variable of a floating dtype, not {array.dtype}.", nameof(wrt));
                if (LeafKeys.Of(variable) is { } key)
                    _wantedLeaves.Add(key);
                else
                    _reached.Add(variable);
            }

            RefuseViewsOfVariables();
            if (!isPartial)
            {
                var shape = ShapeOf(_root);
                if (!IsFloating(TypeOf(_root)))
                    throw new NotSupportedException("A gradient requires a real floating-point output.");
                if (seed is not null && !ShapeOf(seed).dimensions.AsSpan().SequenceEqual(shape.dimensions))
                    throw new ArgumentException("The VJP seed must have the same shape as the output.", nameof(seed));
                if (seed is not null)
                    seed = E.Cast(seed, TypeOf(_root));
                if (_reached.Count > 0)
                {
                    if (!_reached.IsSubsetOf(_order))
                        throw new ArgumentException("A requested intermediate must be a node of the expression.", nameof(wrt));
                    foreach (var v in _reached)
                        if (!IsFloating(TypeOf(v)))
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
                        throw new NotSupportedException($"The expression reads a variable of shape {GradientArrayFunction.Tuple(own.Shape.dimensions)} through another array over the same memory, of shape {GradientArrayFunction.Tuple(array.Shape.dimensions)}: that part would be missing from the gradient. Use NDExpr.Take for tracked indexing, or pass a copy for an independent input.");
                }
            }
        }

        // What is known of a node

        /// <summary>Whether a dtype can carry a gradient.</summary>
        /// <param name="type">The dtype.</param>
        /// <returns>True for the real floating dtypes.</returns>
        private static bool IsFloating(NPTypeCode type) => type is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Decimal;

        /// <summary>Whether a variable is among what a node reads.</summary>
        /// <param name="node">The node.</param>
        /// <returns>True when its gradient is needed.</returns>
        private bool Reaches(E node) => LeafKeys.Of(node) is { } key ? _wantedLeaves.Contains(key) : _reached.Contains(node);

        /// <summary>Whether a variable reaches one of a node's operands.</summary>
        /// <param name="node">The node.</param>
        /// <returns>True when it does.</returns>
        private bool AnyOperandReaches(E node)
        {
            for (int i = 0; i < node.OperandCount; i++)
                if (Reaches(node.OperandAt(i)))
                    return true;
            return false;
        }

        /// <summary>The shape a node's value will have.</summary>
        /// <param name="node">The node, one of the result's or of a gradient's.</param>
        /// <returns>The shape.</returns>
        /// <exception cref="NotSupportedException">The operands do not fit together; the evaluation says it in NumPy's words.</exception>
        private Shape ShapeOf(E node)
        {
            // A VJP seed or a newly generated gradient can be much deeper than the forward
            // graph. Resolve each shape once, without spending one call frame per operand.
            int next = 0;
            while (true)
            {
                if (!_shapes.TryGetValue(node, out var known))
                {
                    while (next < node.OperandCount && _shapes.ContainsKey(node.OperandAt(next)))
                        next++;
                    if (next < node.OperandCount)
                    {
                        _pendingShapes.Push((node, next + 1));
                        node = node.OperandAt(next);
                        next = 0;
                        continue;
                    }
                    known = _shapes[node] = ResolveShape(node);
                }
                if (!_pendingShapes.TryPop(out var parent))
                    return known;
                (node, next) = parent;
            }
        }

        private Shape ResolveShape(E node)
        {
            Shape shape;
            if (node is ArrayNode array)
                shape = new Shape(array.Array.Shape.dimensions, copy: false);
            else if (node is InputNode input)
                shape = _inputShapes[input.Index];
            else if (node.IsLeaf)
                shape = Shape.NewScalar();
            else
            {
                var operands = new Shape[node.OperandCount];
                for (int i = 0; i < operands.Length; i++)
                    operands[i] = _shapes[node.OperandAt(i)];
                if (!node.TryShapeOver(operands, out shape))
                    throw new NotSupportedException($"The operands of {node} do not go together: {string.Join(", ", operands.Select(o => GradientArrayFunction.Tuple(o.dimensions)))}.");
            }

            return shape;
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

            // A node without an array below it is its own twin.
            return node is InputNode input ? _inputTypes[input.Index] : _types[_twins.TryGet(node, out var twin) ? twin : node];
        }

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
                Accumulate(node, InTypeOf(node, reader, Unbroadcast(sum, from, ShapeOf(node))));
        }

        /// <summary>A gradient in the dtype of the operand it goes to.</summary>
        /// <param name="operand">The operand.</param>
        /// <param name="node">The node that hands it down, whose dtype the gradient has.</param>
        /// <param name="g">The gradient.</param>
        /// <returns><paramref name="g"/> itself where the two have one dtype.</returns>
        private E InTypeOf(E operand, E node, E g)
        {
            var type = TypeOf(operand);
            return type == TypeOf(node) || !IsFloating(type) ? g : IsNumber(g, out double value) ? Number(value, type) : E.Cast(g, type);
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
        /// <returns>A gradient that broadcasts to <paramref name="to"/>.</returns>
        private E Unbroadcast(E g, Shape from, Shape to)
        {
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
            return Times(g, times);
        }

        /// <summary>A gradient with all its elements, in its node's dtype: what a function over whole arrays reads, and what a caller gets.</summary>
        /// <param name="g">The gradient.</param>
        /// <param name="node">Its node.</param>
        /// <returns>The gradient, repeated in a view when it was smaller.</returns>
        private E InFull(E g, E node)
        {
            // A caller's rule (NDExpr.CustomGradient) may give a number without a dtype: an array of it would be float64 beside float32 variables.
            if (g is ConstNode)
                g = E.Cast(g, TypeOf(node));
            long[] dims = ShapeOf(node).dimensions;
            return ShapeOf(g).dimensions.AsSpan().SequenceEqual(dims) ? g : E.BroadcastTo(g, dims);
        }

    }
}
