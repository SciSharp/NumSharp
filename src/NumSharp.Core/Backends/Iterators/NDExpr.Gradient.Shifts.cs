using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using E = NumSharp.Backends.Iteration.NDExpr;

namespace NumSharp.Backends.Iteration;

public abstract partial class NDExpr
{
    /// <summary>
    ///     Writes the shifts without a fill (<see cref="ShiftNode"/>) out of an expression, for the reverse pass.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Such a shift shortens the whole elementwise expression around it: in <c>w * (x - Shift(x, 1))</c> the first element of <c>w</c>
    ///         is read by nothing, and a mean divides by one element less. So the shape of a node depends on what stands beside it, and a rule
    ///         that sees one node and its operands can know neither. An evaluation never has that problem, for it runs the expression over
    ///         slices of its operands (NDExpr.Shifts.cs). Here the same slices are written down as <see cref="Slice"/> nodes, whose shapes and
    ///         rules are plain: <c>w[1:] * (x[1:] - x[:-1])</c>.
    ///     </para>
    ///     <para>
    ///         Going up, each node learns how far the shifts below it reach over its ends (<see cref="Extent"/>). An expression has a result at
    ///         the places that are left. Going down from there, each node is written for the places at which its reader reads it, and once for
    ///         each such set (<see cref="Part"/>): when every layer of a network subtracts its mean, each of the means reads all the layers
    ///         below, and finds them written.
    ///     </para>
    ///     <para>
    ///         Some nodes stay nodes, computed as they are and sliced afterwards (<see cref="_kept"/>): a requested intermediate, a node with
    ///         reverse rules of its own, and what such a rule gives a gradient to. Their gradients could not be found again in a formula taken
    ///         apart. And a delegate whose value is read through a shift is called once for each element, as an evaluation has it.
    ///     </para>
    /// </remarks>
    private sealed class OpenShifts
    {
        /// <summary>A shift by more than this, or a sum of shifts, is one that reaches over the end of any array.</summary>
        private const long Far = 1L << 60;

        /// <summary>How far an expression reads over its ends, per axis.</summary>
        /// <param name="Before">The places at the beginning without a result, for want of what a shift reads there. Negative where that many
        ///     more could be read in front of it: <c>Shift(Shift(x, 1), -1)</c> has lost nothing.</param>
        /// <param name="Behind">The same at the end.</param>
        private sealed record Reach(long[] Before, long[] Behind)
        {
            /// <summary>That of an expression which is there in full.</summary>
            /// <param name="axes">How many axes it has.</param>
            /// <returns>Zeros.</returns>
            public static Reach Nothing(int axes) => new(new long[axes], new long[axes]);

            /// <summary>What is missing of an elementwise expression: whatever is missing of one of its operands.</summary>
            /// <param name="operands">What the operands miss; null for one that is a number.</param>
            /// <param name="axes">How many axes the expression has. Those of an operand are the last ones.</param>
            /// <returns>The largest for each end; null when all operands are numbers.</returns>
            public static Reach Most(Reach[] operands, int axes)
            {
                Reach result = null;
                foreach (var operand in operands)
                {
                    if (operand is null)
                        continue;
                    bool isFirst = result is null;
                    result ??= Nothing(axes);
                    int lead = axes - operand.Before.Length;
                    for (int axis = 0; axis < axes; axis++)
                    {
                        long before = axis < lead ? 0 : operand.Before[axis - lead], behind = axis < lead ? 0 : operand.Behind[axis - lead];
                        result.Before[axis] = isFirst ? before : Math.Max(result.Before[axis], before);
                        result.Behind[axis] = isFirst ? behind : Math.Max(result.Behind[axis], behind);
                    }
                }

                return result;
            }

            /// <summary>The same expression, read through a shift.</summary>
            /// <param name="axis">The axis.</param>
            /// <param name="by">How many places further on it stands.</param>
            /// <returns>A new one.</returns>
            public Reach Shifted(int axis, long by)
            {
                var result = new Reach((long[])Before.Clone(), (long[])Behind.Clone());
                result.Before[axis] = Math.Clamp(Before[axis] + by, -Far, Far);
                result.Behind[axis] = Math.Clamp(Behind[axis] - by, -Far, Far);
                return result;
            }

            /// <summary>The same expression once it is computed. It has its results then and nothing around them.</summary>
            /// <returns>No negative numbers; this object when it has none.</returns>
            public Reach Computed() => Array.TrueForAll(Before, n => n >= 0) && Array.TrueForAll(Behind, n => n >= 0) ? this
                : new Reach(Array.ConvertAll(Before, n => Math.Max(n, 0)), Array.ConvertAll(Behind, n => Math.Max(n, 0)));
        }

        /// <summary>What a reader of a node has to know of it.</summary>
        /// <param name="Full">The shape it would have if nothing were missing.</param>
        /// <param name="Missing">What is missing of it; null for a number.</param>
        /// <param name="WhenRun">What an evaluation misses of it. To that the nodes that stay ones here are formulas like the others. The same
        ///     object where there is none below, or none that matters.</param>
        private readonly record struct Extent(Shape Full, Reach Missing, Reach WhenRun)
        {
            /// <summary>The extent of something that is there in full.</summary>
            /// <param name="shape">Its shape.</param>
            /// <returns>The extent.</returns>
            public static Extent Of(Shape shape)
            {
                var nothing = Reach.Nothing(shape.NDim);
                return new Extent(shape, nothing, nothing);
            }
        }

        /// <summary>The places along an axis at which a node is read.</summary>
        /// <param name="From">The first one, counted along the axis as it is with nothing missing.</param>
        /// <param name="Count">How many there are.</param>
        /// <param name="Length">How long the axis is.</param>
        private readonly record struct Places(long From, long Count, long Length)
        {
            /// <summary>Those of an axis along which the node has one element, and what is computed has more: every place reads that one, and
            ///     neither a shift nor a slice changes it.</summary>
            public static readonly Places Alike = new(0, 1, -1);

            /// <summary>Whether a node that has all its elements is read as it is.</summary>
            public bool AreAll => From == 0 && Count == Length || this == Alike;
        }

        /// <summary>A node at some places: what is written once.</summary>
        /// <param name="node">The node.</param>
        /// <param name="places">Per axis of the node the places at which it is read.</param>
        private readonly struct Part(E node, Places[] places) : IEquatable<Part>
        {
            /// <summary>The node.</summary>
            public E Node { get; } = node;

            /// <summary>Per axis of the node the places at which it is read.</summary>
            public Places[] Places { get; } = places;

            /// <inheritdoc/>
            public bool Equals(Part other) => ReferenceEquals(Node, other.Node) && Places.AsSpan().SequenceEqual(other.Places);

            /// <inheritdoc/>
            public override bool Equals(object other) => other is Part part && Equals(part);

            /// <inheritdoc/>
            public override int GetHashCode()
            {
                int hash = RuntimeHelpers.GetHashCode(Node);
                foreach (var places in Places)
                    hash = HashCode.Combine(hash, places.From, places.Count);
                return hash;
            }
        }

        private readonly Func<E, Shape> _shapeOf;
        private readonly Dictionary<E, Extent> _extents = new(ReferenceEqualityComparer.Instance);   // of the nodes with an open shift
        private readonly Dictionary<E, E> _values = new(ReferenceEqualityComparer.Instance);         // of those among them that stay nodes
        private readonly Dictionary<Part, E> _parts = new();                                         // of the others, and slices of arrays

        /// <summary>The nodes that stay nodes though they compute element by element and have no rules of their own.</summary>
        private readonly HashSet<E> _kept = new(ReferenceEqualityComparer.Instance);
        private readonly HashSet<E> _searched = new(ReferenceEqualityComparer.Instance), _searchedShifted = new(ReferenceEqualityComparer.Instance);
        private bool _isOfARule;

        /// <summary>Starts with nothing written.</summary>
        /// <param name="shapeOf">The shape of an expression without open shifts.</param>
        public OpenShifts(Func<E, Shape> shapeOf) => _shapeOf = shapeOf;

        /// <summary>Keeps a node from being taken apart. Must be said before the first expression that reads it is written.</summary>
        /// <param name="node">A requested intermediate.</param>
        public void Keep(E node) => _kept.Add(node);

        /// <summary>An expression without its open shifts.</summary>
        /// <param name="expression">The expression.</param>
        /// <param name="isOfARule">Whether a reverse rule has returned it. The gradient in it is an array as long as the rule's node is when it is
        ///     computed, and to the caller so is that node: <c>g * y</c> multiplies the two element by element. An evaluation would refuse
        ///     that, for it shortens what stands beside the shifts of <c>y</c>, and <c>g</c> is short already.</param>
        /// <returns>One with the same value; <paramref name="expression"/> itself when it has no such shift. Asked again for a node, or for an
        ///     expression that reads it, it gives the same new node.</returns>
        /// <exception cref="NotSupportedException">A node that stays one is shifted back to places it has lost to a shift of its own, or repeated
        ///     along an axis along which it has lost its only element.</exception>
        /// <exception cref="AxisError">A shift's operand does not have its axis.</exception>
        /// <exception cref="IncorrectShapeException">The operands around a shift do not broadcast.</exception>
        /// <exception cref="InvalidOperationException">A class of the caller's is among its own operands.</exception>
        public E Without(E expression, bool isOfARule = false)
        {
            _isOfARule = isOfARule;
            FindWhatStays(expression);
            Learn(expression);
            return ValueOf(expression);
        }

        /// <summary>Whether a node takes its operands whole, so that a shift in one of them ends there.</summary>
        /// <param name="node">The node.</param>
        /// <returns>True for a reduction and a function over whole arrays.</returns>
        private static bool IsWhole(E node) => node is ReduceNode or WeightedAverageNode or ArrayFunctionNode;

        /// <summary>Whether a node stays one, so that what reads it slices its value.</summary>
        /// <param name="node">The node.</param>
        /// <returns>True for a statement of its own and for the kinds the class's remarks name.</returns>
        private bool StaysOne(E node) => IsWhole(node) || _kept.Contains(node) || Derivatives.TryGetValue(node, out _);

        /// <summary>Finds the nodes that rules give a gradient to, and the delegates whose values are read through a shift. Either can be read
        ///     from elsewhere first, so all of them are known before anything is written.</summary>
        /// <param name="root">The expression.</param>
        private void FindWhatStays(E root)
        {
            var pending = new Stack<(E Node, bool IsShifted)>();
            pending.Push((root, false));
            while (pending.TryPop(out var next))
            {
                var (node, isShifted) = next;
                bool isOpen = node.Holds(NDExprContent.Shift);
                // What holds no open shift stays as it is, its rules and their inputs included. Below one it may have to be sliced.
                if (!isOpen && !(isShifted && node.Holds(NDExprContent.Call)) || !(isShifted ? _searchedShifted : _searched).Add(node))
                    continue;
                if (node is CallNode && isShifted && !isOpen)
                {
                    _kept.Add(node);   // (over shifted operands it is shortened with them, and called for each distance at which it is read)
                    continue;
                }

                if (isOpen && Derivatives.TryGetValue(node, out var rules))
                    foreach (var rule in rules)
                        if (!rule.Input.IsLeaf)
                            _kept.Add(rule.Input);
                for (int i = 0; i < node.OperandCount; i++)
                    pending.Push((node.OperandAt(i), !IsWhole(node) && (isShifted || node is ShiftNode)));
            }
        }

        // Up: what is missing

        /// <summary>Learns the extent of each node with an open shift, and writes those that stay nodes.</summary>
        /// <param name="root">The expression.</param>
        /// <exception cref="Exception">See <see cref="Without"/>.</exception>
        private void Learn(E root)
        {
            // The parts before the whole. A graph can be deeper than the call stack, and its operands are the caller's to compute (a class of
            // the caller's may override them), so this neither calls itself nor starts over on another thread.
            var pending = new Stack<(E Node, bool HasItsParts)>();
            var entered = new HashSet<E>(ReferenceEqualityComparer.Instance);
            pending.Push((root, false));
            while (pending.TryPop(out var next))
            {
                var node = next.Node;
                if (next.HasItsParts)
                {
                    _extents[node] = StaysOne(node) || !TryExtentOver(node, out var extent) ? Write(node) : extent;
                    continue;
                }

                // One that has become a rule's input since it was learned is written now.
                bool isDone = _extents.ContainsKey(node) && (_values.ContainsKey(node) || !StaysOne(node));
                if (!node.Holds(NDExprContent.Shift) || isDone || !entered.Add(node))
                    continue;
                pending.Push((node, true));
                for (int i = 0; i < node.OperandCount; i++)
                    pending.Push((node.OperandAt(i), false));
            }
        }

        /// <summary>The extent of a node that has been learned or has nothing to learn.</summary>
        /// <param name="node">The node.</param>
        /// <returns>The extent.</returns>
        /// <exception cref="InvalidOperationException">The node is among its own operands.</exception>
        private Extent ExtentOf(E node)
        {
            if (_extents.TryGetValue(node, out var known))
                return known;
            if (node.Holds(NDExprContent.Shift))
                throw new InvalidOperationException("An expression cannot contain an operand cycle.");
            // A number is the same at every place, those behind an end included.
            return node.IsOfNumbers ? new Extent(Shape.NewScalar(), null, null) : Extent.Of(_shapeOf(node));
        }

        /// <summary>The extent of a shift, or of a node that computes element by element, from those of its operands.</summary>
        /// <param name="node">The node.</param>
        /// <param name="extent">Receives it.</param>
        /// <returns>False in what a reverse rule has returned (<see cref="Without"/>), where the operands fit together only as they are when each
        ///     of them is computed.</returns>
        /// <exception cref="AxisError">See <see cref="Without"/>.</exception>
        /// <exception cref="IncorrectShapeException">See <see cref="Without"/>.</exception>
        private bool TryExtentOver(E node, out Extent extent)
        {
            if (node is ShiftNode shift)
            {
                var (full, missing, whenRun) = ExtentOf(shift.Child);
                int axis = Shape.check_and_adjust_axis(full.NDim, shift.Axis);   // (which a number does not have)
                long by = Math.Clamp(shift.By, -Far, Far);
                var moved = missing.Shifted(axis, by);
                extent = new Extent(full, moved, ReferenceEquals(missing, whenRun) ? moved : whenRun.Shifted(axis, by));
                return true;
            }

            var operands = new Extent[node.OperandCount];
            for (int i = 0; i < operands.Length; i++)
                operands[i] = ExtentOf(node.OperandAt(i));
            if (TryTogether(operands, out extent))
                return true;
            return _isOfARule ? false : throw DefaultEngine.OperandsDoNotBroadcast(Array.ConvertAll(operands, operand => operand.Full));
        }

        /// <summary>The extent of an elementwise expression over some operands.</summary>
        /// <param name="operands">The operands' extents.</param>
        /// <param name="extent">Receives it.</param>
        /// <returns>False when the operands do not broadcast.</returns>
        private static bool TryTogether(Extent[] operands, out Extent extent)
        {
            if (!DefaultEngine.TryBroadcast(Array.ConvertAll(operands, operand => operand.Full), out var full))
            {
                extent = default;
                return false;
            }

            var missing = Reach.Most(Array.ConvertAll(operands, operand => operand.Missing), full.NDim);
            bool isTheSame = Array.TrueForAll(operands, operand => ReferenceEquals(operand.Missing, operand.WhenRun));
            extent = new Extent(full, missing, isTheSame ? missing : Reach.Most(Array.ConvertAll(operands, operand => operand.WhenRun), full.NDim));
            return true;
        }

        // Down: what is read

        /// <summary>Writes a node that stays one. Its operands are learned.</summary>
        /// <param name="node">The node, one with an open shift.</param>
        /// <returns>What its readers find.</returns>
        /// <exception cref="Exception">See <see cref="Without"/>.</exception>
        private Extent Write(E node)
        {
            Derivatives.TryGetValue(node, out var rules);
            Extent extent;
            E value;
            if (node.HasDefinition)
            {
                // A class of the caller's and a node of NDExpr.CustomGradient compute nothing themselves: the rules go to the new value.
                extent = ExtentOf(node.Definition);
                value = new RuledNode(ValueOf(node.Definition), Over(rules));
            }
            else
            {
                if (IsWhole(node) || !TryExtentOver(node, out extent))
                {
                    value = OverValues(node);
                    extent = Extent.Of(_shapeOf(value));
                }
                else
                    value = At(new Part(node, Left(extent)), isWritten: true);

                if (rules is not null)
                    Derivatives.Add(value, Over(rules));   // it was built just now, so nobody else has it
                else if (node is ShiftNode)
                    // Nothing was built: this is what the shift reads, and others may read that as well.
                    value = new RuledNode(value, [new GradientRule(value, static (g, _) => g, TakesAnyShape: true)]);
            }

            _kept.Add(node);
            _values[node] = value;
            return extent with { Missing = extent.Missing.Computed() };

            // A rule is still called with the node the caller knows. The reverse pass writes what it returns as it writes everything.
            GradientRule[] Over(GradientRule[] own) => Array.ConvertAll(own, rule => rule with { Input = ValueOf(rule.Input), Contribution = (g, _) => rule.Contribution(g, node) });
        }

        /// <summary>A node as an expression of its own: computed at the places at which it has a result.</summary>
        /// <param name="node">The node, learned.</param>
        /// <returns>An expression without open shifts.</returns>
        /// <exception cref="NotSupportedException">See <see cref="Without"/>.</exception>
        private E ValueOf(E node)
            => !node.Holds(NDExprContent.Shift) ? node : _values.TryGetValue(node, out var value) ? value : At(new Part(node, Left(ExtentOf(node))));

        /// <summary>A node over the values of its operands: one that takes them whole, or one whose operands fit together only then.</summary>
        /// <param name="node">The node.</param>
        /// <returns>The new node.</returns>
        /// <exception cref="NotSupportedException">See <see cref="Without"/>.</exception>
        /// <exception cref="IncorrectShapeException">See <see cref="Without"/>.</exception>
        private E OverValues(E node)
        {
            if (node is not ArrayFunctionNode function)
                return Rebuilt(node, ValueOf);

            // The operands of a scan are read side by side, element by element, and shortened together. Those of any other function are not.
            int count = function.OperandCount;
            var values = new E[count];
            var together = new List<int>();
            for (int i = 0; i < count; i++)
                if (function.Function.ReadsTogether(i, count))
                    together.Add(i);
                else
                    values[i] = ValueOf(function.OperandAt(i));
            if (together.Count > 0)
            {
                var extents = together.ConvertAll(i => ExtentOf(function.OperandAt(i))).ToArray();
                if (!TryTogether(extents, out var extent))
                    throw DefaultEngine.OperandsDoNotBroadcast(Array.ConvertAll(extents, operand => operand.Full));
                var reader = new Part(node, extent.Missing is null ? Array.Empty<Places>() : Left(extent));
                foreach (int i in together)
                    values[i] = At(OperandOf(reader, function.OperandAt(i)));
            }

            return function.Over(values);
        }

        /// <summary>The places at which an expression has a result.</summary>
        /// <param name="extent">Its extent.</param>
        /// <returns>The places, per axis.</returns>
        /// <exception cref="NotSupportedException">An evaluation has one at others. In <c>Shift(Shift(x, 1), -1)</c> nothing is lost, for an
        ///     evaluation adds the two up before it reads <c>x</c>. With the inner one computed by itself its first place is gone, and the
        ///     gradient would be that of a shorter expression than the one that is evaluated.</exception>
        private static Places[] Left(Extent extent)
        {
            var (full, missing, whenRun) = extent;
            var places = new Places[full.NDim];
            for (int axis = 0; axis < places.Length; axis++)
            {
                // Everything exists from the largest shift on, and as far from the end as the smallest one reaches back.
                long length = full.dimensions[axis], before = Math.Max(missing.Before[axis], 0), behind = Math.Max(missing.Behind[axis], 0);
                if (before != Math.Max(whenRun.Before[axis], 0) || behind != Math.Max(whenRun.Behind[axis], 0))
                    throw new NotSupportedException("A gradient is wanted at a node of the expression, or a reverse rule stands there, that a shift without a fill has shortened and that another shift reads at a place it has lost. Give the shifts a fill.");
                long count = Math.Max(0, length - before - behind);
                places[axis] = new Places(count == 0 ? 0 : before, count, length);
            }

            return places;
        }

        /// <summary>Writes a node for the places at which it is read, with everything below it that this needs.</summary>
        /// <param name="wanted">The node and the places.</param>
        /// <param name="isWritten">Whether the node is one that stays a node and is being written: it is not looked up then, and neither
        ///     remembered.</param>
        /// <returns>The expression: one element for each of the places.</returns>
        private E At(Part wanted, bool isWritten = false)
        {
            // On a stack of its own, for the reasons that Learn has.
            var pending = new Stack<(Part Part, bool HasItsParts)>();
            pending.Push((wanted, false));
            while (pending.TryPop(out var next))
            {
                var part = next.Part;
                bool isItself = isWritten && pending.Count == 0;   // it lies below everything else
                if (!isItself && _parts.ContainsKey(part))
                    continue;
                if (next.HasItsParts)
                {
                    var written = part.Node is ShiftNode shift ? _parts[OperandOf(part, shift.Child)] : Rebuilt(part.Node, operand => _parts[OperandOf(part, operand)]);
                    if (isItself)
                        return written;
                    _parts.Add(part, written);
                }
                else if (!isItself && IsAtHand(part) is { } there)
                    _parts.Add(part, there);
                else
                {
                    pending.Push((part, true));
                    for (int i = 0; i < part.Node.OperandCount; i++)
                        pending.Push((OperandOf(part, part.Node.OperandAt(i)), false));
                }
            }

            return _parts[wanted];
        }

        /// <summary>A node at some places when nothing below it has to be written for that.</summary>
        /// <param name="part">The node and the places.</param>
        /// <returns>The node itself when all of it is read, and a slice of an array, computed or not; null for a formula that the slices have to go
        ///     into.</returns>
        /// <exception cref="NotSupportedException">It is one that stays a node, and has lost the only element it has along an axis. An evaluation
        ///     repeats that element beside a longer operand, and the shift along that axis does nothing to it.</exception>
        private E IsAtHand(Part part)
        {
            var node = part.Node;
            if (!node.Holds(NDExprContent.Shift) && Array.TrueForAll(part.Places, places => places.AreAll))
                return node;
            if (!node.IsLeaf && !StaysOne(node))
                return null;

            var value = ValueOf(node);
            var missing = ExtentOf(node).Missing;
            for (int axis = 0; axis < part.Places.Length; axis++)
            {
                var (from, count, length) = part.Places[axis];
                long before = missing.Before[axis], behind = missing.Behind[axis];
                if (part.Places[axis] == Places.Alike)
                {
                    if (before != 0 || behind != 0)
                        throw new NotSupportedException("A gradient is wanted at a node of the expression, or a reverse rule stands there, that has one element along an axis, is shifted along it without a fill, and is repeated along it by what stands beside it. By itself the node has lost that element, and there is nothing to repeat. Give the shift a fill.");
                    continue;
                }

                // Its elements are counted from the first one it has. One that is as short as the rest already is read whole.
                if (count == Math.Max(0, length - before - behind))
                    continue;
                from = count == 0 ? 0 : from - before;
                value = Slice(value, axis, from, from + count);
            }

            return value;
        }

        /// <summary>An operand at the places at which its reader reads it.</summary>
        /// <param name="reader">The reader, and the places at which it is read itself.</param>
        /// <param name="operand">The operand.</param>
        /// <returns>The operand, and the places along its own axes, which a shift moves.</returns>
        private Part OperandOf(Part reader, E operand)
        {
            var dims = ExtentOf(operand).Full.dimensions;
            var places = new Places[dims.Length];
            for (int axis = 0; axis < places.Length; axis++)
            {
                var read = reader.Places[reader.Places.Length - places.Length + axis];
                places[axis] = dims[axis] == read.Length ? read : Places.Alike;
            }

            if (reader.Node is ShiftNode shift)
            {
                ref var moved = ref places[Shape.check_and_adjust_axis(places.Length, shift.Axis)];
                if (moved != Places.Alike && moved.Count > 0)
                    moved = moved with { From = moved.From - Math.Clamp(shift.By, -Far, Far) };
            }

            return new Part(operand, places);
        }

        /// <summary>A node over other operands.</summary>
        /// <param name="node">The node.</param>
        /// <param name="instead">What takes the place of an operand.</param>
        /// <returns>The new node; <paramref name="node"/> when no operand has changed.</returns>
        private static E Rebuilt(E node, Func<E, E> instead) => NDExprStack.WithRoom(() => node.BindNode(new NDExprBindContext
        {
            KeepsLeaves = true,
            NodeInstead = instead,
            LeafRewrite = leaf => leaf is ConstNode ? null : instead(leaf),
        }));
    }
}
