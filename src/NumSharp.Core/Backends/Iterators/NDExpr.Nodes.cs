using System;
using System.Runtime.CompilerServices;
using System.Threading;

// =============================================================================
// NDExpr.Nodes.cs — a node is ONE value, however many nodes read it
// =============================================================================
//
// `var t = a * b; np.evaluate(t + t * c)` holds one multiply node with two readers, as the statements it stands for
// (t = a * b; t + t * c) hold one array. An expression is therefore a graph, not a tree of copies. Until 2026-12-22 every
// pass followed each reader's own edge, so a shared node was hashed, bound, typed and emitted once per PATH from the root:
//   • the recurrence t = 0.5 * t * t + x doubled its kernel at every step, and 25 nodes overflowed the stack and ended the
//     process; three layers of NDExpr.Gelu did the same, because 21 of the library's factories read an argument twice;
//   • some 40 levels of t = t + t (41 nodes) never finished hashing;
//   • a delegate node with two readers was called twice per element, so v - v was not 0, and NanSum of a delegate tested
//     one value and added another.
//
// The rule every pass follows now: ENTER A NODE ONCE. Each keeps a map of the nodes it has met (NDExprNodeMap) and gives a
// node's second reader what it made for the first. Nodes stay immutable: nothing on a node says that it is shared, because
// that is a fact about one expression, and the same node may be read once in one and twice in another, on two threads at a
// time. What a node does carry is a serial number no other node has, so that "have I met this one?" costs a comparison or,
// in the hash walk, which runs on every call that builds its tree anew, a bit (NDExprOperandScratch.Enters).
//
// What else is here for the passes: what an expression holds (Holds: arrays, positional leaves, a reduction, a delegate, a
// text function), collected as it is built, so that asking costs no walk; and a node's operands by position, for the passes
// that do not care what kind of node it is. Where a kernel computes a shared node is NDExprSharedNodes' business
// (NDExpr.SharedNodes.cs).
//
// A LITERAL is never shared. `k` written at two places is two Python scalars, each typed by the array IT meets (0.7 beside
// a float64 array and beside a float32 one are two numbers), so binding gives a literal's second reader a copy of its own.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>What an expression holds anywhere below or at a node, known from the moment the node is built.</summary>
    /// <remarks>Ten bits at most: a node keeps them beside its serial number (<see cref="NDExpr.Serial"/>).</remarks>
    [Flags]
    internal enum NDExprContent : ushort
    {
        /// <summary>Only literals and operations on them.</summary>
        Nothing = 0,

        /// <summary>An embedded array (<see cref="ArrayNode"/>): the expression is evaluated over its own arrays.</summary>
        Array = 1 << 0,

        /// <summary>A positional leaf (<see cref="InputNode"/>): the expression needs an operand list. Every leaf of a bound
        ///     expression is one.</summary>
        Input = 1 << 1,

        /// <summary>A reduction or a weighted average, legal at the root of a statement only.</summary>
        Reduction = 1 << 2,

        /// <summary>
        ///     A delegate (<see cref="CallNode"/>): evaluating the expression runs the caller's own code for each element. NumPy
        ///     evaluates each statement once, so no route may evaluate such an expression twice: a random source or a counter
        ///     would give the second pass other values.
        /// </summary>
        Call = 1 << 3,

        /// <summary>A node only a text plan runs (a numpy.strings function, a cast to a text dtype): the program needs one even
        ///     when no input is text, since such a node has no kernel.</summary>
        TextFunction = 1 << 4,

        /// <summary>A node that other nodes compute, which it takes the dtypes to choose (<see cref="SelectNode"/>,
        ///     <see cref="FunctionNode"/>): a compile expands it first.</summary>
        Expands = 1 << 5,

        /// <summary>A delegate that is called through an object, itself or the one it is bound to: the evaluation has to bring it
        ///     (NDExpr.Callees.cs).</summary>
        Callee = 1 << 6,

        /// <summary>An embedded matrix or chararray: the result may have its class (NDExpr.Subclass.cs).</summary>
        Subclass = 1 << 7,

        /// <summary>A function that needs its operands whole (<see cref="ArrayFunctionNode"/>): the program runs it as a statement
        ///     before the kernel.</summary>
        ArrayFunction = 1 << 8,

        /// <summary>A consumer-defined expression that expands before compilation.</summary>
        Extension = 1 << 9,

        /// <summary>A shift without a fill (<see cref="ShiftNode"/>): it shortens the elementwise expression around it, so no node of
        ///     that expression has a shape of its own.</summary>
        Shift = 1 << 10,
    }

    /// <summary>
    ///     A map from node to <typeparamref name="T"/> by reference: what a pass made of each node it has met.
    /// </summary>
    /// <typeparam name="T">What the pass remembers about a node.</typeparam>
    /// <remarks>
    ///     Open addressing over the nodes' serial numbers (<see cref="NDExpr.Serial"/>). A tree built by one thread has
    ///     consecutive ones, so its nodes fall into slots of their own and a lookup is one comparison, where a dictionary would
    ///     have to ask the runtime for each new object's hash code. Not safe to use from several threads. A map kept between
    ///     calls must be cleared after each, or it keeps the last expression and the caller's arrays in it alive.
    /// </remarks>
    internal sealed class NDExprNodeMap<T>
    {
        /// <summary>The slots a map starts with, and shrinks back to when a large expression has used it: every clearing costs
        ///     time in proportion to them.</summary>
        private const int InitialSlots = 32;

        /// <summary>One slot. A struct, so that storing a node needs no check of the array's element type.</summary>
        private struct Slot
        {
            /// <summary>The node, or null in a free slot.</summary>
            internal NDExpr Node;

            /// <summary>What the pass remembers about it.</summary>
            internal T Value;
        }

        private Slot[] _slots = new Slot[InitialSlots];
        private int _count;

        /// <summary>The number of nodes in the map.</summary>
        internal int Count => _count;

        /// <summary>Looks a node up.</summary>
        /// <param name="node">The node, compared by reference; not a leaf (leaves have no serial number).</param>
        /// <param name="value">Receives what was stored for it, or <c>default</c>.</param>
        /// <returns>True when the node is in the map.</returns>
        internal bool TryGet(NDExpr node, out T value)
        {
            ref Slot slot = ref SlotOf(node);
            value = slot.Value;   // default in a free slot
            return slot.Node is not null;
        }

        /// <summary>
        ///     Adds a node unless the map has it: one lookup for a pass that asks "is this my first visit?" of every node.
        /// </summary>
        /// <param name="node">The node; not a leaf.</param>
        /// <param name="value">What to remember about it when it is new.</param>
        /// <param name="known">Receives what was stored for it when it is not, else <paramref name="value"/>.</param>
        /// <returns>True when the node was added.</returns>
        internal bool TryAdd(NDExpr node, T value, out T known)
        {
            ref Slot slot = ref SlotOf(node);
            if (slot.Node is not null)
            {
                known = slot.Value;
                return false;
            }

            known = value;
            slot.Node = node;
            slot.Value = value;
            // Half full at most: the probe of a missing node ends at a free slot, and short runs keep it one or two steps.
            if (++_count * 2 > _slots.Length)
                Grow();
            return true;
        }

        /// <summary>Stores a value for a node, replacing the one it had.</summary>
        /// <param name="node">The node; not a leaf.</param>
        /// <param name="value">What to remember about it.</param>
        internal void Set(NDExpr node, T value)
        {
            if (!TryAdd(node, value, out _))
                SlotOf(node).Value = value;
        }

        /// <summary>Forgets every node, dropping the references to them.</summary>
        internal void Clear()
        {
            if (_count == 0)
                return;
            _count = 0;
            // After a large expression the small ones that follow would clear its thousands of slots every time.
            if (_slots.Length > InitialSlots * 4)
                _slots = new Slot[InitialSlots];
            else
                Array.Clear(_slots, 0, _slots.Length);
        }

        /// <summary>The slot that holds a node, or the free one it would go into.</summary>
        /// <param name="node">The node.</param>
        /// <returns>The slot.</returns>
        private ref Slot SlotOf(NDExpr node)
        {
            var slots = _slots;
            int last = slots.Length - 1;
            int at = (int)node.Serial & last;
            while (slots[at].Node is { } there && !ReferenceEquals(there, node))
                at = (at + 1) & last;
            return ref slots[at];
        }

        /// <summary>Doubles the slots.</summary>
        private void Grow()
        {
            var full = _slots;
            _slots = new Slot[full.Length * 2];
            foreach (var slot in full)
                if (slot.Node is not null)
                    SlotOf(slot.Node) = slot;
        }
    }

    public abstract partial class NDExpr
    {
        // One word per node: the serial number above twelve bits of facts, NDExprContent and the leaf mark.
        private const int SerialShift = 12;
        private const ulong ContentMask = 0x7FF;
        private const ulong LeafMark = 0x800;

        /// <summary>The number of blocks of serial numbers handed to threads so far.</summary>
        private static long s_serialBlocks;

        /// <summary>The word of this thread's last serial number, its facts zero; 0 before the thread's first node.</summary>
        [ThreadStatic] private static ulong t_lastSerial;

        private ulong _word;

        /// <summary>Numbers a node that computes something.</summary>
        private protected NDExpr()
        {
            // Threads take their numbers from blocks of 2^20 (the word's middle 20 bits), so that building trees on many threads
            // never meets on one counter. A thread without a block, or at the end of one, gets the next.
            ulong word = t_lastSerial + (1UL << SerialShift);
            if (word <= uint.MaxValue || (uint)word == 0)
                word = (ulong)Interlocked.Increment(ref s_serialBlocks) << 32 | 1UL << SerialShift;
            t_lastSerial = word;
            _word = word;
        }

        /// <summary>Makes a leaf: a node without a serial number (<see cref="IsLeaf"/>).</summary>
        /// <param name="holds">What the leaf is.</param>
        private protected NDExpr(NDExprContent holds) => _word = LeafMark | (ulong)holds;

        /// <summary>
        ///     The node's own number: no other node of the process has it, so a pass may recognize a node by it, and the nodes
        ///     one thread builds one after the other have consecutive ones. 0 for every leaf.
        /// </summary>
        internal ulong Serial => _word >> SerialShift;

        /// <summary>
        ///     Whether this node is a leaf: an array, a positional input or a literal. Leaves have no identity: a kernel reads
        ///     them from a local or as a constant wherever they are written, so nothing is gained or lost by treating two
        ///     readers of one leaf as two leaves.
        /// </summary>
        public bool IsLeaf => (_word & LeafMark) != 0;

        /// <summary>Whether this node's expression holds something, itself included.</summary>
        /// <param name="what">What to look for; any one of several is enough.</param>
        /// <returns>True when it does. No walk: the answer was collected as the expression was built.</returns>
        internal bool Holds(NDExprContent what) => (_word & (ulong)what) != 0;

        /// <summary>
        ///     Whether the expression is made of numbers alone: a literal, or operations on literals. Unless one of them is a cast, it has no
        ///     dtype of its own: it adapts to what it meets, and as an array by itself it would be a float64 or an int64.
        /// </summary>
        internal bool IsOfNumbers => !Holds(NDExprContent.Array | NDExprContent.Input | NDExprContent.Reduction | NDExprContent.ArrayFunction | NDExprContent.Call);

        /// <summary>The number of nodes this one reads.</summary>
        public virtual int OperandCount => Holds(NDExprContent.Extension) ? 1 : 0;

        /// <summary>One of the nodes this one reads, in the order every pass visits them (NumPy's evaluation order, which also
        ///     numbers the arrays).</summary>
        /// <param name="index">The position, below <see cref="OperandCount"/>.</param>
        /// <returns>The operand, never null: an argument left out (a search's <c>end</c>) is not counted.</returns>
        /// <exception cref="ArgumentOutOfRangeException"><paramref name="index"/> is not a position of this node.</exception>
        public virtual NDExpr OperandAt(int index)
            => index == 0 && Holds(NDExprContent.Extension) ? Definition
                : throw new ArgumentOutOfRangeException(nameof(index));

        /// <summary>
        ///     The error of NumPy's function for this node when its operands do not broadcast.
        /// </summary>
        /// <param name="operands">The operands' shapes, <c>()</c> for a number.</param>
        /// <param name="program">The program the node belongs to, for its dtypes.</param>
        /// <returns>The exception, or null for the ufuncs' text over <paramref name="operands"/>: nearly every node.</returns>
        internal virtual IncorrectShapeException Misfit(Shape[] operands, NDExprProgram program) => null;

        /// <summary>
        ///     The shape of the result of NumPy's function for this node.
        /// </summary>
        /// <param name="operands">The operands' shapes, <c>()</c> for a number.</param>
        /// <param name="result">Receives it.</param>
        /// <returns>False when the function does not take operands of these shapes together: nearly every one broadcasts
        ///     them.</returns>
        internal virtual bool TryShapeOver(Shape[] operands, out Shape result) => DefaultEngine.TryBroadcast(operands, out result);

        /// <summary>
        ///     Whether the result of NumPy's function for this node has the class of an operand that is a matrix or a chararray.
        ///     Ufuncs, <c>np.clip</c>, <c>np.vectorize</c> and <c>astype</c> keep it; <c>np.where</c> and <c>np.select</c> make a
        ///     plain array.
        /// </summary>
        /// <param name="operands">The operands of a positional expression, or null: for the one function whose answer depends on a
        ///     dtype (np.iscomplex).</param>
        /// <returns>True when it has.</returns>
        internal virtual bool KeepsSubclass(NDArray[] operands) => true;

        /// <summary>
        ///     Whether this node was written as an operator, <c>a * b</c>, and not as its function, <c>np.multiply(a, b)</c>. Over plain
        ///     arrays the two are one computation, with one program. A class of arrays may have an operator of its own, as a matrix has
        ///     the matrix product, and np.evaluate calls that one (np.evaluate.Subclass.cs).
        /// </summary>
        internal virtual bool IsOperator => false;

        /// <summary>
        ///     Takes <paramref name="operand"/> as an operand of the node being built, collecting what it holds. Every
        ///     constructor takes its operands through this: a node read around it would hide a delegate or a reduction from the
        ///     checks that ask for them.
        /// </summary>
        /// <param name="operand">The node to read.</param>
        /// <param name="name">The constructor's parameter name, for the exception.</param>
        /// <returns><paramref name="operand"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="operand"/> is null.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private protected NDExpr Reads(NDExpr operand, string name)
        {
            if (operand is null)
                throw new ArgumentNullException(name);
            _word |= operand._word & ContentMask;
            return operand;
        }

        /// <summary>Records what this node itself is, from its constructor.</summary>
        /// <param name="own">The node's own part of <see cref="Holds"/>.</param>
        private protected void Is(NDExprContent own) => _word |= (ulong)own;

        /// <summary>
        ///     The first embedded array of the expression in evaluation order, or null for one built over positional inputs or
        ///     literals alone. np.evaluate dispatches on its engine, so it is asked on every call: the search follows one path
        ///     and enters no part of the expression that holds no array.
        /// </summary>
        /// <returns>The array, still the caller's.</returns>
        internal NDArray FirstArray()
        {
            var node = this;
            while (node.Holds(NDExprContent.Array))
            {
                if (node is ArrayNode leaf)
                    return leaf.Array;
                // (Not through OperandAt, which a class of the caller's may override.)
                if (node.HasDefinition)
                {
                    node = node.Definition;
                    continue;
                }

                int i = 0;
                while (!node.OperandAt(i).Holds(NDExprContent.Array))
                    i++;
                node = node.OperandAt(i);
            }

            return null;
        }

        /// <summary>Whether this expression contains a reduction, including at its root.</summary>
        public bool ContainsReduce => Holds(NDExprContent.Reduction);

        /// <summary>Whether every node of this expression passes a test, each node asked once.</summary>
        /// <param name="test">The test; it must not depend on the order of the nodes.</param>
        /// <returns>False at the first node that fails.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal bool EveryNode(Func<NDExpr, bool> test)
        {
            var met = new NDExprNodeMap<bool>();
            return Visit(this);

            bool Visit(NDExpr node)
            {
                NDExprStack.Descend();
                if (!node.IsLeaf && !met.TryAdd(node, true, out _))
                    return true;   // tested when its first reader was visited
                if (!test(node))
                    return false;
                for (int i = 0; i < node.OperandCount; i++)
                    if (!Visit(node.OperandAt(i)))
                        return false;
                return true;
            }
        }
    }

    public sealed partial class ConstNode
    {
        /// <summary>
        ///     A copy for another reader. A Python scalar has no dtype of its own, it adopts the one it meets; one node in the
        ///     hands of two readers was typed by whichever asked last, so <c>d * k + f * k</c> over float64 <c>d</c> and float32
        ///     <c>f</c> multiplied <c>d</c> by the float32 value of <c>k</c>.
        /// </summary>
        /// <returns>A literal of the same kind and value.</returns>
        internal ConstNode Copy() => (ConstNode)MemberwiseClone();
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 2;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index switch { 0 => _left, 1 => _right, _ => base.OperandAt(index) };
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 1;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index == 0 ? _child : base.OperandAt(index);
    }

    public sealed partial class CastNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 1;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index == 0 ? _child : base.OperandAt(index);
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        /// <remarks><c>ndarray.round</c> is the <c>rint</c> ufunc without decimals; with them it computes a plain array.</remarks>
        internal override bool KeepsSubclass(NDArray[] operands) => _decimals == 0;

        /// <inheritdoc/>
        public override int OperandCount => 1;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index == 0 ? _child : base.OperandAt(index);
    }

    public sealed partial class ComparisonNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 2;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index switch { 0 => _left, 1 => _right, _ => base.OperandAt(index) };
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 2;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index switch { 0 => _left, 1 => _right, _ => base.OperandAt(index) };
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 2;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index switch { 0 => _left, 1 => _right, _ => base.OperandAt(index) };
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 3;

        /// <inheritdoc/>
        /// <remarks>The condition, then the two branches (<see cref="NDExprSharedNodes"/> relies on positions 1 and 2 being the
        ///     operands the scalar kernel computes for the chosen elements only).</remarks>
        public override NDExpr OperandAt(int index)
            => index switch { 0 => _cond, 1 => _a, 2 => _b, _ => base.OperandAt(index) };

        /// <inheritdoc/>
        internal override bool KeepsSubclass(NDArray[] operands) => false;
    }

    public sealed partial class CallNode
    {
        /// <inheritdoc/>
        public override int OperandCount => _args.Length;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index)
            => (uint)index < (uint)_args.Length ? _args[index] : base.OperandAt(index);
    }

    public sealed partial class ReduceNode
    {
        /// <inheritdoc/>
        public override int OperandCount
            => 1 + (_args.Initial is null ? 0 : 1) + (_args.Where is null ? 0 : 1) + (_args.Mean is null ? 0 : 1);

        /// <inheritdoc/>
        /// <remarks>The reduced expression, then the arguments that are expressions: initial, where, mean.</remarks>
        public override NDExpr OperandAt(int index)
        {
            if (index == 0)
                return _child;
            int at = index;
            if (_args.Initial is not null && --at == 0)
                return _args.Initial;
            if (_args.Where is not null && --at == 0)
                return _args.Where;
            if (_args.Mean is not null && --at == 0)
                return _args.Mean;
            return base.OperandAt(index);
        }

        /// <inheritdoc/>
        /// <remarks>A mask has to go into what is reduced, and a given mean beside it. What the function says about that it says
        ///     itself, when it runs.</remarks>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = default;
            int at = _args.Initial is null ? 1 : 2;
            if (_args.Where is not null && !(DefaultEngine.TryBroadcast(new[] { operands[0], operands[at++] }, out var joint) && joint.dimensions.AsSpan().SequenceEqual(operands[0].dimensions)))
                return false;
            if (_args.Mean is not null && !DefaultEngine.TryBroadcast(new[] { operands[0], operands[at] }, out _))
                return false;
            return NDExprReduceArguments.TryReduce(operands[0], _args.Axis, _args.Keepdims, out result);
        }
    }

    public sealed partial class WeightedAverageNode
    {
        /// <inheritdoc/>
        public override int OperandCount => 2;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index switch { 0 => _values, 1 => _weights, _ => base.OperandAt(index) };

        /// <inheritdoc/>
        /// <remarks>The weights only stand along the axis of the values.</remarks>
        internal override bool TryShapeOver(Shape[] operands, out Shape result) => NDExprReduceArguments.TryReduce(operands[0], _axis, _keepdims, out result);
    }

    public sealed partial class StringsNode
    {
        /// <inheritdoc/>
        public override int OperandCount
            => 1 + (_sub is null ? 0 : 1) + (_start is null ? 0 : 1) + (_end is null ? 0 : 1);

        /// <inheritdoc/>
        /// <remarks>The strings, then the arguments given: the substring, start, end.</remarks>
        public override NDExpr OperandAt(int index)
        {
            if (index == 0)
                return _a;
            int at = index;
            if (_sub is not null && --at == 0)
                return _sub;
            if (_start is not null && --at == 0)
                return _start;
            if (_end is not null && --at == 0)
                return _end;
            return base.OperandAt(index);
        }
    }
}
