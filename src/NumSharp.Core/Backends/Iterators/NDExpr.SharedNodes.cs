using System;
using System.Collections.Generic;
using System.Reflection.Emit;

// =============================================================================
// NDExpr.SharedNodes.cs — a node that several others read is computed once per element
// =============================================================================
//
// Every pass over an expression enters a node once (NDExpr.Nodes.cs). Here is what the compiler does about the nodes it met
// more than once:
//
//   • ONE KERNEL. A shared node is computed at its first reader and kept in a local; the other readers load the local
//     (NDExprSharedLocals). In a scalar kernel "first" needs care: NDExpr.Where BRANCHES per element there, so a value
//     computed inside one branch does not exist for a reader outside it. Such a node is computed before the branch: in the
//     innermost block of code that holds all its readers (NDExprSharedNodes). A node whose readers all sit in one branch
//     stays in it, and is computed for the elements that take the branch. The vector body has no branches.
//   • WHERE A BRANCH SHOWS. NumPy computes both arguments of np.where for every element. Skipping the one an element does not take
//     gives the same values, but not the same exceptions and calls: an integer to a negative power raises, a delegate sees the
//     element. A node of that kind is computed before the choice, in the kernel's body, as if the code around the where read it too.
//   • SEVERAL STATEMENTS. Some nodes are run by the engine's own functions over whole arrays (a float fmax, a text
//     function, a reduction's where=). Each of their operands is evaluated on its own, so a node read by two of them is
//     evaluated twice. For a pure node that is only work. For one that calls a DELEGATE it is another value, so it becomes
//     a stage: evaluated once into an array that all its readers read, NumPy's own statement (CallsReadByStatements).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The nodes of one expression that several others in it read, and where its scalar kernel computes each. Depends on the
    ///     expression alone, so the scalar and the vector body share one.
    /// </summary>
    internal sealed class NDExprSharedNodes
    {
        /// <summary>
        ///     A stretch of the scalar kernel that runs as a whole: its body, or one branch of a <see cref="WhereNode"/>. What
        ///     is computed in a block exists for the rest of that block and for the blocks inside it, nowhere else.
        /// </summary>
        internal sealed class Block
        {
            /// <summary>The block around this one, or null for the kernel's body.</summary>
            private readonly Block Outer;

            /// <summary>The where whose branch this is, or null for the kernel's body.</summary>
            private readonly WhereNode Where;

            /// <summary>How many blocks are around this one.</summary>
            internal readonly int Depth;

            /// <summary>Opens a block.</summary>
            /// <param name="outer">The block around it, or null.</param>
            /// <param name="where">The where whose branch it is, or null.</param>
            internal Block(Block outer, WhereNode where)
            {
                Outer = outer;
                Where = where;
                Depth = outer is null ? 0 : outer.Depth + 1;
            }

            /// <summary>The innermost block that holds both <paramref name="a"/> and <paramref name="b"/>.</summary>
            /// <param name="a">A block.</param>
            /// <param name="b">Another block of the same kernel.</param>
            /// <returns>Their common block; the kernel's body at the latest.</returns>
            internal static Block Around(Block a, Block b)
            {
                while (!ReferenceEquals(a, b))
                {
                    if (a.Depth >= b.Depth)
                        a = a.Outer;
                    else
                        b = b.Outer;
                }

                return a;
            }

            /// <summary>The where of <paramref name="block"/> whose branches lead to this block.</summary>
            /// <param name="block">A block around this one, not this one.</param>
            /// <returns>The where, itself computed in <paramref name="block"/>.</returns>
            internal WhereNode EnteredFrom(Block block)
            {
                var b = this;
                while (!ReferenceEquals(b.Outer, block))
                    b = b.Outer;
                return b.Where;
            }
        }

        /// <summary>What is known of a node before its own operands are looked at: every node that reads it.</summary>
        private sealed class Readers
        {
            /// <summary>The block of each reader, once per place that reads.</summary>
            internal readonly List<Block> From = new();

            /// <summary>The innermost block around all of them.</summary>
            internal Block Common;
        }

        private readonly NDExprNodeMap<int> _slots = new();
        private readonly Dictionary<WhereNode, List<NDExpr>> _before = new();

        /// <summary>Starts empty; only <see cref="Of"/> fills one, and it returns null rather than an empty one.</summary>
        private NDExprSharedNodes()
        {
        }

        /// <summary>The number of nodes that need a local.</summary>
        internal int Count => _slots.Count;

        /// <summary>Whether a node is kept in a local: several others read it, or it is computed before the branch that reads it.</summary>
        /// <param name="node">The node.</param>
        /// <param name="slot">Receives its number, below <see cref="Count"/>.</param>
        /// <returns>False for a leaf, and for a node with one reader that is computed in place.</returns>
        internal bool TryGetSlot(NDExpr node, out int slot)
        {
            slot = -1;
            return !node.IsLeaf && _slots.TryGet(node, out slot);
        }

        /// <summary>
        ///     The nodes the scalar kernel must have computed before it enters a branch of <paramref name="where"/>: a branch reads
        ///     them, and either code reads them too that runs whether or not that branch is taken, or not computing them would
        ///     show.
        /// </summary>
        /// <param name="where">A where of the expression.</param>
        /// <returns>The nodes, each before those it reads and those of the second branch before those of the first: backwards is the
        ///     order in which NumPy's statements compute them. Null for none.</returns>
        internal List<NDExpr> ComputedBefore(WhereNode where) => _before.TryGetValue(where, out var nodes) ? nodes : null;

        /// <summary>Finds the nodes of an expression that a kernel keeps in locals, and where it computes each.</summary>
        /// <param name="root">The expression's root.</param>
        /// <param name="types">The dtype of each node, by which it raises for some values or does not
        ///     (<see cref="NDExpr.MayRaise"/>).</param>
        /// <returns>Their places, or null for the usual expression: every node has one reader, and no branch of a where holds a node
        ///     that calls a function or raises.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprSharedNodes Of(NDExpr root, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            var order = OperandsFirst(root, out bool anyShared);
            var showing = ShowingInABranch(order, types);
            if (!anyShared && showing is null)
                return null;

            var body = new Block(null, null);
            var readers = new NDExprNodeMap<Readers>();
            Read(root, body);

            var shared = new NDExprSharedNodes();
            // Readers before what they read, so a node's readers are all known when its turn comes.
            for (int i = order.Count - 1; i >= 0; i--)
            {
                var node = order[i];
                readers.TryGet(node, out var known);
                // NumPy's statement computes it for every element: the body is one of its readers, and the branch finds it computed.
                if (showing is not null && !ReferenceEquals(known.Common, body) && showing.TryGet(node, out _))
                    Read(node, body);
                if (known.From.Count > 1)
                    shared.Add(node, known);

                // Positions 1 and 2 of a where are its branches; everything else a node reads runs where the node does.
                Block then = null, otherwise = null;
                if (node is WhereNode where)
                {
                    then = new Block(known.Common, where);
                    otherwise = new Block(known.Common, where);
                }

                for (int k = 0; k < node.OperandCount; k++)
                    Read(node.OperandAt(k), then is null || k == 0 ? known.Common : k == 1 ? then : otherwise);
            }

            // What shows may stand outside every branch, and be read once: nothing to keep.
            return shared.Count == 0 ? null : shared;

            void Read(NDExpr node, Block from)
            {
                if (node.IsLeaf)
                    return;
                if (!readers.TryGet(node, out var known))
                    readers.Set(node, known = new Readers());
                known.From.Add(from);
                known.Common = known.Common is null ? from : Block.Around(known.Common, from);
            }
        }

        /// <summary>The nodes for which it shows whether they are computed for an element, in an expression that chooses.</summary>
        /// <param name="order">The nodes of the expression (<see cref="OperandsFirst"/>).</param>
        /// <param name="types">The dtype of each.</param>
        /// <returns>The nodes that call a function of the caller or raise for some values (<see cref="NDExpr.Shows"/>); null when there
        ///     is none, or no where whose branch it could be in.</returns>
        private static NDExprNodeMap<bool> ShowingInABranch(List<NDExpr> order, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            if (!order.Exists(static node => node is WhereNode))
                return null;
            NDExprNodeMap<bool> showing = null;
            foreach (var node in order)
                if (node.Shows(types))
                    (showing ??= new NDExprNodeMap<bool>()).Set(node, true);
            return showing;
        }

        /// <summary>Records a node that is kept in a local, and the where nodes it has to be computed before.</summary>
        /// <param name="node">The node.</param>
        /// <param name="known">Its readers.</param>
        private void Add(NDExpr node, Readers known)
        {
            _slots.Set(node, _slots.Count);
            foreach (var from in known.From)
            {
                if (ReferenceEquals(from, known.Common))
                    continue;   // this reader's own block: the value may be computed there, on first need
                var where = from.EnteredFrom(known.Common);
                if (!_before.TryGetValue(where, out var nodes))
                    _before.Add(where, nodes = new List<NDExpr>());
                if (!nodes.Contains(node))
                    nodes.Add(node);
            }
        }

        /// <summary>
        /// Computes one value per node on the caller's thread. Unlike a compiler pass over a bound
        /// graph, visiting a subclass's operands can run consumer code. It cannot be retried on a
        /// thread with a larger stack, even when a callback throws InsufficientExecutionStackException.
        /// </summary>
        internal sealed class PostOrder<T>(Func<NDExpr, T[], T> compute) where T : struct
        {
            // Null marks the current path. A completed shared operand can be read any number of times.
            private readonly Dictionary<NDExpr, T?> _values = new(ReferenceEqualityComparer.Instance);
            private readonly Stack<(NDExpr Node, T[] Operands, int Next)> _pending = new();

            /// <summary>Read a result during binding, without invoking the caller's operand visitors again.</summary>
            internal T this[NDExpr node] => _values.TryGetValue(node, out var value) && value.HasValue ? value.Value
                : throw new InvalidOperationException("An expression must expose its definition as an operand.");

            /// <summary>Resolve the root and optionally collect its non-leaves in evaluation order.</summary>
            internal T Resolve(NDExpr node, List<NDExpr> order = null)
            {
                if (_values.TryGetValue(node, out var known))
                    return known.Value;

                int next = 0;
                T[] operands = null;
                while (true)
                {
                    if (operands is null)
                    {
                        _values.Add(node, null);
                        operands = node.IsLeaf ? Array.Empty<T>() : new T[node.OperandCount];
                    }
                    if (next < operands.Length)
                    {
                        var child = node.OperandAt(next) ?? throw new InvalidOperationException("An expression operand cannot be null.");
                        if (_values.TryGetValue(child, out var value))
                        {
                            operands[next++] = value ?? throw new InvalidOperationException("An expression cannot contain an operand cycle.");
                            continue;
                        }

                        _pending.Push((node, operands, next));
                        node = child;
                        operands = null;
                        next = 0;
                        continue;
                    }

                    var result = compute(node, operands);
                    _values[node] = result;
                    if (!node.IsLeaf)
                        order?.Add(node);
                    if (!_pending.TryPop(out var parent))
                        return result;
                    (node, operands, next) = parent;
                    operands[next++] = result;
                }
            }
        }

        /// <summary>
        ///     Every node of an expression but its leaves, once, each after the nodes it reads. Walked backwards it gives each
        ///     node after its readers.
        /// </summary>
        /// <param name="root">The expression's root.</param>
        /// <param name="anyShared">Receives whether some node was met more than once.</param>
        /// <param name="turn">The order in which one node's operands are visited; null for the order they are written
        ///     in.</param>
        /// <returns>The nodes; the root is last.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static List<NDExpr> OperandsFirst(NDExpr root, out bool anyShared, Comparison<NDExpr> turn = null)
        {
            var order = new List<NDExpr>();
            var met = new NDExprNodeMap<bool>();
            bool again = false;
            Visit(root);
            anyShared = again;
            return order;

            void Visit(NDExpr node)
            {
                if (node.IsLeaf)
                    return;
                NDExprStack.Descend();
                if (!met.TryAdd(node, true, out _))
                {
                    again = true;
                    return;
                }

                if (turn is null)
                    for (int i = 0; i < node.OperandCount; i++)
                        Visit(node.OperandAt(i));
                else
                {
                    var operands = new NDExpr[node.OperandCount];
                    for (int i = 0; i < operands.Length; i++)
                        operands[i] = node.OperandAt(i);
                    Array.Sort(operands, turn);
                    foreach (var operand in operands)
                        Visit(operand);
                }

                order.Add(node);
            }
        }

        /// <summary>
        ///     The nodes that must be evaluated into an array before the expression's own statements run: each calls a delegate,
        ///     and more than one statement reads it.
        /// </summary>
        /// <param name="root">The expression's root.</param>
        /// <param name="isStatement">Whether a node is run on its own over arrays, so that each of its operands is evaluated
        ///     separately. Reductions are known to be and need no answer. Saying true of a node that ends up fused costs a
        ///     temporary, never a wrong value.</param>
        /// <param name="inPlace">Values that cannot be arrays of their own (<see cref="NDExprShifts.OnlyInPlace(NDExpr, bool[])"/>), or null:
        ///     every statement that reads one computes it, and its delegate is called for each. What such a value is computed from is
        ///     still there once.</param>
        /// <returns>The nodes, or null when there are none.</returns>
        /// <remarks>Nodes that call nothing are left alone: evaluated twice they give the same values, and most are cheaper to
        ///     compute again than to store.</remarks>
        internal static HashSet<NDExpr> CallsReadByStatements(NDExpr root, Func<NDExpr, bool> isStatement, HashSet<NDExpr> inPlace = null)
        {
            if (!root.Holds(NDExprContent.Call))
                return null;
            var order = OperandsFirst(root, out bool anyShared);
            if (!anyShared)
                return null;

            const int several = -1;
            HashSet<NDExpr> once = null;
            int statements = 1;
            // Per node, the statement that reads it. Readers come before what they read, as in Of.
            var readBy = new NDExprNodeMap<int>();
            readBy.Set(root, 0);
            for (int i = order.Count - 1; i >= 0; i--)
            {
                var node = order[i];
                readBy.TryGet(node, out int statement);
                // (One that is computed in place leaves its several readers to what it reads.)
                if (statement == several && inPlace?.Contains(node) != true)
                {
                    if (node.Holds(NDExprContent.Call))
                        (once ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(node);
                    statement = statements++;   // a statement of its own: what it reads is read once, for it
                }

                bool apart = node is ReduceNode or WeightedAverageNode || isStatement(node);
                for (int k = 0; k < node.OperandCount; k++)
                {
                    var operand = node.OperandAt(k);
                    if (operand.IsLeaf)
                        continue;
                    int reader = apart ? statements++ : statement;
                    if (!readBy.TryAdd(operand, reader, out int known) && known != reader)
                        readBy.Set(operand, several);
                }
            }

            return once;
        }
    }

    /// <summary>
    ///     The locals one kernel keeps its shared nodes in, for its scalar or its vector body (the two hold different types).
    ///     The shell emits a body several times (the unrolled groups, the remainder, the tail, one loop per memory pattern): each
    ///     copy computes the nodes again and uses the same locals, because RyuJIT stops keeping variables in registers when a
    ///     method has more than 1,024 of them.
    /// </summary>
    internal sealed class NDExprSharedLocals
    {
        private readonly NDExprSharedNodes _nodes;
        private readonly LocalBuilder[] _locals;
        private readonly bool[] _computed;
        private ILGenerator _il;   // the method the locals belong to

        /// <summary>Prepares the locals of one kind of body; none is declared before it is needed.</summary>
        /// <param name="nodes">The expression's shared nodes, or null.</param>
        /// <returns>The locals, or null when there is nothing to keep.</returns>
        internal static NDExprSharedLocals For(NDExprSharedNodes nodes) => nodes is null ? null : new NDExprSharedLocals(nodes);

        /// <summary>Makes room for one local per shared node (<see cref="For"/> answers null when there are none).</summary>
        /// <param name="nodes">The expression's shared nodes.</param>
        private NDExprSharedLocals(NDExprSharedNodes nodes)
        {
            _nodes = nodes;
            _locals = new LocalBuilder[nodes.Count];
            _computed = new bool[nodes.Count];
        }

        /// <summary>The expression's shared nodes.</summary>
        internal NDExprSharedNodes Nodes => _nodes;

        /// <summary>Starts another copy of the body, in which nothing is computed yet.</summary>
        /// <param name="il">The method the copy is emitted into. A shell that spreads the copies over several methods gets
        ///     locals of its own in each.</param>
        internal void BeginBody(ILGenerator il)
        {
            Array.Clear(_computed, 0, _computed.Length);
            if (ReferenceEquals(il, _il))
                return;
            Array.Clear(_locals, 0, _locals.Length);
            _il = il;
        }

        /// <summary>Whether this copy of the body has computed a node already.</summary>
        /// <param name="slot">The node's number (<see cref="NDExprSharedNodes.TryGetSlot"/>).</param>
        /// <returns>True when <see cref="Load"/> gives its value.</returns>
        internal bool IsComputed(int slot) => _computed[slot];

        /// <summary>Emits the storing of a node's value, which is on the evaluation stack.</summary>
        /// <param name="il">The kernel's IL stream.</param>
        /// <param name="slot">The node's number.</param>
        /// <param name="type">The type of the value (one per slot: a node's representation does not depend on its
        ///     reader).</param>
        internal void Store(ILGenerator il, int slot, Type type)
        {
            il.Emit(OpCodes.Stloc, _locals[slot] ??= il.DeclareLocal(type));
            _computed[slot] = true;
        }

        /// <summary>Emits the loading of a node's value.</summary>
        /// <param name="il">The kernel's IL stream.</param>
        /// <param name="slot">The number of a node that <see cref="IsComputed"/>.</param>
        internal void Load(ILGenerator il, int slot) => il.Emit(OpCodes.Ldloc, _locals[slot]);
    }
}
