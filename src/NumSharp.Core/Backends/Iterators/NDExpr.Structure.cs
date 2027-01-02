using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text;

// =============================================================================
// NDExpr.Structure.cs — structural identity of an expression tree (the global program cache's key)
// =============================================================================
//
// np.evaluate's compiled program (NDExpr.Program.cs) depends on the tree's STRUCTURE — node kinds,
// ops, which array leaf is which operand, which literals are equal — and on the operand dtype signature,
// never on which NDArray instances sit at the leaves, nor on the literals' values (NDExpr.Literals.cs). The per-root cache serves a tree the caller
// hoisted, but the natural spelling `np.evaluate((NDExpr)a * b + c)` inside a loop builds a NEW root
// every call and could only pay the full bind + typing + string-key path again (~0.5 µs and ~2.5 KB
// over the prebuilt path at n = 8 — the whole reason the 1K fused rows lost to the unfused chain).
//
// This file gives every node two allocation-free walks:
//   • HashStructure — folds the node's identity into a 64-bit hash while collecting the distinct
//     leaves in first-visit order (the SAME order BindArrays assigns InputNode indices, so an
//     ArrayNode hashes as the input index it will bind to). A positional leaf is numbered like an
//     embedded array, not by its position: `Input(2) * Input(0)` reads two inputs, the operands
//     at 2 and 0, so one program serves it and `a * b`, and an operand no leaf names is no input;
//   • StructureEquals — verifies a hash hit against the cached program's BOUND tree node by node.
//     A hash match alone must never select a program: a false match would run the wrong kernel
//     (different op, different literal, different operand dedup) and return silently wrong data.
//
// The walks mirror BindArrays' child order exactly (left → right, cond → a → b, args in order);
// changing one without the other desynchronizes the operand indices and the cache would pair a
// program with the wrong operand list — which is why both live here, side by side.
//
// WHICH nodes several others read is part of the structure too. `v - v` over one delegate node calls the delegate once per
// element and `f(x) - f(x)` over two calls it twice: two programs. So both walks enter a node once and from its second
// reader on only name it, by the position of its first visit — which also keeps them proportional to the nodes, not to the
// paths. The same rule writes the kernel cache's text key (NDExprSignature).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// A 64-bit order-sensitive structural hash accumulator (a one-word struct carried through the
    /// tree walk by <c>ref</c>, so hashing allocates nothing; a plain struct rather than a ref struct
    /// so a stack-allocated dtype span can be folded in without tripping the ref-safety rules).
    /// Two trees that differ ONLY in child order hash differently (<c>a*b+c</c> vs <c>c+a*b</c> are
    /// different programs — their kernels read the operands in a different order), which a
    /// commutative fold would conflate. The hash is the cache's LOOKUP key only;
    /// <see cref="NDExpr.StructureEquals"/> decides identity.
    /// </summary>
    internal struct NDExprStructureHasher
    {
        private ulong _h;

        /// <summary>Start a hash; the seed keeps an empty structure from hashing to zero.</summary>
        /// <returns>The accumulator, to carry through the walk by <c>ref</c>: a copy would lose what the callee added.</returns>
        public static NDExprStructureHasher Create() => new() { _h = 0x9E3779B97F4A7C15UL };

        /// <summary>Fold one 64-bit word in (a multiply-xorshift mix — cheap, order-sensitive, avalanching).</summary>
        /// <param name="v">The word.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Add(ulong v)
        {
            ulong h = _h ^ v;
            h *= 0xFF51AFD7ED558CCDUL;
            h ^= h >> 33;
            h *= 0xC4CEB9FE1A85EC53UL;
            h ^= h >> 29;
            _h = h;
        }

        /// <summary>Fold a node tag and a small integer field in one step (tag in the high byte, so a tag/field pair never aliases a plain value).</summary>
        /// <param name="tag">The node's kind.</param>
        /// <param name="field">Its own setting: an op, an index, a flag set.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Add(NDExprNodeTag tag, long field) => Add(((ulong)tag << 56) ^ (ulong)field);

        /// <summary>The accumulated hash.</summary>
        public ulong Value => _h;
    }

    /// <summary>
    /// The node kinds the structural hash distinguishes. One byte per node class; a change of kind at
    /// any position changes the hash even when every other field agrees.
    /// </summary>
    internal enum NDExprNodeTag : byte
    {
        Input = 1,
        Const = 2,
        Binary = 3,
        Unary = 4,
        Comparison = 5,
        MinMax = 6,
        Where = 7,
        Call = 8,
        Reduce = 9,
        WeightedAverage = 10,
        Cast = 11,
        Round = 12,
        Logical = 13,
        Strings = 14,   // a numpy.strings function (NDExpr.Strings.cs), always run as a text stage
        MetBefore = 15, // a node the walk has entered already: the field is the position of that visit
        Clip = 16,
        Select = 17,
        Function = 18,      // NDExpr.Functions.cs
        ArrayFunction = 19, // NDExpr.ArrayFunctions.cs
        Tuple = 20,         // NDExpr.Tuple.cs
        Carried = 21,       // the element before, an input of a scan's body (NDExpr.Recurrences.cs)
        Prev = 22,          // the same where no scan is around it, which is refused
        Shift = 23,         // NDExpr.Shifts.cs
    }

    /// <summary>
    /// The distinct leaves of a tree in first-visit order — the input list a bound program
    /// evaluates against: an embedded array, or a position in the caller's operand list — collected
    /// during the structural walk with no per-call allocation: one
    /// instance is kept per thread and reset after every use, so it never retains a caller's array
    /// past the call that collected it. Not safe to share across threads. An evaluation that runs while
    /// another builds its program has an instance of its own (<c>NDExpr.TakeScratch</c>).
    /// </summary>
    [NDBorrowed] // transient references to the caller's arrays; cleared by Reset before the call returns
    internal sealed class NDExprOperandScratch
    {
        /// <summary>The walks ask for stack at every 64th visit: 64 levels take a tenth of what the check keeps in reserve, and
        /// the trees that calls build are smaller than that.</summary>
        private const int StackCheckMask = 63;

        // Leaf by leaf: the array it embeds and -1, or null and the position it names.
        private NDArray[] _items = new NDArray[8];
        private int[] _positions = new int[8];
        private int _count;

        // The objects the tree calls, in first-visit order too.
        private readonly List<object> _callees = new();

        // The numbers its literals are, in the same order. The first sixteen are searched one by one, the rest through the index.
        private NDExprNumber[] _numbers = new NDExprNumber[SearchedNumbers];
        private int _numberCount;
        private Dictionary<NDExprNumber, int> _numberIndex;
        private const int SearchedNumbers = 16;

        /// <summary>The most numbers an evaluation brings; literals beyond them are part of the formula. Every kernel that runs
        /// has its numbers on the stack, 16 bytes each, and an expression may have been built by a loop.</summary>
        private const int MostNumbers = 256;

        // The hash walk's nodes, each with the position it was entered at, and its REVISITS: the positions where it met one of
        // them again, each followed by the position of that node's entry. The comparing walk follows the second list.
        private readonly NDExprNodeMap<int> _entered = new();
        private int[] _revisits = new int[8];
        private int _revisitsLength;
        private int _visits;
        private int _nextRevisit;     // the comparing walk's place in _revisits
        private int _nextRevisitAt;   // the position there, or -1 when none is left

        // The same for the nodes built up to 64 nodes before the root, which are nearly always all of a tree that a call builds:
        // a bit per node, by its distance from the root in serial numbers, and the position it was entered at.
        private readonly int[] _recentEntries = new int[64];
        private ulong _recent;
        private ulong _rootSerial;

        /// <summary>Number of distinct leaves collected so far.</summary>
        public int Count => _count;

        /// <summary>Starts the hash walk over a tree.</summary>
        /// <param name="root">Its root.</param>
        internal void BeginHashing(NDExpr root) => _rootSerial = root.Serial;

        /// <summary>
        /// Counts one visit of the hash walk and says whether it enters the node: it does the first time.
        /// </summary>
        /// <param name="node">The node being visited.</param>
        /// <param name="first">Receives the position at which the node was entered: this visit's, or an earlier one's.</param>
        /// <returns>False for a node met before: the walk hashes <paramref name="first"/> in its place.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal bool Enters(NDExpr node, out int first)
        {
            int here = _visits++;
            first = here;
            if ((here & StackCheckMask) == StackCheckMask)
                NDExprStack.Descend();
            if (node.IsLeaf)
                return true;
            // Serial numbers are unique, so a node's distance from the root names it. A bit costs a tenth of a map's entry,
            // which has to store a reference and be cleared again after the call.
            ulong distance = _rootSerial - node.Serial;
            if (distance < 64 && (_recent & (1UL << (int)distance)) == 0)
            {
                _recent |= 1UL << (int)distance;
                _recentEntries[(int)distance] = here;
                return true;
            }

            return EntersOlder(node, distance, here, out first);
        }

        /// <summary>The rest of <see cref="Enters"/>: a node built long before the root (part of a tree kept from an earlier
        /// call, or of a very large one), or any node met before, whose visit is recorded.</summary>
        /// <param name="node">The node.</param>
        /// <param name="distance">Its distance from the root in serial numbers.</param>
        /// <param name="here">The position of the visit.</param>
        /// <param name="first">Receives the position at which the node was entered.</param>
        /// <returns>True when this visit enters it.</returns>
        private bool EntersOlder(NDExpr node, ulong distance, int here, out int first)
        {
            if (distance < 64)
                first = _recentEntries[(int)distance];
            else if (_entered.TryAdd(node, here, out first))
                return true;

            if (_revisitsLength + 2 > _revisits.Length)
                Array.Resize(ref _revisits, _revisits.Length * 2);
            _revisits[_revisitsLength++] = here;
            _revisits[_revisitsLength++] = first;
            return false;
        }

        /// <summary>
        /// Which places of the hashed tree read a node that an earlier place had read: the position of each such place in the
        /// walk and the position where the node was entered, in turn. Two trees that agree on this list and node by node share
        /// the same nodes in the same places; without it <c>v - v</c>, which calls a delegate once, would pass for
        /// <c>f(x) - f(x)</c>, which calls it twice. Empty for an ordinary tree.
        /// </summary>
        /// <remarks>Valid until the next walk of this thread; a program keeps a copy (<see cref="NDExprProgram.Revisits"/>).</remarks>
        internal ReadOnlySpan<int> Revisits => new(_revisits, 0, _revisitsLength);

        /// <summary>Starts the comparing walk over the hashed tree and a cached one with the same <see cref="Revisits"/>.</summary>
        internal void BeginComparing()
        {
            _visits = 0;
            _nextRevisit = 0;
            _nextRevisitAt = _revisitsLength == 0 ? -1 : _revisits[0];
        }

        /// <summary>Counts one visit of the comparing walk and says whether the node there was compared at an earlier one.</summary>
        /// <returns>True at a revisit: both trees read there the node they read at the same earlier place.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal bool WasCompared()
        {
            int here = _visits++;
            if ((here & StackCheckMask) == StackCheckMask)
                NDExprStack.Descend();
            if (here != _nextRevisitAt)
                return false;
            _nextRevisit += 2;
            _nextRevisitAt = _nextRevisit == _revisitsLength ? -1 : _revisits[_nextRevisit];
            return true;
        }

        /// <summary>The array the i-th distinct leaf embeds (bound operand <c>Input(i)</c>); null for a positional leaf.</summary>
        public NDArray this[int i] => _items[i];

        /// <summary>Whether the leaves are exactly the operands of a list, each at its own position: the list then is the input
        /// list and nothing has to be picked from it.</summary>
        /// <param name="operands">The length of the list.</param>
        /// <returns>True when leaf <c>i</c> names position <c>i</c> and no operand is left over.</returns>
        private bool AreTheOperands(int operands)
        {
            if (_count != operands)
                return false;
            for (int i = 0; i < _count; i++)
                if (_positions[i] != i)
                    return false;
            return true;
        }

        /// <summary>Whether a leaf embeds an array that is not a C# string.</summary>
        /// <returns>True when there is one: such a tree takes no operand list.</returns>
        internal bool HoldsArray()
        {
            for (int i = 0; i < _count; i++)
                if (_items[i] is { WasPythonStr: false })
                    return true;
            return false;
        }

        /// <summary>The dtype of the i-th leaf's input.</summary>
        /// <param name="i">The leaf's number.</param>
        /// <param name="operands">The dtypes of the operand list.</param>
        /// <returns>The embedded array's dtype, or the one at the position the leaf names.</returns>
        /// <exception cref="InvalidOperationException">The leaf names a position past the list.</exception>
        internal NPTypeCode TypeOf(int i, NPTypeCode[] operands)
        {
            if (_items[i] is { } own)
                return own.typecode;
            InputNode.ThrowIfPast(_positions[i], operands.Length);
            return operands[_positions[i]];
        }

        /// <summary>Where a positional tree's inputs come from, for the calls to come.</summary>
        /// <param name="operands">The length of the operand list.</param>
        /// <returns>Null when the operand list is the input list.</returns>
        internal NDExprInputSources ToSources(int operands)
            => AreTheOperands(operands) ? null : new NDExprInputSources(_positions.AsSpan(0, _count).ToArray(), ToArray());

        /// <summary>
        /// The operand index of <paramref name="array"/>, adding it when unseen — BindArrays'
        /// <c>NDExprBindContext.IndexOf</c> rule (dedup by reference, first visit wins), so the index
        /// an <see cref="ArrayNode"/> hashes as is the <see cref="InputNode"/> index it binds to.
        /// </summary>
        /// <param name="array">The array leaf being visited.</param>
        /// <returns>Its 0-based operand index.</returns>
        public int IndexOrAdd(NDArray array)
        {
            int n = _count;
            var items = _items;
            for (int i = 0; i < n; i++)
                if (ReferenceEquals(items[i], array))
                    return i;
            return Append(array, -1);
        }

        /// <summary>The number of a positional leaf, adding it when its position is new.</summary>
        /// <param name="position">The position in the operand list the leaf names.</param>
        /// <returns>The leaf's 0-based number.</returns>
        internal int IndexOrAdd(int position)
        {
            int known = IndexOf(position);
            return known >= 0 ? known : Append(null, position);
        }

        /// <summary>Adds a leaf.</summary>
        /// <param name="array">The array it embeds, or null.</param>
        /// <param name="position">The position it names, or -1.</param>
        /// <returns>Its number.</returns>
        private int Append(NDArray array, int position)
        {
            int n = _count;
            if (n == _items.Length)
            {
                Array.Resize(ref _items, n * 2);
                Array.Resize(ref _positions, n * 2);
            }

            _items[n] = array;
            _positions[n] = position;
            _count = n + 1;
            return n;
        }

        /// <summary>The number of a positional leaf that was collected already.</summary>
        /// <param name="position">The position it names.</param>
        /// <returns>The leaf's number, or -1.</returns>
        internal int IndexOf(int position)
        {
            // Nearly every tree names position i with its i-th leaf.
            if (position < _count && _positions[position] == position)
                return position;
            for (int i = 0; i < _count; i++)
                if (_positions[i] == position)
                    return i;
            return -1;
        }

        /// <summary>
        /// The operand index of an already-collected array, or -1 — the verification walk only looks
        /// up (the collection walk ran first over the same tree, so every leaf is present).
        /// </summary>
        /// <param name="array">The array leaf being compared.</param>
        /// <returns>Its operand index, or -1 when the array was not collected.</returns>
        public int IndexOf(NDArray array)
        {
            var items = _items;
            for (int i = 0, n = _count; i < n; i++)
                if (ReferenceEquals(items[i], array))
                    return i;
            return -1;
        }

        /// <summary>Does the collected operand list carry exactly <paramref name="types"/> as its dtype signature?</summary>
        /// <param name="types">The dtype signature a cached program was compiled for.</param>
        /// <returns>True when the counts and every typecode agree.</returns>
        public bool MatchesTypes(NPTypeCode[] types)
        {
            if (types.Length != _count)
                return false;
            var items = _items;
            for (int i = 0; i < types.Length; i++)
                if (items[i].typecode != types[i])
                    return false;
            return true;
        }

        /// <summary>The embedded arrays by leaf as a fresh exact-size array: of a tree without positional leaves, the list handed
        /// to the engine.</summary>
        /// <returns>A new array, null where a leaf is positional; the scratch keeps no reference to it.</returns>
        public NDArray[] ToArray()
        {
            var result = new NDArray[_count];
            Array.Copy(_items, result, _count);
            return result;
        }

        /// <summary>The dtype signature of the collected operands (a fresh array — the miss path only).</summary>
        /// <returns>One <see cref="NPTypeCode"/> per operand, in operand order.</returns>
        public NPTypeCode[] ToTypes()
        {
            var types = new NPTypeCode[_count];
            for (int i = 0; i < types.Length; i++)
                types[i] = _items[i].typecode;
            return types;
        }

        /// <summary>The number of an object the tree calls, adding it when it is new.</summary>
        /// <param name="callee">The object, compared by reference.</param>
        /// <returns>Its 0-based number.</returns>
        internal int NumberOf(object callee)
        {
            int known = IndexOf(callee);
            if (known >= 0)
                return known;
            _callees.Add(callee);
            return _callees.Count - 1;
        }

        /// <summary>The number of an object that was collected already.</summary>
        /// <param name="callee">The object.</param>
        /// <returns>Its number, or -1.</returns>
        internal int IndexOf(object callee)
        {
            for (int i = 0; i < _callees.Count; i++)
                if (ReferenceEquals(_callees[i], callee))
                    return i;
            return -1;
        }

        /// <summary>The objects the tree calls, by number.</summary>
        /// <returns>A new array, or null when there are none.</returns>
        internal object[] ToCallees() => _callees.Count == 0 ? null : _callees.ToArray();

        /// <summary>The number of a literal's value, adding it when it is new.</summary>
        /// <param name="value">The value, compared by its bits.</param>
        /// <returns>Its 0-based number, or -1 when <see cref="MostNumbers"/> others came before it.</returns>
        internal int NumberOf(in NDExprNumber value)
        {
            var numbers = _numbers;
            int n = _numberCount;
            if ((uint)n < (uint)numbers.Length && n < SearchedNumbers)
            {
                for (int i = 0; i < n; i++)
                    if (NDExprNumber.Same(numbers[i], value))
                        return i;
                numbers[n] = value;
                _numberCount = n + 1;
                return n;
            }

            return NumberOfMore(value);
        }

        /// <summary>The rest of <see cref="NumberOf(in NDExprNumber)"/>: an expression with more numbers than are searched one by
        /// one, or than there is room for.</summary>
        /// <param name="value">The value.</param>
        /// <returns>Its number, or -1.</returns>
        private int NumberOfMore(in NDExprNumber value)
        {
            int known = IndexOf(value);
            if (known >= 0 || _numberCount == MostNumbers)
                return known;
            if (_numberCount == _numbers.Length)
                Array.Resize(ref _numbers, _numberCount * 2);
            if (_numberCount >= SearchedNumbers)
                (_numberIndex ??= new Dictionary<NDExprNumber, int>()).Add(value, _numberCount);
            _numbers[_numberCount] = value;
            return _numberCount++;
        }

        /// <summary>The number of a value that was collected already.</summary>
        /// <param name="value">The value.</param>
        /// <returns>Its number, or -1.</returns>
        internal int IndexOf(in NDExprNumber value)
        {
            int searched = Math.Min(_numberCount, SearchedNumbers);
            for (int i = 0; i < searched; i++)
                if (NDExprNumber.Same(_numbers[i], value))
                    return i;
            return _numberCount > SearchedNumbers && _numberIndex.TryGetValue(value, out int number) ? number : -1;
        }

        /// <summary>Whether a value has a certain number: <see cref="IndexOf(in NDExprNumber)"/> without the search, for no two
        /// values share one.</summary>
        /// <param name="value">The value.</param>
        /// <param name="number">The number.</param>
        /// <returns>True when it is this value's.</returns>
        internal bool Has(in NDExprNumber value, int number) => number < _numberCount && NDExprNumber.Same(_numbers[number], value);

        /// <summary>The numbers the tree's literals are.</summary>
        /// <returns>A new array, or null when there are none.</returns>
        internal NDExprNumber[] ToNumbers() => _numberCount == 0 ? null : _numbers.AsSpan(0, _numberCount).ToArray();

        /// <summary>Drop every reference (the caller's arrays must not outlive the call through this scratch).</summary>
        public void Reset()
        {
            Array.Clear(_items, 0, _count);
            _callees.Clear();
            if (_numberCount > SearchedNumbers)
                _numberIndex.Clear();
            _numberCount = 0;
            _count = 0;
            _visits = 0;
            _revisitsLength = 0;
            _recent = 0;
            _entered.Clear();
        }
    }

    /// <summary>
    /// A tree's structure being written as text, the kernel cache's key: the third walk over it, with the same rule for a node
    /// that several others read (the file header).
    /// </summary>
    /// <remarks>One per key: the positions it names are those of one text.</remarks>
    internal sealed class NDExprSignature
    {
        private readonly StringBuilder _text;
        private readonly NDExprNodeMap<int> _written = new();
        private readonly NDExprNodeMap<int> _numbers;
        private int _position;

        /// <summary>Starts a text.</summary>
        /// <param name="text">Receives it.</param>
        /// <param name="numbers">Names for nodes, or null. A node that has one is written as it, so that the text of a node whose
        /// operands are named is its own part of a structure alone (NDExpr.EqualNodes.cs).</param>
        internal NDExprSignature(StringBuilder text, NDExprNodeMap<int> numbers = null)
        {
            _text = text;
            _numbers = numbers;
        }

        /// <summary>Writes a node: its own text the first time, <c>@</c> and the position it was first written at every other
        /// time.</summary>
        /// <param name="node">The node.</param>
        /// <remarks>The position counts the nodes written so far, leaves and namings included, so the text needs no mark where a
        /// node is written first.</remarks>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal void Write(NDExpr node)
        {
            NDExprStack.Descend();
            if (_numbers is not null && !node.IsLeaf && _numbers.TryGet(node, out int number))
            {
                _text.Append('#').Append(number);
                return;
            }

            int here = _position++;
            if (node.IsLeaf || _written.TryAdd(node, here, out int first))
                node.WriteNode(_text, this);
            else
                _text.Append('@').Append(first);
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        /// Fold this node and its subtree into <paramref name="h"/> while collecting the distinct array
        /// leaves into <paramref name="operands"/> in the order <see cref="BindArrays"/> would bind
        /// them. Child order MUST match <see cref="BindArrays"/> (see the file header).
        /// </summary>
        /// <param name="h">The running structural hash.</param>
        /// <param name="operands">The operand collector; an <see cref="ArrayNode"/> registers its array here.</param>
        /// <remarks>Inlined into the node's caller: one call a node instead of two, on every call that builds its tree. A node with a
        /// definition has no place of its own: what reads it reads the definition, here as in the program, so an expression has the
        /// program of the one without its wrappers.</remarks>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal void HashStructure(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            if (HasDefinition || operands.Enters(this, out int first))
                HashNode(ref h, operands);
            else
                h.Add(NDExprNodeTag.MetBefore, first);
        }

        /// <summary>One node's part of <see cref="HashStructure"/>: its tag and settings, then its operands in
        /// <see cref="BindArrays"/>'s order.</summary>
        /// <param name="h">The running structural hash.</param>
        /// <param name="operands">The operand collector.</param>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal virtual void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            NDExprStack.Descend();   // the walk counts its visits for that, and this node is none
            Definition.HashStructure(ref h, operands);
        }

        /// <summary>
        /// Is this (possibly unbound) tree structurally identical to <paramref name="bound"/>, a tree whose
        /// array leaves are already <see cref="InputNode"/>s? Same node kinds, ops, literal values (by
        /// bits), reduction settings, call targets, and the same operand for every array leaf — the
        /// condition under which a compiled program of <paramref name="bound"/> is correct for this tree.
        /// </summary>
        /// <param name="bound">The cached program's bound tree.</param>
        /// <param name="operands">The operand list collected by <see cref="HashStructure"/> over THIS tree, whose
        /// <see cref="NDExprOperandScratch.Revisits"/> are the cached tree's too.</param>
        /// <returns>True when a program compiled for <paramref name="bound"/> computes exactly this tree: the same nodes, read by
        /// the same others.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal bool StructureEquals(NDExpr bound, NDExprOperandScratch operands)
            => !HasDefinition && operands.WasCompared() || NodeEquals(bound, operands);

        /// <summary>One node's part of <see cref="StructureEquals"/>: its kind and settings, then its operands in
        /// <see cref="BindArrays"/>'s order.</summary>
        /// <param name="bound">The cached tree's node at this place.</param>
        /// <param name="operands">The operand list of this tree.</param>
        /// <returns>True when the two are the same node over equal operands.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal virtual bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            NDExprStack.Descend();   // (as in HashNode)
            return Definition.StructureEquals(bound, operands);
        }
    }

    public sealed partial class InputNode
    {
        // Both kinds of leaf hash as the number of their first visit, so the hash cannot tell Input(0) from the first embedded
        // array: the binding check asks the tree what it holds (NDExprContent.Input).
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
            => h.Add(IsCarried ? NDExprNodeTag.Carried : NDExprNodeTag.Input, operands.IndexOrAdd(_index));

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is InputNode o && o.IsCarried == IsCarried && operands.IndexOf(_index) == o._index;
    }

    public sealed partial class ArrayNode
    {
        // An array leaf IS the input its binding would produce: hash the dedup index, not the array.
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
            => h.Add(NDExprNodeTag.Input, operands.IndexOrAdd(_array));

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is InputNode { IsCarried: false } o && operands.IndexOf(_array) == o.Index;
    }

    public sealed partial class ConstNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            // What a compile knows of the literal: how it is typed, and either which of the evaluation's numbers it is, with what
            // all the values it may have there have in common, or the value itself by its BITS, for the IL holds it: 0.0 and -0.0,
            // or two NaN payloads, are different programs. The kernel key writes the same (WriteNode).
            int number = _isOfTheFormula ? -1 : IsNumbered ? _number : operands.NumberOf(_value);
            h.Add(NDExprNodeTag.Const, (long)Kind | (long)Own << 8 | (long)_cast << 16 | (long)_value.RangeClass << 24 | (number < 0 ? 0 : 1L << 32));
            if (number < 0)
                _value.HashInto(ref h);
            else
                h.Add((ulong)number);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not ConstNode o || o.Kind != Kind || o.Own != Own || o._cast != _cast)
                return false;
            if (o._number < 0)
                return o._value.Equals(_value) && (_isOfTheFormula || operands.IndexOf(_value) < 0);
            return !_isOfTheFormula && o._value.RangeClass == _value.RangeClass && (IsNumbered ? o._number == _number : operands.Has(_value, o._number));
        }
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Binary, (long)_op | (_exponentStandsStill ? 1L << 16 : 0));
            _left.HashStructure(ref h, operands);
            _right.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is BinaryNode o && o._op == _op && o._exponentStandsStill == _exponentStandsStill
               && _left.StructureEquals(o._left, operands)
               && _right.StructureEquals(o._right, operands);
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Unary, (long)_op);
            _child.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is UnaryNode o && o._op == _op && _child.StructureEquals(o._child, operands);
    }

    public sealed partial class CastNode
    {
        /// <summary>
        /// Folds this cast into the structural hash: the target's type code and, for a text target, its descriptor's own
        /// hash (<c>Cast(x, "U5")</c> and <c>Cast(x, "U3")</c> share the lane but their stages cast to different widths), then
        /// the child.
        /// </summary>
        /// <param name="h">The running structural hash.</param>
        /// <param name="operands">The operand scratch the leaves record their slots in.</param>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            // The TARGET dtype is part of the program identity — Cast(x, f4) and Cast(x, i4) are
            // different kernels, so it must fold into the hash (like ReduceNode's kind/ddof).
            h.Add(NDExprNodeTag.Cast, (long)_target);
            if (_textTarget is not null)
                h.Add((ulong)(uint)_textTarget.GetHashCode());
            _child.HashStructure(ref h, operands);
        }

        /// <summary>
        /// Whether <paramref name="bound"/> (a cached bound tree) has this node's structure: a cast to the same target —
        /// the same descriptor for a text target (NumPy's dtype equality: class, width, NA object) — over a structurally
        /// equal child. A hash hit is only trusted after this check.
        /// </summary>
        /// <param name="bound">The cached bound tree's node at this position.</param>
        /// <param name="operands">The operand scratch the leaves compare their slots through.</param>
        /// <returns>True when the structures match node for node.</returns>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is CastNode o && o._target == _target && Equals(o._textTarget, _textTarget)
               && _child.StructureEquals(o._child, operands);
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            // The decimals count is part of the program identity — round(x,2) and round(x,-1) compile
            // different kernels (different f, different op order), so it must fold into the hash.
            h.Add(NDExprNodeTag.Round, (long)_decimals);
            _child.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is RoundNode o && o._decimals == _decimals && _child.StructureEquals(o._child, operands);
    }

    public sealed partial class ComparisonNode
    {
        /// <summary>
        /// Folds this node into the structural hash: the comparison and what of its form decides an answer (a function, an operator
        /// and a truth test lower differently over text, so they must not share a cached program), then both children.
        /// </summary>
        /// <param name="h">The running structural hash.</param>
        /// <param name="operands">The operand scratch the leaves record their slots in.</param>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Comparison, (long)_op | (AnswersWithoutLoop ? 1L << 8 : 0) | (IsTruthTest ? 1L << 9 : 0));
            _left.HashStructure(ref h, operands);
            _right.HashStructure(ref h, operands);
        }

        /// <summary>
        /// Whether <paramref name="bound"/> (a cached bound tree) has this node's structure: a comparison of the same op, of forms with
        /// one answer, over structurally equal children. A hash hit is only trusted after this check.
        /// </summary>
        /// <param name="bound">The cached bound tree's node at this position.</param>
        /// <param name="operands">The operand scratch the leaves compare their slots through.</param>
        /// <returns>True when the structures match node for node.</returns>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is ComparisonNode o && o._op == _op && o.AnswersWithoutLoop == AnswersWithoutLoop && o.IsTruthTest == IsTruthTest
               && _left.StructureEquals(o._left, operands)
               && _right.StructureEquals(o._right, operands);
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.MinMax, _isMin ? 1 : 0);
            _left.HashStructure(ref h, operands);
            _right.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is MinMaxNode o && o._isMin == _isMin
               && _left.StructureEquals(o._left, operands)
               && _right.StructureEquals(o._right, operands);
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Where, (long)_dtype);
            _cond.HashStructure(ref h, operands);
            _a.HashStructure(ref h, operands);
            _b.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is WhereNode o && o._dtype == _dtype
               && _cond.StructureEquals(o._cond, operands)
               && _a.StructureEquals(o._a, operands)
               && _b.StructureEquals(o._b, operands);
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Logical, (long)_op);
            _left.HashStructure(ref h, operands);
            _right.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is LogicalNode o && o._op == _op
               && _left.StructureEquals(o._left, operands)
               && _right.StructureEquals(o._right, operands);
    }

    public sealed partial class CallNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            // The emitted IL is decided by the kind, the method and which of the evaluation's objects it is called on: the
            // number of the object and not the object, so that two closures of one lambda share a program. The number is taken
            // before the arguments, as binding takes it.
            h.Add(NDExprNodeTag.Call, (long)_kind);
            h.Add(_signature.Hash);
            h.Add((ulong)(_callee is null ? _number : operands.NumberOf(_callee)));
            h.Add((ulong)_args.Length);
            for (int i = 0; i < _args.Length; i++)
                _args[i].HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not CallNode o || o._kind != _kind || o._number != (_callee is null ? _number : operands.IndexOf(_callee))
                || o._args.Length != _args.Length
                || !ReferenceEquals(o._calleeType, _calleeType)
                || !string.Equals(o._signature.Id, _signature.Id, StringComparison.Ordinal))
                return false;
            for (int i = 0; i < _args.Length; i++)
                if (!_args[i].StructureEquals(o._args[i], operands))
                    return false;
            return true;
        }
    }

    public sealed partial class ReduceNode
    {
        /// <summary>Folds the reduction into the structural hash: the kind, the reduced expression, then every argument.</summary>
        /// <param name="h">The hasher.</param>
        /// <param name="operands">The walk's operand numbering.</param>
        /// <remarks>
        ///     The arguments are read by the HOST per evaluation (flat vs axis path, output shape, the function's keywords), so
        ///     two roots that differ only there must be two programs even though the child kernel is shared. The NaN-family mark
        ///     (NanSum / NanProd over their replacement) lowers differently over text from a user's own
        ///     <c>Sum(Where(IsNaN(x), 0, x))</c> — np.nansum against the statements — so the two must not share one either.
        ///     The child before the arguments' expressions: BindArrays' order, which numbers the arrays.
        /// </remarks>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Reduce, (long)_kind);
            h.Add(_nanFamily ? 1UL : 0UL);
            _child.HashStructure(ref h, operands);
            _args.HashStructure(ref h, operands);
        }

        /// <summary>Whether a cached bound node is this reduction: the same kind, mark, child and arguments.</summary>
        /// <param name="bound">The bound node.</param>
        /// <param name="operands">The walk's operand numbering.</param>
        /// <returns>True when they agree.</returns>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is ReduceNode o && o._kind == _kind && o._nanFamily == _nanFamily
               && _child.StructureEquals(o._child, operands) && _args.StructureEquals(o._args, operands);
    }

    public sealed partial class WeightedAverageNode
    {
        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            // Axis / keepdims are read by the HOST per evaluation (flat vs axis path, output shape), so
            // two averages that differ only there must be two programs. Values THEN weights — the
            // BindArrays child order, so an ArrayNode hashes as the operand index it will bind to.
            h.Add(NDExprNodeTag.WeightedAverage, _axis is { } ax ? (uint)ax.GetHashCode() : long.MinValue);
            h.Add(_keepdims ? 1UL : 0UL);
            _values.HashStructure(ref h, operands);
            _weights.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is WeightedAverageNode o && Nullable.Equals(o._axis, _axis) && o._keepdims == _keepdims
               && _values.StructureEquals(o._values, operands)
               && _weights.StructureEquals(o._weights, operands);
    }
}
