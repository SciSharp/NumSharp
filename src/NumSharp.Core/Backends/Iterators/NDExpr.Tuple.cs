using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Text;
using System.Threading;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Tuple.cs — several expressions evaluated in one call
// =============================================================================
//
// One step of an optimizer makes three arrays from the same four:
//
//     m = b1 * m + (1 - b1) * g;  v = b2 * v + (1 - b2) * g * g;  p = p - step * m / (sqrt(v) + eps)
//
// Three evaluations fetch g from memory twice, and compute the new m and v a second time for p. np.evaluate(new[] { m, v, p }) is one
// call of all three. A TUPLE stands over the expressions while they are compiled, so everything that looks at one expression looks at
// them together: an array that two of them read is one operand, equal parts of two are one node (NDExpr.EqualNodes.cs), a value that
// calls a delegate is computed once (NDExpr.Statements.cs), a reduction that two read is evaluated once.
//
// The elementwise expressions among them run in one PASS. Each is a piece with the kernel it would have alone, and so is every value
// that several pieces read (NDExprParts.CompileTuple). The pieces run one after the other over blocks of elements that stay in the
// first-level cache (NDExprBlockLoop): an array that all of them read is fetched from memory once, and a piece that reads another's
// result reads it where that one has just written it. No kernel has two outputs, so none had to be taught anything.
//
// What is no loop over elements (a reduction, a function over whole arrays, a leaf), or may stop in the middle of one (a delegate, an
// integer power), is evaluated BY ITSELF. So is everything when the shapes of a call do not go together. Either way each result is, bit
// for bit, what np.evaluate gives for that expression alone, from the arrays as they were before the call: DefaultEngine.Evaluate.Tuple.cs
// sees to the arrays that are written into meanwhile.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     Several expressions as one: the root that an evaluation of several puts over them. It computes nothing and no caller ever has
    ///     one; the passes over a tree go through it to all of its expressions.
    /// </summary>
    internal sealed partial class TupleNode : NDExpr
    {
        private readonly NDExpr[] _items;

        /// <summary>Puts expressions together.</summary>
        /// <param name="items">The expressions; the node keeps the array.</param>
        /// <exception cref="ArgumentNullException">One is null.</exception>
        internal TupleNode(NDExpr[] items)
        {
            foreach (var item in items)
                Reads(item, "exprs");
            _items = items;
        }

        /// <inheritdoc/>
        public override int OperandCount => _items.Length;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => (uint)index < (uint)_items.Length ? _items[index] : base.OperandAt(index);

        /// <summary>Whether it stands over some expressions, the very same ones in their order.</summary>
        /// <param name="exprs">The expressions.</param>
        /// <returns>True when it does.</returns>
        internal bool IsOf(NDExpr[] exprs)
        {
            if (exprs.Length != _items.Length)
                return false;
            for (int i = 0; i < exprs.Length; i++)
                if (!ReferenceEquals(exprs[i], _items[i]))
                    return false;
            return true;
        }

        /// <summary>The expressions that no other one reads.</summary>
        /// <returns>The nodes. One that stands twice in the tuple is among them.</returns>
        /// <remarks>Such a one is evaluated by itself if a pass cannot have it, under its own rules about <c>out=</c>. One that others
        ///     read as well has to be there before them.</remarks>
        internal HashSet<NDExpr> ReadByNoOther()
        {
            var alone = new HashSet<NDExpr>(_items, ReferenceEqualityComparer.Instance);
            foreach (var node in NDExprSharedNodes.OperandsFirst(this, out _))
                for (int k = 0; k < node.OperandCount && !ReferenceEquals(node, this); k++)
                    alone.Remove(node.OperandAt(k));
            return alone;
        }

        private int[] _before;   // per place, the nearest one before it with the same expression, or -1

        /// <summary>The place before another one at which the same expression stands.</summary>
        /// <param name="item">A place.</param>
        /// <returns>The nearest such place, or -1, which it nearly always is.</returns>
        /// <remarks>Listed once per program. To look for it in every call takes time with the square of the expressions, 10 ms for the
        ///     gradients of 3,000 weights.</remarks>
        internal int SameBefore(int item)
        {
            var before = Volatile.Read(ref _before);
            if (before is null)
            {
                // Two threads may both list them, to the same effect.
                before = new int[_items.Length];
                var latest = new Dictionary<NDExpr, int>(ReferenceEqualityComparer.Instance);
                for (int i = 0; i < before.Length; i++)
                {
                    before[i] = latest.TryGetValue(_items[i], out int at) ? at : -1;
                    latest[_items[i]] = i;
                }

                Volatile.Write(ref _before, before);
            }

            return before[item];
        }

        /// <inheritdoc/>
        /// <remarks>It has no shape, and any shapes go together under it.</remarks>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = Shape.NewScalar();
            return true;
        }

        /// <inheritdoc/>
        /// <remarks>Each has a dtype of its own; the tuple has none.</remarks>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            foreach (var item in _items)
            {
                var type = item.InferType(inputTypes, nodeTypes);
                ResolveChild(item, type, type.Own, nodeTypes);   // a literal and nothing else is the number as an array
            }

            return NDExprTypeInfo.Strong(nodeTypes[this] = NPTypeCode.Empty);
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types) => false;

        /// <inheritdoc/>
        internal override int VectorWork(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => 0;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: its expressions have kernels, it has none.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw NoKernel();

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="EmitScalar"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => throw NoKernel();

        /// <summary>The refusal of a kernel over this node: a defect of the caller.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private static InvalidOperationException NoKernel() => new("a tuple of expressions is computed by the kernels of its expressions.");

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Tuple, _items.Length);
            foreach (var item in _items)
                item.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not TupleNode other || other._items.Length != _items.Length)
                return false;
            for (int i = 0; i < _items.Length; i++)
                if (!_items[i].StructureEquals(other._items[i], operands))
                    return false;
            return true;
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Tuple(");
            for (int i = 0; i < _items.Length; i++)
            {
                if (i > 0)
                    sb.Append(',');
                nodes.Write(_items[i]);
            }

            sb.Append(')');
        }

        /// <inheritdoc/>
        /// <remarks>Python's tuple of the statements.</remarks>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write("(");
            for (int i = 0; i < _items.Length; i++)
            {
                if (i > 0)
                    formula.Write(", ");
                formula.Alone(_items[i]);
            }

            formula.Write(_items.Length == 1 ? ",)" : ")");
        }

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var items = new NDExpr[_items.Length];
            bool same = true;
            for (int i = 0; i < items.Length; i++)
                same &= ReferenceEquals(items[i] = _items[i].BindArrays(ctx), _items[i]);
            return same ? this : new TupleNode(items);
        }

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: expressions over text are evaluated one by one.</exception>
        internal override NDExprLowered LowerNode(NDExprTextLowering ctx) => throw NoKernel();
    }

    /// <summary>
    ///     How the expressions of a tuple are evaluated: which of them in one pass, and which by themselves. Immutable but for what it
    ///     works out on first use, and shared by the calls of its program.
    /// </summary>
    internal sealed class NDExprTuplePlan
    {
        /// <summary>The expressions, over the program's inputs.</summary>
        internal readonly NDExpr[] Items;

        /// <summary>Per expression, which output of the pass it is; -1 for one that is evaluated by itself. Two that are one node are
        ///     one output.</summary>
        internal readonly int[] Output;

        /// <summary>Per output, the expression.</summary>
        internal readonly NDExpr[] Outputs;

        /// <summary>Per output, its dtype.</summary>
        internal readonly NPTypeCode[] Types;

        /// <summary>The outputs as a tuple of their own, over the inputs that they read; null when the program is that tuple, and when
        ///     there is no pass.</summary>
        internal readonly NDExprPart Pass;

        private readonly NPTypeCode[] _inputTypes;
        private readonly bool[] _isParam;
        private readonly Lone[] _lone;
        private Groups _groups;   // of the last call whose results had different shapes

        /// <summary>One output as a program over the inputs that it reads, of which only the description is asked: its shape and the
        ///     memory order of its result.</summary>
        /// <param name="Inputs">The inputs of the tuple behind the program's.</param>
        /// <param name="Program">The program, without a kernel.</param>
        internal sealed record Lone(int[] Inputs, NDExprProgram Program)
        {
            /// <summary>The arrays it reads, out of the tuple's.</summary>
            /// <param name="inputs">The tuple's inputs.</param>
            /// <returns>Its inputs.</returns>
            internal NDArray[] Of(NDArray[] inputs) => Array.ConvertAll(Inputs, i => inputs[i]);
        }

        /// <summary>
        ///     Outputs of one shape that read an array in common, as the new value and the two averages of one weight do: each such group is
        ///     a pass of its own when a call's results have several shapes. Immutable but for what it works out on first use.
        /// </summary>
        internal sealed class Groups
        {
            /// <summary>Per output, a number for its shape (<see cref="GroupsOf"/>): what the groups were made for.</summary>
            internal readonly int[] Shapes;

            /// <summary>Per output, its group; -1 for one that is evaluated by itself.</summary>
            internal readonly int[] Of;

            /// <summary>Per group, its outputs as a tuple over the inputs that they read.</summary>
            internal readonly NDExprPart[] Parts;

            /// <summary>Per group and expression of the call, which output of the group's pass it is, or -1.</summary>
            internal readonly int[][] Output;

            /// <summary>Per input of the program, the last group that reads it, or -1.</summary>
            internal readonly int[] LastReader;

            /// <summary>Makes the groups.</summary>
            /// <param name="plan">The plan.</param>
            /// <param name="shapes">Per output, a number for its shape, or -1.</param>
            internal Groups(NDExprTuplePlan plan, int[] shapes)
            {
                Shapes = shapes;
                Of = new int[shapes.Length];
                Array.Fill(Of, -1);
                // An output joins the ones of its shape that read one of its arrays. (A number that everything reads, a learning rate, joins
                // nothing: a pass over arrays that have nothing to do with each other saves no work and reads from more places.)
                var parent = new int[shapes.Length];
                var readers = new Dictionary<(int Input, int Shape), int>();
                for (int k = 0; k < shapes.Length; k++)
                {
                    parent[k] = k;
                    if (shapes[k] < 0)
                        continue;
                    foreach (int input in plan.Describe(k).Inputs)
                        if (plan._isParam?[input] != true && !readers.TryAdd((input, shapes[k]), k))
                            parent[Root(k)] = Root(readers[(input, shapes[k])]);
                }

                var members = new Dictionary<int, List<int>>();
                for (int k = 0; k < shapes.Length; k++)
                    if (shapes[k] >= 0)
                        (members.TryGetValue(Root(k), out var own) ? own : members[Root(k)] = new List<int>()).Add(k);
                var parts = new List<NDExprPart>();
                var output = new List<int[]>();
                LastReader = new int[plan._inputTypes.Length];
                Array.Fill(LastReader, -1);
                foreach (var own in members.Values)
                {
                    if (own.Count < 2)
                        continue;   // it shares nothing
                    var part = NDExprPart.Of(new TupleNode(own.ConvertAll(k => plan.Outputs[k]).ToArray()));
                    foreach (int input in part.Inputs)
                        LastReader[input] = parts.Count;
                    foreach (int k in own)
                        Of[k] = parts.Count;
                    output.Add(Array.ConvertAll(plan.Output, k => k < 0 ? -1 : own.IndexOf(k)));
                    parts.Add(part);
                }

                Parts = parts.ToArray();
                Output = output.ToArray();

                int Root(int k)
                {
                    while (parent[k] != k)
                        k = parent[k] = parent[parent[k]];
                    return k;
                }
            }
        }

        /// <summary>
        ///     The groups of outputs that a call whose results have several shapes can compute in one pass each.
        /// </summary>
        /// <param name="shapes">Per output, a number for the shape of its result: the same for outputs of one shape, numbered as they come, so
        ///     that calls that differ only in the sizes ask for the same groups. -1 for one that has to be evaluated by itself. Not to be
        ///     changed afterwards.</param>
        /// <returns>The groups, of two outputs or more each; those of the last call when its results had shapes alike.</returns>
        internal Groups GroupsOf(int[] shapes)
        {
            // Two threads may both make them, to the same effect.
            if (_groups is { } last && last.Shapes.AsSpan().SequenceEqual(shapes))
                return last;
            return _groups = new Groups(this, shapes);
        }

        /// <summary>Whether all of them run in one pass, which is the program's own kernel.</summary>
        internal bool IsOnePass => Outputs.Length == Items.Length;

        /// <summary>Stores a plan.</summary>
        /// <param name="items">The expressions.</param>
        /// <param name="output">Per expression its output, or -1.</param>
        /// <param name="outputs">Per output its expression.</param>
        /// <param name="types">Per output its dtype.</param>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        private NDExprTuplePlan(NDExpr[] items, int[] output, NDExpr[] outputs, NPTypeCode[] types, NPTypeCode[] inputTypes, bool[] isParam)
        {
            Items = items;
            Output = output;
            Outputs = outputs;
            Types = types;
            _inputTypes = inputTypes;
            _isParam = isParam;
            _lone = new Lone[outputs.Length];
            if (outputs.Length > 0 && !IsOnePass)
                Pass = NDExprPart.Of(new TupleNode(outputs));
        }

        /// <summary>Decides how the expressions of a tuple are evaluated.</summary>
        /// <param name="tuple">The tuple, bound, without anything that runs as a statement before its kernels.</param>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table; null for expressions over text, which are typed when they run.</param>
        /// <returns>The plan. Fewer than two expressions that fit a pass share nothing, so they are evaluated by themselves too.</returns>
        internal static NDExprTuplePlan Of(TupleNode tuple, NPTypeCode[] inputTypes, bool[] isParam, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            var items = new NDExpr[tuple.OperandCount];
            var output = new int[items.Length];
            var outputs = new List<NDExpr>();
            var number = new Dictionary<NDExpr, int>(ReferenceEqualityComparer.Instance);
            var harmless = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var still = types is null ? null : NDExprStillValues.Of(tuple, isParam);
            for (int i = 0; i < items.Length; i++)
            {
                var item = items[i] = tuple.OperandAt(i);
                output[i] = -1;
                if (types is null || item.IsLeaf || still.Contains(item) || item is ReduceNode or WeightedAverageNode or ArrayFunctionNode
                    || IsForTheEngine(item, isParam, types) || MayStop(item, types, harmless))
                    continue;
                if (number.TryAdd(item, outputs.Count))
                    outputs.Add(item);
                output[i] = number[item];
            }

            if (outputs.Count < 2)
            {
                outputs.Clear();
                Array.Fill(output, -1);
            }

            return new NDExprTuplePlan(items, output, outputs.ToArray(), outputs.ConvertAll(item => types[item]).ToArray(), inputTypes, isParam);
        }

        /// <summary>Whether the evaluation of an expression may end in the middle: it runs the caller's code, or refuses some values.</summary>
        /// <param name="item">The expression.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <param name="harmless">Nodes of which this is known not to be so, with all they read; receives this expression's when it is not
        ///     so. Who asks for many expressions hands one set to all of them: those of a network hold the same nodes.</param>
        /// <param name="done">Nodes that are there before it is evaluated, with all they read; null for none.</param>
        /// <returns>True when it does. In a pass with others its exception would come before the one that NumPy's statements come to
        ///     first, and two delegates would be called in turns.</returns>
        internal static bool MayStop(NDExpr item, IReadOnlyDictionary<NDExpr, NPTypeCode> types, HashSet<NDExpr> harmless, Dictionary<NDExpr, int> done = null)
        {
            var met = new List<NDExpr>();
            var open = new Stack<NDExpr>();
            open.Push(item);
            while (open.TryPop(out var node))
            {
                if (done?.ContainsKey(node) == true || !harmless.Add(node))
                    continue;
                met.Add(node);
                if (node.Shows(types))
                {
                    // What was met on the way may be a reader of this node.
                    harmless.ExceptWith(met);
                    return true;
                }

                for (int k = 0; k < node.OperandCount; k++)
                    open.Push(node.OperandAt(k));
            }

            return false;
        }

        /// <summary>Whether an expression is one call that the engine answers itself, with bits that a fused kernel may not give.</summary>
        /// <param name="item">The expression.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="types">The typing pass's table.</param>
        /// <returns>True for np.fmax and np.fmin of floats (NDExpr.Statements.cs), and for a sum or a product of an array and a 0-d one, which
        ///     keeps NumPy's choice of two NaNs (<c>DefaultEngine.TryDelegateDirectSingleOp</c>). Whether an array has one element, which
        ///     is the same, only a call knows (<c>DefaultEngine.RepeatsANumber</c>).</returns>
        private static bool IsForTheEngine(NDExpr item, bool[] isParam, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
            => item is BinaryNode { Op: BinaryOp.FMax or BinaryOp.FMin } && types[item] is NPTypeCode.Single or NPTypeCode.Double
               || isParam is not null && item.AsDirectSingleOp() is { Kind: NDExprDirectKind.Binary } op && (isParam[op.Input0] || isParam[op.Input1])
                                      && DirectILKernelGenerator.HasNaNOperandOrder(op.BinOp, types[item]);

        /// <summary>An output as a program of its own, for the shape and the memory order of its result.</summary>
        /// <param name="output">The output.</param>
        /// <returns>The description, made on first use.</returns>
        internal Lone Describe(int output)
        {
            // Two threads may both make it, to the same effect.
            if (_lone[output] is { } known)
                return known;
            var part = NDExprPart.Of(Outputs[output]);
            return _lone[output] = new Lone(part.Inputs, NDExprProgram.ForItsDescription(part.Tree, Array.ConvertAll(part.Inputs, i => _inputTypes[i]),
                _isParam is null ? null : Array.ConvertAll(part.Inputs, i => _isParam[i]), Types[output]));
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>What <see cref="_asFirst"/> holds of an expression that was the first of several once.</summary>
        private static readonly object s_once = new();

        /// <summary>For the first of several expressions that are evaluated together again and again, a weak reference to their
        ///     tuple. A node with a definition has an <see cref="Extended"/> here, from its construction on, with room for it.</summary>
        private object _asFirst;

        /// <summary>The tuple of some expressions: the one of their last evaluation while it is there, which knows its program.</summary>
        /// <param name="exprs">The expressions, at least one, none of them null. The array stays the caller's.</param>
        /// <returns>The tuple.</returns>
        /// <remarks>The first expression refers to it weakly, or it would keep the arrays of the others as long as it lives. It does so
        ///     from the second time on: most expressions are built for one call, and such a reference has a handle and a finalizer.</remarks>
        internal static TupleNode TupleOf(NDExpr[] exprs)
        {
            var first = exprs[0];
            ref object asFirst = ref (first._asFirst is Extended own ? ref own.AsFirst : ref first._asFirst);
            // (Two threads may both store theirs, and one is forgotten.)
            var last = asFirst as WeakReference<TupleNode>;
            if (last is not null && last.TryGetTarget(out var known) && known.IsOf(exprs))
                return known;
            var tuple = new TupleNode((NDExpr[])exprs.Clone());
            if (last is not null)
                last.SetTarget(tuple);
            else
                asFirst = asFirst is null ? s_once : new WeakReference<TupleNode>(tuple);
            return tuple;
        }

        /// <summary>
        ///     Test hook: when set on the current thread, several expressions of one call are evaluated one by one. Neither way shows in an
        ///     answer.
        /// </summary>
        [ThreadStatic] internal static bool DisableTuplePass;

        /// <summary>Test hook: counts, on the current thread, the passes over several expressions: one for a call, or one for each group of
        ///     its results that have a shape and an array in common.</summary>
        [ThreadStatic] internal static int TuplePasses;

        /// <summary>Test hook: counts, on the current thread, the results that were computed into an array of the call's and copied into
        ///     their <c>out=</c> afterwards, because something else still read or wrote its memory. An answer does not show it.</summary>
        [ThreadStatic] internal static int TupleStandIns;
    }

    public sealed partial class NDExprProgram
    {
        /// <summary>
        /// The plan of a program over several expressions (NDExpr.Tuple.cs), or null for one expression. Its <see cref="Kernel"/>, when
        /// it has one, writes one output per expression, behind the inputs; every other route leaves such a program to
        /// <c>DefaultEngine.Evaluate(NDExpr[], ...)</c>.
        /// </summary>
        internal readonly NDExprTuplePlan Tuple;

        /// <summary>A program that says what the result of an expression will be and cannot compute it.</summary>
        /// <param name="tree">The expression, over numbered inputs.</param>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="resultType">The expression's dtype.</param>
        /// <returns>The program, without a kernel.</returns>
        internal static NDExprProgram ForItsDescription(NDExpr tree, NPTypeCode[] inputTypes, bool[] isParam, NPTypeCode resultType)
            => new(tree, inputTypes, isParam, NDExprKernels.Planned, null, resultType, reduce: null);

        /// <summary>Compiles several expressions together.</summary>
        /// <param name="tuple">The expressions, bound, with equal parts merged.</param>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="kernels">How the kernels are compiled.</param>
        /// <param name="isText">Whether one of them is over text, or has a shift: each is then a program of its own.</param>
        /// <param name="overScalars">Whether every input is a 0-d array.</param>
        /// <returns>The program.</returns>
        /// <exception cref="InsufficientExecutionStackException">One is too deep for this thread (<see cref="NDExprStack"/>).</exception>
        private static NDExprProgram BuildTuple(TupleNode tuple, NPTypeCode[] inputTypes, bool[] isParam, NDExprKernels kernels, bool isText, bool overScalars)
        {
            Dictionary<NDExpr, NPTypeCode> types = null;
            NDExprStatementPlan statements;
            if (isText)
            {
                // Each is a program of its own, typed when it runs. What concerns all of them is a delegate that two would call. Its value
                // is there before them, unless a shift shortens it together with what one of them reads beside it.
                var inPlace = !tuple.Holds(NDExprContent.Call) ? null
                    : NDExprShifts.OnlyInPlace(tuple, leaf => leaf is not InputNode input || isParam is not null && isParam[input.Index] ? (Shape?)Shape.NewScalar() : null);
                var once = NDExprSharedNodes.CallsReadByStatements(tuple, static node => node is TupleNode, inPlace);
                statements = once is null ? null : NDExprStatementPlan.EvaluatingFirst(tuple, inputTypes.Length, once, null);
            }
            else
            {
                var zeroD = isParam;
                if (overScalars && tuple.Holds(NDExprContent.Expands))
                    Array.Fill(zeroD = new bool[inputTypes.Length], true);
                tuple.ResolveNumPyTypes(inputTypes, out types, zeroD);
                statements = NDExprStatementPlan.TryLower(tuple, inputTypes, isParam, types);
            }

            if (statements is not null)
                return new NDExprProgram(tuple, inputTypes, isParam, kernels, null, NPTypeCode.Empty, reduce: null, statementPlan: statements)
                {
                    _sharedValuesListed = isText,   // nothing is known of the nodes that could be weighed
                };

            var plan = NDExprTuplePlan.Of(tuple, inputTypes, isParam, types);
            if (!plan.IsOnePass)
                return new NDExprProgram(tuple, inputTypes, isParam, kernels, null, NPTypeCode.Empty, reduce: null, tuple: plan);
            var kernel = tuple.CompileNumPy(inputTypes, isParam, out _, out var slots);
            return new NDExprProgram(tuple, inputTypes, isParam, kernels, kernel, NPTypeCode.Empty, reduce: null, steps: NDExprStepNodes.Of(tuple, types, isParam),
                literals: slots, tuple: plan);
        }
    }
}
