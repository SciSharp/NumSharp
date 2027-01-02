using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection.Emit;
using System.Text;

// =============================================================================
// NDExpr.Shifts.cs — an element's neighbours (NDExpr.Shift)
// =============================================================================
//
// A difference, a stencil, a filter over the last few samples: an element needs the ones beside it. In NumPy these are slices, and
// whoever writes them works out which slice goes with which:
//
//     x[1:] - x[:-1]                                       x - NDExpr.Shift(x, 1)
//     (x[2:] - x[:-2]) / (2 * h)                           (NDExpr.Shift(x, -1) - NDExpr.Shift(x, 1)) / (2 * h)
//     b0 * x[2:] + b1 * x[1:-1] + b2 * x[:-2]              b0 * x + b1 * NDExpr.Shift(x, 1) + b2 * NDExpr.Shift(x, 2)
//
// Shift(x, 1) is np.roll(x, 1) that does not wrap around: at i stands x[i - 1]. Where there is nothing to read there is no result. The
// elementwise expression around it is computed at the places at which everything it reads exists, whatever operand it is, so its
// result is as much shorter as the slices are. (With a fill nothing is left out: a function over whole arrays, at the end of this file.)
//
// So a shift is no loop of its own. A program over an expression with shifts holds the same expression over VIEWS of its operands
// (NDExprShifts), one for each distance at which an operand is read, and the kernel is the ordinary fused one, in vectors. Which part
// of an operand a view shows depends on the lengths, so every call makes its views.
//
// WHAT IS SHORTENED TOGETHER is a region: the elementwise nodes around a shift, up to a reduction, a function over whole arrays or the
// root. Sum(x - Shift(x, 1)) sums n - 1 differences, and x - Mean(Shift(x, 1)) has n elements. What a reduction gives is a value like
// an operand, which the region may read and shorten too. It has to be there first, so such a tree becomes statements before anything
// else (ToEvaluateFirst), and what is left of it reads arrays only. A value that calls a delegate and is read shifted is one of them:
// it is computed once for each of its own elements, as `v = f(x); v[1:] - v[:-1]` does.
//
// A VALUE WITH A SHIFT IN IT is no such operand. The array of v = tanh(x - Shift(x, 1)) lacks the first place, and the x beside it in
// v * x does not: evaluated first, for the sake of another statement that reads v too, it no longer fits. Where nothing beside it has the
// axis, as in v / Sum(v), it may be there first. Anywhere else it is computed in place (OnlyInPlace).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     An operand as it stands some places further along an axis (<see cref="NDExpr.Shift"/> without a fill). Only a program build
    ///     ever sees it: <see cref="NDExprShifts"/> puts views in its place.
    /// </summary>
    public sealed class ShiftNode : NDExpr
    {
        /// <summary>What is read.</summary>
        public NDExpr Child { get; }

        /// <summary>How many places further on it stands; negative for back.</summary>
        public long By { get; }

        /// <summary>The axis of <see cref="Child"/>; negative from the last one.</summary>
        public int Axis { get; }

        /// <summary>Builds the node.</summary>
        /// <param name="child">What is read.</param>
        /// <param name="by">How many places further on it stands.</param>
        /// <param name="axis">The axis.</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        public ShiftNode(NDExpr child, long by, int axis = -1)
        {
            Child = Reads(child, "x");
            By = by;
            Axis = axis;
            Is(NDExprContent.Shift);
        }

        /// <inheritdoc/>
        public override int OperandCount => 1;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index == 0 ? Child : base.OperandAt(index);

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types) => false;

        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var child = Child.InferType(inputTypes, nodeTypes);
            ResolveChild(Child, child, child.Own, nodeTypes);
            return NDExprTypeInfo.Strong(nodeTypes[this] = child.Own);
        }

        /// <summary>The refusal of a kernel over this node.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private static NotSupportedException NoKernel()
            => new("NDExpr.Shift reads its operand at another place than the others, so it has no element-wise kernel. Evaluate the expression with np.evaluate, which runs the kernel over views of the operands.");

        /// <inheritdoc/>
        /// <exception cref="NotSupportedException">Always: a raw kernel (<see cref="NDExpr.Compile(NPTypeCode[], NPTypeCode, string)"/>) has
        ///     no arrays to view.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw NoKernel();

        /// <inheritdoc/>
        /// <exception cref="NotSupportedException">Always (see <see cref="EmitScalar"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => throw NoKernel();

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Shift, Axis);
            h.Add((ulong)By);
            Child.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is ShiftNode other && other.By == By && other.Axis == Axis && Child.StructureEquals(other.Child, operands);

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Shift[").Append(By).Append(',').Append(Axis).Append("](");
            nodes.Write(Child);
            sb.Append(')');
        }

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => WriteCall(formula, Child, By, Axis, null);

        /// <summary>Writes the call that makes a shift: NumPy has no function that the text could name.</summary>
        /// <param name="formula">Receives the text.</param>
        /// <param name="child">What is read.</param>
        /// <param name="by">How many places further on it stands.</param>
        /// <param name="axis">The axis.</param>
        /// <param name="fill">What stands where there is nothing to read, or null.</param>
        internal static void WriteCall(NDExprFormula formula, NDExpr child, long by, int axis, NDExpr fill)
        {
            formula.Write("NDExpr.Shift(");
            formula.Argument(child);
            formula.Write(", " + by.ToString(CultureInfo.InvariantCulture));
            if (axis != -1)
                formula.Keyword("axis", axis.ToString(CultureInfo.InvariantCulture));
            formula.Keyword("fill", fill);
            formula.Write(")");
        }

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var child = Child.BindArrays(ctx);
            return ReferenceEquals(child, Child) ? this : new ShiftNode(child, By, Axis);
        }

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: the shifts are taken out of a tree before anything else is done with
        ///     it.</exception>
        internal override NDExprLowered LowerNode(NDExprTextLowering ctx) => throw new InvalidOperationException("a shift is still in the tree.");
    }

    /// <summary>
    ///     An expression with shifts as one without, over views of its operands (see the file header). Immutable, part of a program.
    /// </summary>
    internal sealed class NDExprShifts
    {
        /// <summary>The expression, over the views in the order of <see cref="Over"/>.</summary>
        internal readonly NDExpr Tree;

        private readonly Move[] _moves;
        private readonly View[] _views;
        private readonly int[][] _regions;   // the views of each region that has a shift in it
        private NDExprStatementOperand _operand;

        /// <summary><see cref="Tree"/> as the operand of a statement; made when one first asks.</summary>
        internal NDExprStatementOperand Operand => _operand ??= NDExprStatementOperand.Of(Tree);

        /// <summary>A shift.</summary>
        /// <param name="By">How many places further on its operand stands.</param>
        /// <param name="Axis">The axis of its operand.</param>
        /// <param name="Inputs">The inputs that the operand reads: the longest shape among them says how many axes it has.</param>
        private sealed record Move(long By, int Axis, int[] Inputs);

        /// <summary>An operand at a distance.</summary>
        /// <param name="Input">The input.</param>
        /// <param name="Moves">The shifts it is read through, by number.</param>
        private sealed record View(int Input, int[] Moves);

        /// <summary>Stores the parts; only <see cref="Of"/> takes an expression apart.</summary>
        /// <param name="tree">The expression over the views.</param>
        /// <param name="moves">The shifts.</param>
        /// <param name="views">The views.</param>
        /// <param name="regions">The views of each region.</param>
        private NDExprShifts(NDExpr tree, Move[] moves, View[] views, int[][] regions)
        {
            Tree = tree;
            _moves = moves;
            _views = views;
            _regions = regions;
        }

        /// <summary>Whether an expression has a shift in it.</summary>
        /// <param name="tree">The expression.</param>
        /// <returns>True when one of its nodes is.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        ///     (<see cref="NDExprStack"/>).</exception>
        internal static bool AreIn(NDExpr tree) => !tree.EveryNode(static node => node is not ShiftNode);

        /// <summary>Whether a node takes its operands whole, so that each of them is an expression of its own.</summary>
        /// <param name="node">The node.</param>
        /// <returns>True for a reduction and a function over whole arrays.</returns>
        private static bool IsWhole(NDExpr node) => node is ReduceNode or WeightedAverageNode or ArrayFunctionNode;

        /// <summary>
        ///     The parts of an expression that have to be arrays before its shifts can be views: what a reduction or a function over whole
        ///     arrays inside it gives, and a value that calls a delegate and is read shifted.
        /// </summary>
        /// <param name="root">The expression, bound.</param>
        /// <returns>The nodes, none of them a part of another, and never the root.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        ///     (<see cref="NDExprStack"/>).</exception>
        internal static HashSet<NDExpr> ToEvaluateFirst(NDExpr root)
        {
            var values = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            // Each node, as it is read in place and as it is read shifted.
            var met = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var metShifted = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            VisitOperands(root, isShifted: false);
            return values;

            void VisitOperands(NDExpr node, bool isShifted)
            {
                for (int i = 0; i < node.OperandCount; i++)
                    Visit(node.OperandAt(i), isShifted || node is ShiftNode);
            }

            void Visit(NDExpr node, bool isShifted)
            {
                NDExprStack.Descend();
                if (node.IsLeaf)
                    return;
                // (A delegate over shifted operands is shortened with them. It is called again where it is read at two distances.)
                if (IsWhole(node) || isShifted && node is CallNode && !AreIn(node))
                    values.Add(node);
                else if ((isShifted ? metShifted : met).Add(node))
                    VisitOperands(node, isShifted);
            }
        }

        /// <summary>What <see cref="OnlyInPlace(IReadOnlyList{NDExpr}, Func{NDExpr, int, Shape?})"/> knows of an axis that is counted from the
        ///     front, without a shape to count in. The others are negative, from the last one.</summary>
        private const int SomeAxis = 0;

        /// <summary>
        ///     The values that cannot be evaluated once for all that read them, because a shift in them shortens what stands beside them as
        ///     well. For whoever has to know before the shapes of what is computed are: a program over several expressions, and an evaluation
        ///     over a class of arrays, which takes an expression apart itself.
        /// </summary>
        /// <param name="root">The expression, or a tuple of several.</param>
        /// <param name="shapeOf">The shape of a leaf, <c>()</c> for a number, or null where that is not known.</param>
        /// <returns>The values, or null when there are none. More than have to be: what is computed is taken to have every axis, unless it is
        ///     one number.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        ///     (<see cref="NDExprStack"/>).</exception>
        internal static HashSet<NDExpr> OnlyInPlace(NDExpr root, Func<NDExpr, Shape?> shapeOf)
        {
            if (!root.Holds(NDExprContent.Shift))
                return null;
            var order = NDExprSharedNodes.OperandsFirst(root, out _);
            // One number, which is repeated along every axis: an operation on numbers, or a reduction over all axes. (A function over whole
            // arrays may make an array of a number.)
            var numbers = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            foreach (var node in order)
                if (node is ReduceNode { Axis: null } or WeightedAverageNode { Axis: null } || node is not ArrayFunctionNode && ReadsNumbersOnly(node))
                    numbers.Add(node);
            return OnlyInPlace(order, (node, _) => node.IsLeaf ? shapeOf(node) : numbers.Contains(node) ? (Shape?)Shape.NewScalar() : null);

            bool ReadsNumbersOnly(NDExpr node)
            {
                for (int k = 0; k < node.OperandCount; k++)
                    if (node.OperandAt(k) is var operand && !(operand.IsLeaf ? shapeOf(operand) is { size: 1 } : numbers.Contains(operand)))
                        return false;
                return true;
            }
        }

        /// <summary>
        ///     The values that have to be computed where they are read, because a shift in them shortens what stands beside them as well. As an
        ///     array, which another statement could share, <c>v = tanh(x - Shift(x, 1))</c> has one element less than the x of <c>v * x</c>.
        /// </summary>
        /// <param name="nodes">The computed nodes of an expression, each after what it reads, the root last.</param>
        /// <param name="shapeOf">Asked for a node with its number in <paramref name="nodes"/>, or for a leaf with -1: the shape of its value
        ///     before anything is cut off, or null where that is not known.</param>
        /// <returns>The values, or null when there are none. The others with a shift in them may be evaluated first.</returns>
        /// <remarks>
        ///     <para>One that stands alone may be: <c>v / Sum(v)</c> and <c>Where(v > 0, v, 0)</c> read nothing else that has the axis of the
        ///         shift. It may be read further on in its own direction too, as in <c>v * Shift(v, 1)</c>, the product of two returns: v lacks
        ///         the first place and the product the first two. Against it, places come back. <c>Shift(v, -1)</c> has as many elements as v,
        ///         and over an array of v it would have one less.</para>
        ///     <para>That is found region by region, readers first. A value stands alone when every way from the region's root to something with
        ///         the axis leads through it: when nothing that was read before the value stands behind it in the order. So each node is looked
        ///         at once for every region that reads it, as often as the evaluation of the regions looks at it.</para>
        /// </remarks>
        internal static HashSet<NDExpr> OnlyInPlace(IReadOnlyList<NDExpr> nodes, Func<NDExpr, int, Shape?> shapeOf)
        {
            const int nobody = -1;   // the reader of a region's root, the number of a leaf, and what no node of the order stands behind
            int n = nodes.Count;
            var numbers = new NDExprNodeMap<int>();
            var axes = new List<int>();      // the axes that something is shifted along
            var along = new int[n];          // per node: which of them, when it is a shift
            for (int i = 0; i < n; i++)
            {
                numbers.Set(nodes[i], i);
                along[i] = nobody;
                if (nodes[i] is not ShiftNode { By: not 0 } shift)
                    continue;
                // (An axis that the operand does not have is refused when the shift is evaluated.)
                int axis = shift.Axis < 0 ? shift.Axis : shapeOf(shift.Child, NumberOf(shift.Child)) is { } shape ? shift.Axis - shape.NDim : SomeAxis;
                along[i] = axes.IndexOf(axis);
                if (along[i] < 0)
                {
                    along[i] = axes.Count;
                    axes.Add(axis);
                }
            }

            int width = axes.Count;
            if (width == 0)
                return null;

            // Per node with a shift in it and per axis: how far on the arrays are read that it is computed from, the least and the most. What
            // it is shortened by.
            var nothing = (Least: long.MaxValue, Most: long.MinValue);
            var isOpen = new bool[n];
            var within = new (long Least, long Most)[n * width];
            Array.Fill(within, nothing);
            for (int i = 0; i < n; i++)
            {
                if (IsApart(nodes[i]))
                    continue;   // what it gives is an array like any other
                isOpen[i] = along[i] >= 0;
                for (int k = 0; k < nodes[i].OperandCount; k++)
                    isOpen[i] |= NumberOf(nodes[i].OperandAt(k)) is >= 0 and var number && isOpen[number];
                for (int k = 0; k < nodes[i].OperandCount && isOpen[i]; k++)
                {
                    var operand = nodes[i].OperandAt(k);
                    int number = NumberOf(operand);
                    for (int a = 0; a < width; a++)
                        if (number >= 0 && isOpen[number])
                            Extend(ref within[i * width + a], Moved(within[number * width + a], i, a));
                        else if (ReadsAnArray(operand))
                            Extend(ref within[i * width + a], Moved((0, 0), i, a));
                }
            }

            HashSet<NDExpr> found = null;
            var region = new PriorityQueue<int, int>();   // its nodes with a shift in them that are still to be looked at, readers first
            var readIn = new int[n];                      // per node: the number of the latest region that reads it
            var read = new (long Least, long Most)[n * width];   // per node and axis: how far on this region reads its value
            var furthest = new int[width];                // per axis: the furthest node in the order that has it, of all read so far
            int regions = 0;
            for (int i = n - 1; i >= 0; i--)
            {
                var node = nodes[i];
                if (!IsApart(node))
                {
                    if (i == n - 1)
                        Walk(new[] { node });
                    continue;
                }

                // (See Of: the operands of a scan are read side by side.)
                var together = new List<NDExpr>();
                for (int k = 0; k < node.OperandCount; k++)
                    if (node is ArrayFunctionNode function && function.Function.ReadsTogether(k, node.OperandCount))
                        together.Add(node.OperandAt(k));
                    else
                        Walk(new[] { node.OperandAt(k) });
                Walk(together);
            }

            return found;

            static bool IsApart(NDExpr node) => IsWhole(node) || node is TupleNode;

            // Numbered inputs in a program and the caller's arrays in an expression that is none yet, or what a function over whole arrays
            // gives, which may have been made of a number (BroadcastTo).
            static bool ReadsAnArray(NDExpr node) => node.Holds(NDExprContent.Input | NDExprContent.Array | NDExprContent.ArrayFunction);

            int NumberOf(NDExpr node) => !node.IsLeaf && numbers.TryGet(node, out int number) ? number : nobody;

            void Walk(IReadOnlyList<NDExpr> roots)
            {
                regions++;
                Array.Fill(furthest, n);
                foreach (var root in roots)
                    Read(root, nobody);
                while (region.TryDequeue(out int i, out _))
                {
                    if (StandsBesideSomething(i))
                        (found ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(nodes[i]);
                    for (int k = 0; k < nodes[i].OperandCount; k++)
                        Read(nodes[i].OperandAt(k), i);
                }
            }

            void Read(NDExpr operand, int reader)
            {
                if (!ReadsAnArray(operand))
                    return;   // a literal is everywhere
                int number = NumberOf(operand);
                if (number >= 0 && !isOpen[number])
                    number = nobody;   // an array of it has every place: like an operand
                else if (number >= 0 && readIn[number] != regions)
                {
                    readIn[number] = regions;
                    Array.Fill(read, nothing, number * width, width);
                    region.Enqueue(number, -number);
                }

                var shape = shapeOf(operand, NumberOf(operand));
                for (int a = 0; a < width; a++)
                {
                    var at = reader < 0 ? (0, 0) : Moved(read[reader * width + a], reader, a);
                    bool isShifted = at != (0, 0);
                    if (number >= 0)
                    {
                        Extend(ref read[number * width + a], at);
                        isShifted |= IsShortened(within[number * width + a]);
                    }

                    // One without the axis is repeated along it, and shortens the rest only from another place.
                    if (isShifted || shape is not { } known || Has(known, axes[a]))
                        furthest[a] = Math.Min(furthest[a], number);
                }
            }

            bool StandsBesideSomething(int i)
            {
                bool isShifted = false, isShortened = false;
                for (int a = 0; a < width; a++)
                {
                    var (least, most) = within[i * width + a];
                    var at = read[i * width + a];
                    isShifted |= at != (0, 0);
                    if (!IsShortened((least, most)))
                        continue;
                    isShortened = true;
                    if (furthest[a] < i)
                        return true;
                    // The two add up when they go the same way: shortened by one and read one further on is two. Against each other they do not.
                    if (most > 0 && at.Most < 0 || most < 0 && at.Most > 0 || least < 0 && at.Least > 0 || least > 0 && at.Least < 0)
                        return true;
                }

                // (Two shifts may be along one axis where one of them is counted from the front.)
                return isShifted && isShortened && axes.Contains(SomeAxis);
            }

            static bool IsShortened((long Least, long Most) by) => by.Least < 0 || by.Most > 0;

            static bool Has(in Shape shape, int axis) => axis == SomeAxis ? shape.size != 1 : shape.NDim + axis is >= 0 and var own && own < shape.NDim && shape.dimensions[own] != 1;

            // The distances of what a node reads, given those of the node: further on by its own shift.
            (long Least, long Most) Moved((long Least, long Most) by, int node, int axis)
                => along[node] == axis && by != nothing ? (Further(by.Least, ((ShiftNode)nodes[node]).By), Further(by.Most, ((ShiftNode)nodes[node]).By)) : by;

            static void Extend(ref (long Least, long Most) all, (long Least, long Most) more)
                => all = (Math.Min(all.Least, more.Least), Math.Max(all.Most, more.Most));
        }

        /// <summary>Adds a shift to a distance.</summary>
        /// <param name="by">The distance.</param>
        /// <param name="shift">The shift.</param>
        /// <returns>The sum, no further than any array reaches: a shift may be as far as a number can say.</returns>
        private static long Further(long by, long shift)
        {
            const long far = 1L << 60;
            return Math.Clamp(by + Math.Clamp(shift, -far, far), -far, far);
        }

        /// <summary>Takes the shifts out of an expression.</summary>
        /// <param name="root">The expression, bound, whose parts of <see cref="ToEvaluateFirst"/> are inputs.</param>
        /// <returns>The expression over views.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        ///     (<see cref="NDExprStack"/>).</exception>
        internal static NDExprShifts Of(NDExpr root)
        {
            var moves = new List<Move>();
            var views = new List<View>();
            var regions = new List<List<int>>();
            // Per region and set of shifts: the pass that copies what is read there.
            var passes = new List<(int Region, int[] Moves, NDExprBindContext Pass)>();
            var numbers = new Dictionary<ShiftNode, int>(ReferenceEqualityComparer.Instance);

            NDExpr tree;
            if (!IsWhole(root))
                tree = Read(root, NewRegion(), Array.Empty<int>());
            else if (root is ArrayFunctionNode function)
            {
                // The operands of a scan are read side by side, element by element; those of any other function are not.
                int together = -1;
                var own = new NDExpr[function.OperandCount];
                for (int i = 0; i < own.Length; i++)
                    own[i] = Read(function.OperandAt(i), !function.Function.ReadsTogether(i, own.Length) ? NewRegion() : together < 0 ? together = NewRegion() : together, Array.Empty<int>());
                tree = function.Over(own);
            }
            else
                tree = root.BindNode(new NDExprBindContext
                {
                    NodeInstead = operand => Read(operand, NewRegion(), Array.Empty<int>()),
                    InputRewrite = leaf => ViewOf(leaf.Index, NewRegion(), Array.Empty<int>()),
                });
            return new NDExprShifts(tree, moves.ToArray(), views.ToArray(), regions.FindAll(region => region.Exists(view => views[view].Moves.Length != 0)).ConvertAll(region => region.ToArray()).ToArray());

            int NewRegion()
            {
                regions.Add(new List<int>());
                return regions.Count - 1;
            }

            // A part of a region, as it is read through some shifts.
            NDExpr Read(NDExpr node, int region, int[] through)
            {
                foreach (var known in passes)
                    if (known.Region == region && known.Moves.AsSpan().SequenceEqual(through))
                        return node.BindArrays(known.Pass);
                var pass = new NDExprBindContext
                {
                    NodeInstead = inner => inner is ShiftNode shift ? Read(shift.Child, region, With(through, NumberOf(shift))) : null,
                    InputRewrite = leaf => ViewOf(leaf.Index, region, through),
                };
                passes.Add((region, through, pass));
                return node.BindArrays(pass);
            }

            static int[] With(int[] through, int move)
            {
                var more = new int[through.Length + 1];
                through.CopyTo(more, 0);
                more[^1] = move;
                Array.Sort(more);   // their order says nothing
                return more;
            }

            int NumberOf(ShiftNode shift)
            {
                if (!numbers.TryGetValue(shift, out int number))
                {
                    var inputs = new SortedSet<int>();
                    shift.Child.EveryNode(node =>
                    {
                        if (node is InputNode leaf)
                            inputs.Add(leaf.Index);
                        return true;
                    });
                    numbers.Add(shift, number = moves.Count);
                    moves.Add(new Move(shift.By, shift.Axis, new List<int>(inputs).ToArray()));
                }

                return number;
            }

            NDExpr ViewOf(int input, int region, int[] through)
            {
                foreach (int known in regions[region])
                    if (views[known].Input == input && views[known].Moves.AsSpan().SequenceEqual(through))
                        return NDExpr.Input(known);
                regions[region].Add(views.Count);
                views.Add(new View(input, through));
                return NDExpr.Input(views.Count - 1);
            }
        }

        /// <summary>The arrays that <see cref="Tree"/> reads in a call.</summary>
        /// <param name="inputs">The call's inputs.</param>
        /// <returns>For each view an array over the memory of its input, or the input itself where it is read whole. The caller disposes the
        ///     ones that are no inputs.</returns>
        /// <exception cref="AxisError">A shift's operand does not have its axis.</exception>
        /// <exception cref="IncorrectShapeException">The operands of a region do not broadcast.</exception>
        internal NDArray[] Over(NDArray[] inputs)
        {
            // The axis of each shift, counted from the last one: what is read beside its operand may have more in front.
            var axes = new int[_moves.Length];
            for (int m = 0; m < axes.Length; m++)
            {
                int nd = 0;
                foreach (int input in _moves[m].Inputs)
                    nd = Math.Max(nd, inputs[input].ndim);
                axes[m] = Shape.check_and_adjust_axis(nd, _moves[m].Axis) - nd;
            }

            var result = Array.ConvertAll(_views, view => inputs[view.Input]);
            foreach (var region in _regions)
            {
                var shapes = Array.ConvertAll(region, view => inputs[_views[view].Input].Shape);
                if (!DefaultEngine.TryBroadcast(shapes, out var whole))
                    throw DefaultEngine.OperandsDoNotBroadcast(shapes);
                for (int axis = -whole.NDim; axis < 0; axis++)
                {
                    // Everything exists from the largest shift on, and as far from the end as the smallest one reaches back.
                    long first = 0, back = 0, length = whole.dimensions[whole.NDim + axis];
                    foreach (int view in region)
                    {
                        long by = ShiftOf(_views[view], axes, axis);
                        first = Math.Max(first, by);
                        back = Math.Max(back, -by);
                    }

                    if (first == 0 && back == 0)
                        continue;
                    long count = Math.Max(0, length - first - back);
                    foreach (int view in region)
                    {
                        var array = result[view];
                        int own = array.ndim + axis;
                        // One that has not the axis, or a single element that is repeated along it, is the same at every place.
                        if (own < 0 || inputs[_views[view].Input].Shape.dimensions[own] != length)
                            continue;
                        long from = count == 0 ? 0 : first - ShiftOf(_views[view], axes, axis);
                        result[view] = NDArray.SliceAlongAxis(array, own, from, from + count);
                        if (!ReferenceEquals(array, inputs[_views[view].Input]))
                            array.Dispose();
                    }
                }
            }

            return result;
        }

        /// <summary>How far on a view stands along an axis.</summary>
        /// <param name="view">The view.</param>
        /// <param name="axes">The axis of each shift.</param>
        /// <param name="axis">The axis, from the last one.</param>
        /// <returns>The sum of the shifts along it, no further than any array reaches.</returns>
        private long ShiftOf(View view, int[] axes, int axis)
        {
            const long far = 1L << 60;
            long by = 0;
            foreach (int move in view.Moves)
                if (axes[move] == axis)
                    by = Math.Clamp(by + Math.Clamp(_moves[move].By, -far, far), -far, far);
            return by;
        }
    }

    public sealed partial class NDExprProgram
    {
        /// <summary>The expression over views of its operands when it has shifts (NDExpr.Shifts.cs), or null. Such a program computes
        ///     nothing itself.</summary>
        internal readonly NDExprShifts Shifts;

        /// <summary>Builds the program of an expression with shifts.</summary>
        /// <param name="bound">The expression, bound, with equal parts merged.</param>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isParam">Per input, whether it is a hoisted 0-d parameter; null for none.</param>
        /// <param name="kernels">How the kernels are compiled.</param>
        /// <param name="isText">Whether it is over text.</param>
        /// <returns>A program that evaluates some parts first, or one over views.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        ///     (<see cref="NDExprStack"/>).</exception>
        private static NDExprProgram BuildShifted(NDExpr bound, NPTypeCode[] inputTypes, bool[] isParam, NDExprKernels kernels, bool isText)
        {
            // Where an operand stands has no part in its dtype.
            Dictionary<NDExpr, NPTypeCode> types = null;
            var result = isText
                ? NDExprTextPlan.Lower(bound.BindArrays(new NDExprBindContext { NodeRewrite = static (_, node) => (node as ShiftNode)?.Child }), inputTypes).ResolveResultType()
                : bound.ResolveNumPyTypes(inputTypes, out types, isParam);
            var first = NDExprShifts.ToEvaluateFirst(bound);
            return first.Count != 0
                ? new NDExprProgram(bound, inputTypes, isParam, kernels, null, result, reduce: null, statementPlan: NDExprStatementPlan.EvaluatingFirst(bound, inputTypes.Length, first, types))
                : new NDExprProgram(bound, inputTypes, isParam, kernels, null, result, reduce: null, shifts: NDExprShifts.Of(bound));
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary><c>NDExpr.Shift</c> with a fill: every element some places further along an axis, and the fill where there is
        ///     none.</summary>
        private sealed class NDExprShifted : NDExprArrayFunction
        {
            /// <summary>How many places further on the elements stand; negative for back.</summary>
            public long Offset { get; }

            /// <summary>The axis.</summary>
            public int Axis { get; }

            /// <summary>Stores the settings.</summary>
            /// <param name="by">How many places further on the elements stand.</param>
            /// <param name="axis">The axis.</param>
            public NDExprShifted(long by, int axis) : base("Shift", string.Create(CultureInfo.InvariantCulture, $"{by},{axis}"))
            {
                Offset = by;
                Axis = axis;
            }

            /// <inheritdoc/>
            internal override bool IsNumSharpsOwn => true;

            /// <inheritdoc/>
            /// <remarks>That of <c>np.where(there, x, fill)</c>: a number for the fill takes the operand's dtype, and a NaN beside integers makes
            ///     float64.</remarks>
            internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands)
                => operands[0].Own == NPTypeCode.String || operands[1].Own == NPTypeCode.String ? NPTypeCode.String : NDExprTypeRules.PromoteMixed(operands[0], operands[1]);

            /// <inheritdoc/>
            internal override bool TryShapeOver(Shape[] operands, out Shape result)
            {
                result = operands[0];
                return Axis >= -result.NDim && Axis < result.NDim
                    && DefaultEngine.TryBroadcast(operands, out var joint) && joint.dimensions.AsSpan().SequenceEqual(result.dimensions);
            }

            /// <inheritdoc/>
            /// <exception cref="StringComputationNotSupportedException">An operand is text.</exception>
            /// <exception cref="AxisError">The operand does not have the axis.</exception>
            /// <exception cref="OverflowError">The fill is an integer that the operand's dtype does not hold.</exception>
            /// <exception cref="IncorrectShapeException">A fill that is an array does not go into the operand's shape.</exception>
            internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            {
                NDArray x = operands[0], fill = operands[1];
                if (x.typecode == NPTypeCode.String || fill.typecode == NPTypeCode.String)
                    throw new StringComputationNotSupportedException("NDExpr.Shift fills arrays of numbers, and one of its operands is text. Without a fill it reads text too.");
                int axis = Shape.check_and_adjust_axis(x.ndim, Axis);
                long length = x.Shape.dimensions[axis], by = Math.Clamp(Offset, -length, length), gap = Math.Abs(by);
                var type = NDExprTypeRules.PromoteMixed(NDExprTypeInfo.Strong(x.typecode), fill.WasPythonLiteral ? NDExprTypeInfo.OfLiteral(fill.typecode) : NDExprTypeInfo.Strong(fill.typecode));
                using var literal = fill.WasPythonLiteral ? Number(fill) : null;
                fill = literal ?? fill;
                var result = engine.NewArray(type, Shape.NpyIterOutputShape((long[])x.Shape.dimensions.Clone(), new[] { x.Shape }), fillZeros: false);
                if (by > 0)
                {
                    Copy(gap, length, x, axis, 0);
                    Fill(0, gap);
                }
                else
                {
                    Copy(0, length - gap, x, axis, gap);
                    Fill(length - gap, length);
                }

                return result;

                // A C# number as an array of the result's dtype. It is packed as np.copyto packs one: a cast would let every value through.
                unsafe NDArray Number(NDArray number)
                {
                    byte* element = stackalloc byte[ReductionInitial.SlotBytes];
                    UnmanagedStorage.TryCopytoUnsafeScalarElement(number, type, new Span<byte>(element, ReductionInitial.SlotBytes));
                    var packed = engine.NewArray(type, Shape.NewScalar(), fillZeros: false);
                    Buffer.MemoryCopy(element, (byte*)packed.Address, packed.dtypesize, packed.dtypesize);
                    return packed;
                }

                // The elements of the result between two places, from those of another array.
                void Copy(long start, long stop, NDArray from, int sourceAxis, long first)
                {
                    using var target = NDArray.SliceAlongAxis(result, axis, start, stop);
                    using var source = NDArray.SliceAlongAxis(from, sourceAxis, first, first + stop - start);
                    UnmanagedStorage.Copyto(target, source, NPY_CASTING.NPY_UNSAFE_CASTING);
                }

                void Fill(long start, long stop)
                {
                    int own = fill.ndim - (result.ndim - axis);
                    if (own >= 0 && fill.Shape.dimensions[own] == length && length != 1)
                    {
                        Copy(start, stop, fill, own, start);   // the fill's own elements at these places
                        return;
                    }

                    using var target = NDArray.SliceAlongAxis(result, axis, start, stop);
                    UnmanagedStorage.Copyto(target, fill, NPY_CASTING.NPY_UNSAFE_CASTING);
                }
            }

            /// <inheritdoc/>
            internal override void Write(NDExprFormula formula, NDExpr[] operands) => ShiftNode.WriteCall(formula, operands[0], Offset, Axis, operands[1]);
        }

        /// <summary>
        ///     An operand as it stands some places further along an axis, for formulas over neighbours: <c>x - Shift(x, 1)</c> is
        ///     np.diff(x).
        /// </summary>
        /// <param name="x">
        ///     What is read, an array or an expression.
        ///     <code>
        ///     // The slope at each point from its two neighbours, NumPy's (x[2:] - x[:-2]) / (2 * h), and a five-point Laplacian.
        ///     var slope = np.evaluate((NDExpr.Shift(x, -1) - NDExpr.Shift(x, 1)) / (2 * h));
        ///     var laplacian = np.evaluate(NDExpr.Shift(u, 1, 0) + NDExpr.Shift(u, -1, 0) + NDExpr.Shift(u, 1, 1) + NDExpr.Shift(u, -1, 1) - 4 * (NDExpr)u);
        ///     </code>
        /// </param>
        /// <param name="shift">How many places further on, as np.roll counts: <c>Shift(x, 1)</c> has <c>x[i - 1]</c> at <c>i</c>, and
        ///     <c>Shift(x, -1)</c> has <c>x[i + 1]</c>.</param>
        /// <param name="axis">The axis of <paramref name="x"/>, the last one by default.</param>
        /// <param name="fill">What stands where <paramref name="x"/> has no element: a number, or an array that broadcasts with it. Left out,
        ///     there is no result at such a place.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>
        ///     <para>
        ///         Without a fill the whole elementwise expression around the shift is computed only at the places at which everything it reads
        ///         exists, so its result is shorter: by one element for <c>x - Shift(x, 1)</c>, by two for the slope above. Every operand is
        ///         shortened with it, also one that is not shifted; do not slice them. A reduction ends the expression: <c>Mean(x - Shift(x,
        ///         1))</c> is one number. It costs nothing, for each operand is read through views, and the kernel runs in vectors.
        ///     </para>
        ///     <para>
        ///         With a fill the result is as long as <paramref name="x"/>. The shifted array is computed first, an array more. Its dtype is
        ///         that of both together: a NaN beside integers makes float64.
        ///     </para>
        /// </remarks>
        public static NDExpr Shift(NDExpr x, long shift, int axis = -1, NDExpr fill = null)
            => fill is null ? new ShiftNode(x, shift, axis) : new ArrayFunctionNode(new NDExprShifted(shift, axis), x ?? throw new ArgumentNullException(nameof(x)), fill);
    }
}
