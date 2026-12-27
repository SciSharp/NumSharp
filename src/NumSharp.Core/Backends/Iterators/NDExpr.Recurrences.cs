using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection.Emit;
using System.Text;
using System.Threading;

// =============================================================================
// NDExpr.Recurrences.cs — an element that is computed from the one before it (NDExpr.Scan)
// =============================================================================
//
// A running average, a filter, compound interest, a counter that some elements reset: each element needs the result of the one before
// it. np.cumsum and the ufuncs' accumulate are such loops for one operation; for any other NumPy leaves a loop in Python:
//
//     prev = init                                          NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * x, init: 0)
//     for i in range(len(x)):
//         prev = y[i] = 0.9 * prev + 0.1 * x[i]
//
// To the passes over an expression a scan is a function over whole arrays (NDExpr.ArrayFunctions.cs): a statement that runs before
// what reads it. Its operands are what has a value before the loop starts: the arrays the body reads, a reduction or another scan in
// it, a value that does not depend on Prev and comes from a delegate or stands under the caller's own reverse rules, and init behind
// them. What is left of the body is over numbered inputs, one of which stands for the element before, and belongs to the function. Its
// numbers and delegates are the caller's, so an evaluation brings the function along as it brings a delegate
// (NDExprArrayFunction.IsBrought): a program knows the form of the body alone, and one that is written anew with another number for
// every call compiles nothing.
//
// THE DTYPE is the one the loop settles at. The first element is typed with init as it is, a number of C# included; the next ones with
// the dtype of a result, until that is the dtype of the result. So a number for init takes the dtype of the arrays (0 beside float32
// numbers is a float32 loop), a float64 array makes a float64 loop, and nothing the body computes is ever narrowed.
//
// The loop itself is DefaultEngine.Evaluate.Recurrences.cs.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The element before, in the body of a scan (<see cref="NDExpr.Prev"/>). <see cref="NDExprRecurrence"/> puts an input in its
    ///     place, so a pass that meets it has an expression without a scan around it.
    /// </summary>
    public sealed class PrevNode : NDExpr
    {
        /// <summary>The only one: it says nothing but where it stands.</summary>
        public static PrevNode Instance { get; } = new();

        /// <summary>Makes the leaf.</summary>
        private PrevNode() : base(NDExprContent.Nothing)
        {
        }

        /// <summary>The refusal of an expression that reads it outside of a scan.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private static InvalidOperationException Outside() => new("NDExpr.Prev is the element before, which only the body of NDExpr.Scan has.");

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types) => false;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: no scan is around it.</exception>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes) => throw Outside();

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="InferNode"/>).</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw Outside();

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="InferNode"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => throw Outside();

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands) => h.Add(NDExprNodeTag.Prev, 0);

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands) => bound is PrevNode;

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes) => sb.Append("Prev");

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Write("NDExpr.Prev");

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx) => this;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="InferNode"/>).</exception>
        internal override NDExprLowered LowerNode(NDExprTextLowering ctx) => throw Outside();
    }

    /// <summary>
    ///     <c>NDExpr.Scan</c>: a loop along an axis whose body reads the result it had for the element before (see the file header).
    /// </summary>
    internal sealed class NDExprRecurrence : NDExprArrayFunction
    {
        /// <summary>The body over numbered inputs, in the order it reads them first: <see cref="Carried"/> is the element before, the
        ///     others are the function's operands, less the last one, in their order.</summary>
        internal readonly NDExpr Body;

        /// <summary>The body as it was written, over arrays and <see cref="NDExpr.Prev"/>; null in the copy that the programs keep, which
        ///     outlives the arrays. A gradient by one of its nodes needs another division into operands and step
        ///     (NDExpr.Gradient.Scans.cs), and the numbered body does not say which node was which.</summary>
        internal readonly NDExpr Source;

        /// <summary>One leaf per step input. A reverse rule may reuse these but cannot invent a position.</summary>
        internal readonly InputNode[] StepInputs;

        /// <summary>The number of the input that is the element before.</summary>
        internal readonly int Carried;

        /// <summary>The axis, or null for all elements in row-major order.</summary>
        internal readonly int? Axis;

        private readonly NDExpr _bound;     // the body as the programs keep it: its numbers and delegates are numbered
        private NDExpr _overSteps;          // the body whose input Carried is an array like the others, made when a call first needs it
        private Typing _lastTyping;         // the last call's

        /// <summary>The dtype of the results for some operands.</summary>
        /// <param name="Operands">The operands' dtypes, init's behind them.</param>
        /// <param name="IsNumber">Whether init was a C# number, which takes the dtype of what it meets.</param>
        /// <param name="Type">The dtype.</param>
        private sealed record Typing(NPTypeCode[] Operands, bool IsNumber, NPTypeCode Type);

        /// <summary>Stores a scan.</summary>
        /// <param name="source">The body as it was written.</param>
        /// <param name="body">The body over numbered inputs.</param>
        /// <param name="carried">The input that is the element before.</param>
        /// <param name="axis">The axis, or null.</param>
        /// <param name="bound">The body without what an evaluation brings.</param>
        /// <param name="form">The text of <paramref name="bound"/>, which tells it from every other.</param>
        /// <param name="stepInputs">The numbered leaves of this step, including the carried value.</param>
        private NDExprRecurrence(NDExpr source, NDExpr body, int carried, int? axis, NDExpr bound, string form, InputNode[] stepInputs)
            : base("Scan", string.Create(CultureInfo.InvariantCulture, $"{axis}|{form}"))
        {
            Source = source;
            Body = body;
            StepInputs = stepInputs;
            Carried = carried;
            Axis = axis;
            _bound = bound;
        }

        /// <inheritdoc/>
        internal override bool IsNumSharpsOwn => true;

        /// <inheritdoc/>
        internal override bool IsBrought => true;

        /// <inheritdoc/>
        internal override bool ReadsTogether(int operand, int count) => operand < count - 1;   // all but init

        /// <summary>Whether the body runs the caller's own code for each element, which then sees the loop's order.</summary>
        internal bool CallsDelegates => Body.Holds(NDExprContent.Call);

        /// <inheritdoc/>
        internal override NDExprArrayFunction AsProgramsKnowIt() => Source is null ? this : new NDExprRecurrence(this);

        /// <summary>The copy of a scan that the programs keep: it can say what a scan of this form is, and cannot run.</summary>
        /// <param name="scan">The scan.</param>
        private NDExprRecurrence(NDExprRecurrence scan) : base(scan)
        {
            Body = _bound = scan._bound;
            StepInputs = scan.StepInputs;
            Carried = scan.Carried;
            Axis = scan.Axis;
        }

        /// <summary>The body as a loop over the elements of one step, for which the ones before are an array too.</summary>
        internal NDExpr BodyOverSteps
            => _overSteps ??= NDExprStack.WithRoom(() => Body.BindArrays(new NDExprBindContext { KeepsLeaves = true, LeafRewrite = leaf => leaf is InputNode { IsCarried: true } prev ? NDExpr.Input(prev.Index) : null }));

        /// <summary>Whether an expression is the body of a scan, whose elements have to be computed one after the other.</summary>
        /// <param name="tree">The expression, over numbered inputs.</param>
        /// <returns>True when it reads the element before.</returns>
        internal static bool IsBody(NDExpr tree) => !tree.EveryNode(static node => node is not InputNode { IsCarried: true });

        /// <summary>Takes a body apart: what has a value before the loop starts becomes an operand.</summary>
        /// <param name="body">The body.</param>
        /// <param name="init">The value before the first element.</param>
        /// <param name="axis">The axis, or null.</param>
        /// <param name="beside">Nodes of the body that are to be operands though the loop could compute them, or null. One that reads
        ///     <see cref="NDExpr.Prev"/> cannot be, and stays where it is.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentException">The body does not read <see cref="NDExpr.Prev"/>, or a function over whole arrays in it
        ///     does.</exception>
        internal static NDExpr Of(NDExpr body, NDExpr init, int? axis, ICollection<NDExpr> beside = null)
        {
            // Classify each subtree once, before any binding pass can move to a larger stack.
            var reads = new NDExprSharedNodes.PostOrder<(bool Prev, bool Text)>(static (node, operands) =>
            {
                bool prev = node is PrevNode, text = node is ArrayNode { Array.typecode: NPTypeCode.String };
                foreach (var operand in operands)
                {
                    prev |= operand.Prev;
                    text |= operand.Text;
                }
                return (prev, text);
            });
            if (!reads.Resolve(body).Prev)
                throw new ArgumentException("The body of a scan reads NDExpr.Prev, the element before. One that does not is evaluated as it is.", nameof(body));

            var operands = new List<NDExpr>();
            var known = new List<(NDExpr Leaf, int Input)>();
            var inputs = new List<InputNode>();
            int carried = -1;
            var context = new NDExprBindContext
            {
                KeepsLeaves = true,
                ScanLeaf = KnownLeaf,
                LeafRewrite = leaf =>
                {
                    if (leaf is ConstNode)
                        return null;   // a number stays with the body
                    if (KnownLeaf(leaf) is { } existing)
                        return existing;
                    if (leaf is PrevNode)
                    {
                        carried = inputs.Count;
                        return AddInput(isCarried: true);
                    }
                    known.Add((leaf, inputs.Count));
                    return Operand(leaf);
                },
                NodeInstead = node =>
                {
                    bool isWhole = node is ReduceNode or WeightedAverageNode or ArrayFunctionNode or StringsNode or ShiftNode;
                    var dependencies = reads[node];
                    if (dependencies.Prev)
                        return isWhole ? throw new ArgumentException("NDExpr.Prev is one element: a reduction, a shift or another function over whole arrays cannot read it.", nameof(body)) : null;
                    // A delegate is called once for each element of what it reads, in their order: a statement of its own.
                    // A condition over text is also computed before the loop. No kernel reads text.
                    // And so is a value under the caller's reverse rules: they get its whole gradient there, as everywhere, not a step's.
                    return isWhole || node.Holds(NDExprContent.Call) || dependencies.Text || node.HasRulesOfTheCaller || beside?.Contains(node) == true ? Operand(node) : null;
                },
            };
            var loop = NDExprStack.WithRoom(() => body.BindArrays(context));
            operands.Add(init);
            var (bound, form) = NDExpr.FormOf(loop.ExpandExtensions());
            return new ArrayFunctionNode(new NDExprRecurrence(body, loop, carried, axis, bound, form, inputs.ToArray()), operands.ToArray());

            NDExpr KnownLeaf(NDExpr leaf)
            {
                if (leaf is PrevNode)
                    return carried < 0 ? null : inputs[carried];
                foreach (var (other, input) in known)
                    if (IsTheSame(leaf, other))
                        return inputs[input];
                return null;
            }

            NDExpr Operand(NDExpr operand)
            {
                operands.Add(operand);
                return AddInput(isCarried: false);
            }

            InputNode AddInput(bool isCarried)
            {
                var input = new InputNode(inputs.Count, isCarried);
                inputs.Add(input);
                return input;
            }

            static bool IsTheSame(NDExpr a, NDExpr b) => a is ArrayNode one ? b is ArrayNode other && ReferenceEquals(one.Array, other.Array)
                : a is InputNode here && b is InputNode there && here.Index == there.Index;
        }

        /// <inheritdoc/>
        /// <remarks>A body that NumPy refuses is announced as float64. The scan itself refuses it when it runs, with the caller's own numbers
        ///     in the text, which a program does not have.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands)
        {
            // Text is refused when the scan runs too: what a stage gives is only announced here.
            if (Array.Exists(operands, operand => operand.Own == NPTypeCode.String))
                return NPTypeCode.String;
            try
            {
                return Settle(operands, operands[^1].IsWeak ? NumberLike(operands[^1]) : null);
            }
            catch (Exception e) when (e is not InsufficientExecutionStackException)
            {
                return NPTypeCode.Double;
            }
        }

        /// <summary>The dtype the loop settles at.</summary>
        /// <param name="operands">The operands' dtypes, init's last.</param>
        /// <param name="number">Init when it is a C# number, or one like it; else null.</param>
        /// <returns>The dtype.</returns>
        /// <exception cref="TypeError">A statement of the body has no loop for the dtypes, init does not go into the dtype of the results,
        ///     or the dtypes go round in a circle.</exception>
        /// <exception cref="OverflowError">A number of the body does not fit the integer dtype it has to take.</exception>
        private NPTypeCode Settle(NDExprTypeInfo[] operands, NDExpr number)
        {
            var init = operands[^1];
            var types = new NPTypeCode[operands.Length];
            for (int i = 0; i < types.Length; i++)
                types[i] = i == Carried ? init.Own : operands[i < Carried ? i : i - 1].Own;

            // The first element, with init as it is: a number has no dtype of its own, and neither has what is computed from numbers
            // alone, as in Python, where 0 * 0.5 is a float that takes the dtype of the array it is added to. (A cast of a number or a
            // delegate's value has one. The next step finds it: this one is only where the search begins.)
            var type = ResultOf(number is null ? Body : NDExprStack.WithRoom(() =>
            {
                var context = new NDExprBindContext { KeepsLeaves = true };
                context.LeafRewrite = leaf => leaf is InputNode { IsCarried: true } ? context.ForReader((ConstNode)number) : null;
                context.NodeRewrite = (original, node) => IsOfNumbers(node) ? NumberLike(NDExprTypeInfo.Strong(node.ResolveNumPyTypes(types, out _))) : null;
                return Body.BindArrays(context);
            }));
            // Each further one reads a result. A step widens the dtype or leaves it, and there are fifteen.
            for (int step = 0; ; step++)
            {
                types[Carried] = type;
                var next = ResultOf(Body);
                if (next == type)
                    break;
                if (step == 16)
                    throw new TypeError($"NDExpr.Scan: the dtype of the body does not settle: {(DType)type} gives {(DType)next}. Cast the body.");
                type = next;
            }

            if (!GoesInto(init, type))
                throw new TypeError($"NDExpr.Scan computes {(DType)type}, and its init, {(init.IsWeak ? "a number of dtype " : "")}{(DType)init.Own}, does not go into that according to the rule 'same_kind'. Cast one of the two.");
            return type;

            NPTypeCode ResultOf(NDExpr tree) => NDExprStack.WithRoom(() => tree.ExpandExtensions().ResolveNumPyTypes(types, out _));

            static bool IsOfNumbers(NDExpr node)
            {
                for (int i = 0; i < node.OperandCount; i++)
                    if (node.OperandAt(i) is not ConstNode { IsStrong: false })
                        return false;
                return true;
            }
        }

        /// <summary>Whether init may become the element before the first result.</summary>
        /// <param name="init">Init.</param>
        /// <param name="type">The dtype of the results.</param>
        /// <returns>True for what a same_kind cast takes; of a C# number its kind decides.</returns>
        private static bool GoesInto(in NDExprTypeInfo init, NPTypeCode type) => init.Weak switch
        {
            NDExprWeak.None => NDIterCasting.CanCast(init.Own, type, NPY_CASTING.NPY_SAME_KIND_CASTING),
            NDExprWeak.Bool => true,
            NDExprWeak.Int => type != NPTypeCode.Boolean,
            NDExprWeak.Float => type is NPTypeCode.Decimal or NPTypeCode.Complex || NDExprTypeRules.IsFloatKind(type),
            _ => type == NPTypeCode.Complex,
        };

        /// <summary>A C# number of a kind and a type, whose value says nothing.</summary>
        /// <param name="number">The kind and the type.</param>
        /// <returns>The literal.</returns>
        private static NDExpr NumberLike(in NDExprTypeInfo number) => number.Own switch
        {
            NPTypeCode.Boolean => NDExpr.Const(true),
            NPTypeCode.SByte => NDExpr.Const((sbyte)1),
            NPTypeCode.Byte => NDExpr.Const((byte)1),
            NPTypeCode.Int16 => NDExpr.Const((short)1),
            NPTypeCode.UInt16 => NDExpr.Const((ushort)1),
            NPTypeCode.UInt32 => NDExpr.Const(1u),
            NPTypeCode.UInt64 => NDExpr.Const(1ul),
            NPTypeCode.Single => NDExpr.Const(1f),
            NPTypeCode.Double => NDExpr.Const(1.0),
            NPTypeCode.Complex => NDExpr.Const(System.Numerics.Complex.One),
            _ => NDExpr.Const(1),
        };

        /// <summary>The dtype of the results over some arrays.</summary>
        /// <param name="operands">The function's operands.</param>
        /// <returns>The dtype.</returns>
        /// <exception cref="TypeError">See <see cref="Settle"/>.</exception>
        /// <exception cref="OverflowError">See <see cref="Settle"/>.</exception>
        /// <remarks>The dtypes a program was built for are only announced: a quantile of float32 numbers may come as float64. So a call asks
        ///     its own arrays, and an answer is kept for the next one. (Where init is a number, it is the same one for every call.)</remarks>
        internal NPTypeCode TypeOver(NDArray[] operands)
        {
            bool isNumber = operands[^1].WasPythonLiteral;
            if (Volatile.Read(ref _lastTyping) is { } last && last.IsNumber == isNumber && last.Operands.Length == operands.Length)
            {
                int i = 0;
                while (i < operands.Length && operands[i].typecode == last.Operands[i])
                    i++;
                if (i == operands.Length)
                    return last.Type;
            }

            var types = Array.ConvertAll(operands, operand => operand.typecode);
            var type = Settle(Array.ConvertAll(operands, operand => operand.WasPythonLiteral ? NDExprTypeInfo.OfLiteral(operand.typecode) : NDExprTypeInfo.Strong(operand.typecode)),
                isNumber ? NDExpr.OfArgument(operands[^1]) : null);
            Volatile.Write(ref _lastTyping, new Typing(types, isNumber, type));
            return type;
        }

        /// <inheritdoc/>
        /// <remarks>That of the body's operands together, or a row of all their elements. Init is one element, or one step of it, which has
        ///     to go into the shape without the axis.</remarks>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            if (!DefaultEngine.TryBroadcast(operands[..^1], out result))
                return false;
            if (result.NDim == 0)
                result = new Shape(1);   // np.cumsum(5) is [5]
            if (Axis is not { } axis)
            {
                result = new Shape(result.size);
                return operands[^1].size == 1;
            }

            if (axis < -result.NDim || axis >= result.NDim)
                return false;
            if (operands[^1].size == 1)
                return true;
            var step = DefaultEngine.WithoutAxis(result.dimensions, axis < 0 ? axis + result.NDim : axis);
            return DefaultEngine.TryBroadcast(new[] { new Shape(step, copy: false), operands[^1] }, out var joint) && joint.dimensions.AsSpan().SequenceEqual(step);
        }

        /// <inheritdoc/>
        /// <exception cref="Exception">Whatever <see cref="DefaultEngine.Scan"/> raises.</exception>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            => (engine as DefaultEngine ?? (DefaultEngine)TensorEngine.Default).Scan(this, operands);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("NDExpr.Scan(");
            formula.Argument(Body.BindArrays(new NDExprBindContext
            {
                KeepsLeaves = true,
                LeafRewrite = leaf => leaf is not InputNode input ? null : input.IsCarried ? PrevNode.Instance : operands[input.Index < Carried ? input.Index : input.Index - 1],
            }));
            formula.Write(", ");
            formula.Argument(operands[^1]);
            if (Axis is { } axis)
                formula.Keyword("axis", axis.ToString(CultureInfo.InvariantCulture));
            formula.Write(")");
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     In the body of <see cref="Scan"/>: the result for the element before, and init for the first one.
        /// </summary>
        /// <remarks>It has a meaning there only. An expression that reads it and is evaluated by itself is refused.</remarks>
        public static NDExpr Prev => PrevNode.Instance;

        /// <summary>
        ///     Elements that are computed from the one before them: a running average, a filter, a counter that some elements reset.
        /// </summary>
        /// <param name="body">
        ///     What gives an element, from <see cref="Prev"/> and the operands at its place.
        ///     <code>
        ///     // An exponential moving average, and a count of how long the signal has been above its threshold.
        ///     var average = np.evaluate(NDExpr.Scan(0.9 * NDExpr.Prev + 0.1 * (NDExpr)x, init: x[0]));
        ///     var run = np.evaluate(NDExpr.Scan(NDExpr.Where((NDExpr)x > threshold, NDExpr.Prev + 1, 0), init: 0));
        ///     </code>
        /// </param>
        /// <param name="init">What <see cref="Prev"/> is for the first element: a number, or an array with one value for each of the
        ///     rows that are scanned side by side (the shape of the result without <paramref name="axis"/>).</param>
        /// <param name="axis">The axis to go along; null for all elements in row-major order, as np.cumsum has it.</param>
        /// <returns>The node: a statement of the formula, whose value is there before what reads it. Its shape is that of the body's
        ///     operands together, or a row of all their elements.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="body"/> or <paramref name="init"/> is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="body"/> does not read <see cref="Prev"/>, or reduces it.</exception>
        /// <remarks>
        ///     <para>
        ///         NumPy has no such function: it is the loop <c>for i in range(n): prev = y[i] = body(prev, x[i])</c>. The dtype is the
        ///         one that loop settles at. A C# number for <paramref name="init"/> adopts the dtype it meets, an array has its own.
        ///     </para>
        ///     <para>
        ///         One element waits for the other, so along the last axis of a row-major array nothing is computed in vectors: an
        ///         average takes 1.6 ns an element, what its multiplication and addition take one after the other. Along another axis
        ///         the rows side by side are.
        ///     </para>
        /// </remarks>
        public static NDExpr Scan(NDExpr body, NDExpr init, int? axis = null)
        {
            if (body is null)
                throw new ArgumentNullException(nameof(body));
            if (init is null)
                throw new ArgumentNullException(nameof(init));
            return NDExprRecurrence.Of(body, init, axis);
        }

        /// <summary>Test hook: counts, on the current thread, the kernel calls of the scans. Which way a scan goes through memory shows in
        ///     nothing else but its time.</summary>
        [ThreadStatic] internal static long ScanCalls;

        /// <summary>An expression over numbered inputs without what an evaluation brings, and its form as text.</summary>
        /// <param name="tree">The expression.</param>
        /// <returns>The expression whose literals and delegates are numbered; and a text that two expressions share when they differ in
        ///     those alone.</returns>
        internal static (NDExpr Bound, string Form) FormOf(NDExpr tree)
        {
            return NDExprStack.WithRoom(() =>
            {
                var scratch = TakeScratch();
                try
                {
                    // The hash walk numbers the literals; the hash itself is not needed.
                    var h = NDExprStructureHasher.Create();
                    scratch.BeginHashing(tree);
                    tree.HashStructure(ref h, scratch);
                    var bound = tree.BindArrays(new NDExprBindContext { LiteralNumbers = scratch });
                    var text = new StringBuilder();
                    new NDExprSignature(text).Write(bound);
                    return (bound, text.ToString());
                }
                finally
                {
                    ReturnScratch(scratch);
                }
            });
        }
    }
}
