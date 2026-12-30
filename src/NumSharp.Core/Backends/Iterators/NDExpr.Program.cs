using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Threading;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Program.cs — the compiled program behind np.evaluate (ndexpr-evaluate.md Phase 3 + 6.1 + 3.3)
// =============================================================================
//
// np.evaluate used to redo, on EVERY call, everything that depends only on the tree and the
// operand dtypes: rebind the array leaves (a cloned tree), re-run the NEP50 typing pass (a
// reference-keyed Dictionary), rebuild the kernel's string cache key (a StringBuilder), and
// re-plan the vector emission — ~1.0 µs and ~3 KB of garbage per call at n = 8, three times the
// unfused chain's fixed cost, so every small-array call lost to the chain it replaces.
//
// A program is that dtype-dependent work done ONCE: the bound tree, the input dtype signature,
// the parameter mask (which 0-d inputs are hoisted into the kernel's aux block — NDExpr.Params.cs),
// the resolved result dtype and the compiled kernel (elementwise), or the reduction node with its
// lazily compiled flat / axis kernels. It holds NO NDArray — the inputs are resolved per root (the
// arrays the tree references, in binding order) and handed to the engine beside it — so one
// program serves every tree of the same structure over any arrays of the same dtypes and shape
// class.
//
// Two caches sit in front of Build:
//   • the per-root slot (NDExpr._resolved): a tree the caller hoisted or compiled is served with
//     no walk at all — the program and its input list come straight off the root (the parameter
//     mask is re-validated, since a 0-d array can be resized in place);
//   • the GLOBAL structural cache (NDExprProgramCache): the natural spelling
//     `np.evaluate((NDExpr)a * b + c)` inside a loop builds a NEW root every call, and used to
//     miss the per-root slot by construction. Its key is the tree's 64-bit structural hash
//     (NDExpr.Structure.cs) + the dtype signature + the parameter mask; a hit is VERIFIED node by
//     node against the cached program's bound tree before it is used, because a hash-only match
//     would run the wrong kernel. The natural spelling now costs two allocation-free walks over
//     the tree instead of a bind + typing + string key.
//
// Programs are immutable snapshots, so both caches are benign races: two threads racing on a
// fresh structure compile the same kernel (the kernel cache dedups it) and one of them wins.
//
// CompiledExpression (NDExpr.Compile) is the explicit handle over the same machinery — numexpr's
// NumExpr(expr) object: compile ahead of the hot loop, evaluate many times, and for the
// positional form pin ONE dtype signature (a call with other dtypes is an error, not a silent
// recompile).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// The dtype-dependent, array-independent half of an evaluation: bound tree, input signature,
    /// parameter mask, result dtype and kernel(s). Immutable after <see cref="Build"/> (the reduce
    /// kernels compile lazily but idempotently), shared across every root of the same structure,
    /// signature and mask.
    /// </summary>
    /// <remarks>Public as the parameter type of <see cref="TensorEngine.Evaluate(NDExprProgram, NDArray[], NDArray, in NDEvaluateOptions)"/>
    ///     only: outside NumSharp.dll it is an opaque handle an engine passes on (to <c>base</c>), with no member to read or
    ///     run.</remarks>
    public sealed partial class NDExprProgram
    {
        /// <summary>The tree with every array leaf rewritten to a positional <see cref="InputNode"/>.</summary>
        internal readonly NDExpr Bound;

        /// <summary>Every input's dtype (iterator operands AND parameters) in input (binding) order.</summary>
        internal readonly NPTypeCode[] InputTypes;

        /// <summary>
        /// Per input, whether it is a PARAMETER — a 0-d array the host copies into the kernel's aux
        /// block instead of streaming through the iterator (NDExpr.Params.cs). Null when no input is
        /// hoisted (the program then evaluates any shapes through the iterator).
        /// </summary>
        internal readonly bool[] IsParam;

        /// <summary>Number of hoisted parameters (0 when <see cref="IsParam"/> is null).</summary>
        private readonly int ParamCount;

        /// <summary>The places of the numbers that <see cref="Kernel"/> reads behind the parameters: the literals of the
        /// expression, whose values each evaluation brings (NDExpr.Literals.cs). Empty for a program without a kernel.</summary>
        private readonly NDExprLiteralSlot[] Literals;

        /// <summary>The slots of the aux block that <see cref="PackParams"/> fills and <see cref="Kernel"/> reads: the hoisted
        /// parameters and the literals. 0 when the kernel needs no block.</summary>
        internal readonly int AuxSlots;

        /// <summary>How it was compiled: anything but <see cref="NDExprKernels.Planned"/> is a test's (its own cache entry).</summary>
        internal readonly NDExprKernels Kernels;

        /// <summary>The fused elementwise kernel over the ITERATOR operands; null when the root is a reduction.</summary>
        internal readonly NDInnerLoopFunc Kernel;

        /// <summary>The tree's NumPy result dtype (the elementwise output, or the reduction's result).</summary>
        internal readonly NPTypeCode ResultType;

        /// <summary>The root reduction, or null for an elementwise tree.</summary>
        internal readonly ReduceNode Reduce;

        /// <summary>The root weighted average, or null when the root is elementwise or an ordinary reduction.</summary>
        internal readonly WeightedAverageNode Average;

        /// <summary>
        /// Phase 6.3 (NDExpr.DirectOp.cs): the engine-kernel delegation plan when the elementwise root is
        /// a SINGLE op over array leaves, or <c>default</c> (<see cref="NDExprDirectKind.None"/>) otherwise.
        /// A plain call (no out=/where=/dtype=/non-'K' order) over C-contiguous inputs bypasses the fused
        /// NDIter pass for that op's own whole-array kernel — bit-exact, lower fixed cost. Always None for a
        /// reduction/average program.
        /// </summary>
        internal readonly NDExprDirectOp DirectOp;

        /// <summary>
        /// The text half of a program whose inputs include text (S, U or StringDType; NDExpr.Text.cs): the stages that
        /// compute on text per call and the numeric remainder over their results, or null for a numeric program. A text
        /// program carries no kernel, reduction or average of its own — the remainder's program, resolved per call, does —
        /// so every route that reads those fields must first send a text program to its plan.
        /// </summary>
        internal readonly NDExprTextPlan TextPlan;

        /// <summary>
        /// The parts of a numeric program that run as NumPy statements of their own (NDExpr.Statements.cs): a float32 / float64
        /// fmax / fmin, and a delegate's value that NumPy computes once. Each runs per call over whole arrays, and the
        /// remainder over their results is resolved per call through the positional program cache; null when the tree has no
        /// such part. Like a text program, one with such a plan carries no kernel, reduction or average of its own, so every
        /// route that reads those fields must first send it to its plan.
        /// </summary>
        internal readonly NDExprStatementPlan StatementPlan;

        /// <summary>
        /// The powers and clips of this program that a call's shapes may give another loop (NDExpr.Steps.cs), or null when it has
        /// none. The kernel computes the loop of an ordinary call, so every route that runs it, or a reduction's streams, must
        /// first take <see cref="ForStepsOf"/>.
        /// </summary>
        private readonly NDExprStepNodes _steps;

        /// <summary>Whether the shapes and the layouts of a call, its <c>out=</c> among them, may ask for another loop.</summary>
        internal bool HasSteps => _steps is not null;

        /// <summary>This program compiled with NumPy's other loop in some nodes of <see cref="_steps"/>.</summary>
        /// <param name="Still">Those nodes, a flag per node.</param>
        /// <param name="Program">The program.</param>
        /// <param name="Next">The one compiled before it.</param>
        private sealed record StepVariant(bool[] Still, NDExprProgram Program, StepVariant Next);

        /// <summary>The variants a program keeps: one per set of nodes that some call needed. More start over, so that shapes
        /// that change from call to call cannot collect programs without end.</summary>
        private const int MostStepVariants = 16;

        private StepVariant _stepVariants;
        private int _stepVariantCount;

        /// <summary>
        /// The program that computes the loops NumPy runs for one call: this one, or a variant of it when the call repeats an
        /// exponent or a bound that then stands still (NDExpr.Steps.cs).
        /// </summary>
        /// <param name="inputs">The call's inputs.</param>
        /// <param name="out">The call's <c>out=</c>, or null.</param>
        /// <param name="where">The call's <c>where=</c>, or null.</param>
        /// <returns>The program, over the same inputs.</returns>
        internal NDExprProgram ForStepsOf(NDArray[] inputs, NDArray @out, NDArray where)
        {
            if (_steps?.StandingStill(this, inputs, @out, where) is not { } still)
                return this;
            var kept = _stepVariants;
            for (var v = kept; v is not null; v = v.Next)
                if (v.Still.AsSpan().SequenceEqual(still))
                    return v.Program;

            NDExpr tree;
            try
            {
                tree = _steps.WithTheOtherLoop(Bound, still);
            }
            catch (InsufficientExecutionStackException)
            {
                tree = NDExprStack.OnLargeStack(() => _steps.WithTheOtherLoop(Bound, still));
            }

            // Two threads may both compile it, to equal programs, and one of them is forgotten.
            var program = Build(tree, InputTypes, IsParam);
            bool full = _stepVariantCount >= MostStepVariants;
            _stepVariants = new StepVariant(still, program, full ? null : kept);
            _stepVariantCount = full ? 1 : _stepVariantCount + 1;
            return program;
        }

        private NDExprRepeats _repeats;
        private bool _repeatsListed;

        /// <summary>
        /// The nodes that a call may repeat, listed when one first has operands of different shapes; null when there are none, for
        /// a program over text and for one that runs in statements.
        /// </summary>
        internal NDExprRepeats Repeats
        {
            get
            {
                // Two threads may both list them, to the same effect. The Volatile pair publishes them before the flag.
                if (Volatile.Read(ref _repeatsListed))
                    return _repeats;
                if (TextPlan is null && StatementPlan is null && DirectOp.Kind == NDExprDirectKind.None)
                    _repeats = NDExprStack.WithRoom(() => NDExprRepeats.Of(this));
                Volatile.Write(ref _repeatsListed, true);
                return _repeats;
            }
        }

        private NDExprSharedValues _sharedValues;
        private bool _sharedValuesListed;

        /// <summary>
        /// The statements a call runs: the program's own (<see cref="StatementPlan"/>), or a plan that also evaluates first a value
        /// several of them read, where computing it again would cost this call more (NDExpr.SharedValues.cs).
        /// </summary>
        /// <param name="inputs">The call's inputs.</param>
        /// <returns>The plan. The program must have one.</returns>
        internal NDExprStatementPlan StatementPlanFor(NDArray[] inputs)
        {
            // Two threads may both list the values, to the same effect. The Volatile pair publishes them before the flag.
            if (!Volatile.Read(ref _sharedValuesListed))
            {
                _sharedValues = NDExprStack.WithRoom(() => NDExprSharedValues.Of(this));
                Volatile.Write(ref _sharedValuesListed, true);
            }

            return _sharedValues?.PlanFor(this, inputs) ?? StatementPlan;
        }

        private NDExprStatementPlan _beforeTheMask;
        private bool _beforeTheMaskKnown;

        /// <summary>
        /// What a call with <c>where=</c> evaluates for every element first. The mask belongs to the last of NumPy's statements,
        /// <c>np.add(np.power(a, b), 1, where=m)</c>, and those before it know nothing of it: the power raises for an element that
        /// the mask leaves out. Null when no operand of the root holds a node for which that shows (<see cref="NDExpr.Shows"/>): the
        /// kernel then computes what is selected and nothing else.
        /// </summary>
        /// <remarks>Found when a call first has a mask; a program is mostly used without one.</remarks>
        internal NDExprStatementPlan BeforeTheMask
        {
            get
            {
                // Two threads may both make it, to the same effect. The Volatile pair publishes it before the flag.
                if (Volatile.Read(ref _beforeTheMaskKnown))
                    return _beforeTheMask;
                _beforeTheMask = NDExprStack.WithRoom(Plan);
                Volatile.Write(ref _beforeTheMaskKnown, true);
                return _beforeTheMask;

                NDExprStatementPlan Plan()
                {
                    var types = NodeTypes();
                    HashSet<NDExpr> first = null;
                    var harmless = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
                    for (int k = 0; k < Bound.OperandCount; k++)
                        if (Bound.OperandAt(k) is { IsLeaf: false } operand && NDExprTuplePlan.MayStop(operand, types, harmless))
                            (first ??= new HashSet<NDExpr>(ReferenceEqualityComparer.Instance)).Add(operand);
                    if (first is null)
                        return null;
                    // The operands are evaluated one after the other, and the kernel after them. What calls a delegate and is read by
                    // more than one of these is there before, once: NumPy's v = f(x) is an array.
                    if (NDExprSharedNodes.CallsReadByStatements(Bound, node => ReferenceEquals(node, Bound)) is { } once)
                        first.UnionWith(once);
                    return NDExprStatementPlan.EvaluatingFirst(Bound, InputTypes.Length, first, types);
                }
            }
        }

        private NDExprLayouts _layouts;

        /// <summary>
        /// What an element costs the kernel, in picoseconds and as an order of magnitude; <see cref="NDIterRef.OnlySelected"/> when
        /// one that a <c>where=</c> does not select must not be computed (<see cref="NDExprCosts.OfAnyElement"/>). Found on first use.
        /// </summary>
        internal long CostOfAnyElement
        {
            get
            {
                // Two threads may both find it, to the same effect. 0 is "not known yet", and stays so for an expression without a node.
                if (_costOfAnyElement == 0)
                    _costOfAnyElement = NDExprStack.WithRoom(() => NDExprCosts.OfAnyElement(Bound, InputTypes, IsParam));
                return _costOfAnyElement;
            }
        }

        private long _costOfAnyElement;

        /// <summary>
        /// The statements NumPy runs for this expression, for the memory order of their results. They are listed when a call first
        /// asks: most programs only ever see operands in one order.
        /// </summary>
        /// <exception cref="InvalidOperationException">The program is over text, whose statements are run and not
        /// described.</exception>
        internal NDExprLayouts Layouts
        {
            get
            {
                // Two threads may both list them, to the same effect.
                if (_layouts is { } known)
                    return known;
                if (TextPlan is not null)
                    throw new InvalidOperationException("a program over text has no list of statements.");
                try
                {
                    return _layouts = List();
                }
                catch (InsufficientExecutionStackException)
                {
                    return _layouts = NDExprStack.OnLargeStack(List);
                }

                NDExprLayouts List() => NDExprLayouts.Of(Bound, NodeTypes(), IsParam);
            }
        }

        /// <summary>Whether it is over text, or holds a function of text: its nodes are typed when they run.</summary>
        internal bool IsText => TextPlan is not null || Array.IndexOf(InputTypes, NPTypeCode.String) >= 0 || Bound.Holds(NDExprContent.TextFunction);

        /// <summary>The dtype of every node of <see cref="Bound"/>, typed again: the build keeps no table.</summary>
        /// <returns>The table.</returns>
        /// <exception cref="InvalidOperationException">The program is over text.</exception>
        internal IReadOnlyDictionary<NDExpr, NPTypeCode> NodeTypes()
        {
            Bound.ResolveNumPyTypes(InputTypes, out var types, IsParam);
            return types;
        }

        /// <summary>
        /// Which places of the tree this program was built from read a node that an earlier place had read
        /// (<see cref="NDExprOperandScratch.Revisits"/>); empty for an ordinary tree. <see cref="Bound"/> reads its nodes in the
        /// same places. Set by the program cache, which alone compares it, before it publishes the program.
        /// </summary>
        internal int[] Revisits = Array.Empty<int>();

        private NDExprProgram _childElementwise;
        private NDExprStatementOperand _reduceOperand;
        private NDExprStatementOperand[] _reduceArguments;
        private NDExprStatementOperand _avgValues;
        private NDExprStatementOperand _avgWeights;
        private NDExprProgram _avgNumerator;
        private NDExprProgram _avgDenominator;
        private bool _avgDenominatorResolved;
        private NDExprProgram _nonzeroBoolOperand;
        private NPTypeCode _nonzeroOperandType;
        private bool _nonzeroBoolOperandResolved;

        /// <summary>Stores a program; <see cref="Build"/> and the methods it calls make them.</summary>
        /// <param name="bound">The tree over numbered inputs.</param>
        /// <param name="inputTypes">Every input's dtype.</param>
        /// <param name="isParam">Per input, whether it is hoisted; null for none.</param>
        /// <param name="kernels">How it was compiled.</param>
        /// <param name="kernel">The elementwise kernel, or null when something else computes it.</param>
        /// <param name="resultType">The result's dtype.</param>
        /// <param name="reduce">The reduction at the root, or null.</param>
        /// <param name="average">The weighted average at the root, or null.</param>
        /// <param name="directOp">The np.* function the whole tree is, or default.</param>
        /// <param name="textPlan">The stages of a tree over text, or null.</param>
        /// <param name="statementPlan">The nodes evaluated as statements of their own, or null.</param>
        /// <param name="steps">The nodes whose loop depends on a call's steps, or null.</param>
        /// <param name="literals">The places of the literals, or null for none.</param>
        /// <param name="tuple">How several expressions are evaluated, or null for one.</param>
        /// <param name="shifts">The expression over views of its operands, or null for one without shifts.</param>
        private NDExprProgram(NDExpr bound, NPTypeCode[] inputTypes, bool[] isParam, NDExprKernels kernels,
            NDInnerLoopFunc kernel, NPTypeCode resultType, ReduceNode reduce,
            WeightedAverageNode average = null, NDExprDirectOp directOp = default, NDExprTextPlan textPlan = null,
            NDExprStatementPlan statementPlan = null, NDExprStepNodes steps = null, NDExprLiteralSlot[] literals = null, NDExprTuplePlan tuple = null,
            NDExprShifts shifts = null)
        {
            Shifts = shifts;
            Tuple = tuple;
            Literals = literals ?? Array.Empty<NDExprLiteralSlot>();
            AuxSlots = Literals.Length + (isParam is null ? 0 : CountTrue(isParam));
            Bound = bound;
            InputTypes = inputTypes;
            IsParam = isParam;
            ParamCount = isParam is null ? 0 : CountTrue(isParam);
            Kernels = kernels;
            Kernel = kernel;
            ResultType = resultType;
            Reduce = reduce;
            Average = average;
            DirectOp = directOp;
            TextPlan = textPlan;
            StatementPlan = statementPlan;
            _steps = steps;
        }

        /// <summary>
        /// Whether the root is a reduction (a <see cref="ReduceNode"/> or a weighted average) — for a text or staged
        /// program, the remainder's root, and for one over views of its operands (<see cref="Shifts"/>), the root of what it computes there. The keyword rules (no <c>dtype=</c> / <c>order=</c> / <c>where=</c> on a
        /// reduction tree) and <see cref="CompiledExpression.IsReduction"/> read this, never <see cref="Reduce"/> /
        /// <see cref="Average"/> alone, which a text or staged program leaves null.
        /// </summary>
        internal bool IsReduction => Reduce is not null || Average is not null || TextPlan is { IsReduction: true }
                                   || StatementPlan is { IsReduction: true } || Shifts is { Tree: ReduceNode or WeightedAverageNode };

        private static int CountTrue(bool[] mask)
        {
            int n = 0;
            foreach (var b in mask)
                if (b) n++;
            return n;
        }

        /// <summary>
        /// The array NumPy's statement reduces (null when this is not a reduction): <see cref="ReduceNode.StatementOperand"/>
        /// as a leaf, a literal, or the sub-tree over exactly the inputs it reads. Built once and cached.
        /// </summary>
        internal NDExprStatementOperand ReduceOperand
            => Reduce is null ? null : _reduceOperand ??= NDExprStatementOperand.Of(Reduce.StatementOperand);

        /// <summary>
        /// The reduction's arguments that are expressions, as statement operands: the start value, the mask and the precomputed
        /// mean, null where the call has none (and a null array when it has none at all). Built once and cached.
        /// </summary>
        internal NDExprStatementOperand[] ReduceArgumentOperands
        {
            get
            {
                if (Reduce is not { Arguments: { HasOperands: true } args })
                    return null;
                return _reduceArguments ??= new[] { Of(args.Initial), Of(args.Where), Of(args.Mean) };

                static NDExprStatementOperand Of(NDExpr argument) => argument is null ? null : NDExprStatementOperand.Of(argument);
            }
        }

        /// <summary>
        /// The reduction's CHILD sub-tree as its own elementwise program (null when this is not a reduction): the kernel the
        /// streamed reductions produce the child with, block by block. Built once and cached — this program is itself
        /// per-root cached, so the child's binding, typing and kernel JIT are paid once, not per call. It shares this
        /// program's input signature and parameter mask, so it is driven with the SAME inputs array;
        /// <see cref="ResultType"/> of the returned program is the child expression's dtype.
        /// </summary>
        /// <remarks>The whole input list, an operand the child does not read included, so a route that uses it must first
        /// know that every streamed input has the child's shape (<c>DefaultEngine.TryStreamReduction</c>); to evaluate the
        /// reduced array itself use <see cref="ReduceOperand"/>.</remarks>
        internal NDExprProgram ChildElementwiseProgram
            => Reduce is null
                ? null
                : _childElementwise ??= Build(Reduce.Child, InputTypes, IsParam);

        /// <summary>
        /// The weighted average's VALUES as the first operand of NumPy's <c>np.average</c> statement (null when this is
        /// not a weighted average): a leaf, a literal, or the sub-tree over exactly the inputs it reads, so its shape is
        /// the values' own. Built once and cached.
        /// </summary>
        internal NDExprStatementOperand AvgValues
            => Average is null ? null : _avgValues ??= NDExprStatementOperand.Of(Average.Values);

        /// <summary>
        /// The weighted average's WEIGHTS as the <c>weights=</c> operand of NumPy's <c>np.average</c> statement (null when
        /// this is not a weighted average). Their OWN shape decides how they meet the values — equal, or the reduced
        /// axis's extent — so no route may broadcast the two sub-trees together. Built once and cached.
        /// </summary>
        internal NDExprStatementOperand AvgWeights
            => Average is null ? null : _avgWeights ??= NDExprStatementOperand.Of(Average.Weights);

        /// <summary>
        /// The weighted average's NUMERATOR child for the streaming path (plan lever 4,
        /// <c>DefaultEngine.TryStreamWeightedAverage</c>): <c>values · weights</c> with each side brought to the
        /// result dtype FIRST — NumPy's <c>np.multiply(a, wgt, dtype=result_dtype)</c>, whose loop casts both
        /// inputs to <c>result_dtype</c> and multiplies there (so an int·int average multiplies in float64 and
        /// never wraps). A side already at the result dtype is left uncast: a <c>Cast</c> node makes the whole
        /// fused kernel scalar, and the common same-dtype average keeps its SIMD multiply. Null when this is not
        /// a weighted average. Built once and cached, sharing this program's input signature and parameter
        /// mask, so the same inputs drive it.
        /// </summary>
        /// <remarks>
        /// Streaming its pairwise sum gives <c>np.sum</c>'s bits over the product array NumPy forms, because the
        /// elementwise product of the result-dtype casts is the same IEEE value whether or not it is stored first; the
        /// dtype casts are the widening ones <c>result_type</c> implies.
        /// </remarks>
        internal NDExprProgram AvgNumeratorProgram
            => Average is null
                ? null
                : _avgNumerator ??= Build(
                    AsResultDtype(Average.Values, Average.Values.ResolveNumPyTypes(InputTypes, out _))
                    * AsResultDtype(Average.Weights, Average.Weights.ResolveNumPyTypes(InputTypes, out _)),
                    InputTypes, IsParam);

        /// <summary>
        /// The weighted average's DENOMINATOR child for the streaming path — the weights sub-tree itself — or null when
        /// its dtype is not the result's (and when this is not a weighted average). Resolved once and cached, the null
        /// answer included.
        /// </summary>
        /// <remarks>
        /// NumPy sums the weights with <c>wgt.sum(axis, dtype=result_dtype)</c>. A cast makes that a BUFFERED reduction:
        /// the elements are converted one <c>np.getbufsize()</c> fill at a time and each fill is a pairwise sum of its own,
        /// so streaming <c>Cast(w)</c> as ONE pairwise sum misses the last bits past the first fill (100,000 float32
        /// weights beside float64 values gave …05f where NumPy gives …05d). Cast weights therefore go to the engine's
        /// np.sum, which has that schedule.
        /// </remarks>
        internal NDExprProgram AvgDenominatorProgram
        {
            get
            {
                // A benign race, as in NonzeroBoolOperandProgram: two threads may both resolve it, to equivalent programs;
                // the Volatile pair publishes the program before the flag that says it is ready.
                if (!Volatile.Read(ref _avgDenominatorResolved))
                {
                    // The typing pass alone answers "is a cast needed?", so no kernel is compiled for cast weights.
                    _avgDenominator = Average is not null && Average.Weights.ResolveNumPyTypes(InputTypes, out _) == ResultType
                        ? Build(Average.Weights, InputTypes, IsParam)
                        : null;
                    Volatile.Write(ref _avgDenominatorResolved, true);
                }

                return _avgDenominator;
            }
        }

        /// <summary>
        /// For a reduction whose child is the factories' nonzero test over an already-BOOLEAN expression —
        /// <c>Any(x)</c> / <c>All(x)</c> / <c>CountNonzero(x)</c> build <c>x != 0</c>, and for a bool <c>x</c> that is
        /// <c>x</c> itself — the program for <c>x</c> alone; null for every other reduction (a non-bool <c>x</c>, a
        /// different child, not a reduction). Its values equal the child's element for element, but its kernel keeps
        /// <c>x</c>'s vector body: NEP50 types <c>bool != 0</c> as an int64 comparison, a mixed-width tree the vector
        /// plan declines, so the child kernel itself runs scalar (the streamed <c>count_nonzero(a &gt; b)</c> gained
        /// nothing until the bool fold evaluated <c>a &gt; b</c> directly).
        /// </summary>
        /// <value>
        /// The elementwise program of the tested bool operand, sharing this program's input signature and parameter
        /// mask (so the SAME inputs array drives it), or null when the pattern does not apply.
        /// </value>
        /// <remarks>
        /// <para>
        /// Use it only where a bool STREAM is consumed as a truth value (the bool fold): it is exact there because
        /// <c>x != 0</c> and <c>x</c> are the same bool for every element. It is NOT a substitute for
        /// <see cref="ChildElementwiseProgram"/> anywhere the child's dtype or kernel identity matters.
        /// </para>
        /// <para>
        /// Resolved once per program and cached — the null answer included (a separate resolved flag, since
        /// <c>??=</c> would re-resolve a legitimately-null result on every call). The operand's dtype is found by the
        /// typing pass alone, so a non-bool <c>x</c> (the common <c>Any(a)</c> over a numeric array) costs one pure
        /// typing walk and never compiles a kernel.
        /// </para>
        /// </remarks>
        internal NDExprProgram NonzeroBoolOperandProgram
        {
            get
            {
                ResolveNonzeroOperand();
                return _nonzeroBoolOperand;
            }
        }

        /// <summary>
        /// Whether this is a reduction of the factories' nonzero test over a FLOAT16 expression (<c>Any(h)</c>, <c>All(h)</c>,
        /// <c>CountNonzero(h)</c>). The test has no vector form (a float16 comparison converts element by element), so the
        /// bool streams are slower than the engine's functions over the written float16s, which test their bits with vectors
        /// (0.2x to 0.7x at 32,768 elements): the streams leave it to them.
        /// </summary>
        internal bool TestsFloat16
        {
            get
            {
                ResolveNonzeroOperand();
                return _nonzeroOperandType == NPTypeCode.Half;
            }
        }

        /// <summary>
        /// Resolves, once per program, what a truth-testing reduction tests: the operand's dtype and, for a bool operand, its
        /// own program (<see cref="NonzeroBoolOperandProgram"/>, <see cref="TestsFloat16"/>). A program that tests nothing
        /// records <see cref="NPTypeCode.Empty"/> and no program, so it is not asked again.
        /// </summary>
        private void ResolveNonzeroOperand()
        {
            // A benign race: two threads may both resolve it, to equivalent programs (Build and the typing pass are pure).
            // The Volatile pair publishes the fields before the flag that says they are ready.
            if (Volatile.Read(ref _nonzeroBoolOperandResolved))
                return;

            var tested = NPTypeCode.Empty;
            NDExprProgram resolved = null;
            // Type first, build second: ResolveNumPyTypes only records into its own dictionary, so asking for x's dtype
            // compiles nothing — a kernel is JIT-ed only for the operand we will actually run.
            if (Reduce?.Child is ComparisonNode test && test.NonzeroTestOperand is NDExpr x)
            {
                tested = x.ResolveNumPyTypes(InputTypes, out _);
                if (tested == NPTypeCode.Boolean)
                    resolved = Build(x, InputTypes, IsParam);
            }

            _nonzeroOperandType = tested;
            _nonzeroBoolOperand = resolved;
            Volatile.Write(ref _nonzeroBoolOperandResolved, true);
        }

        /// <summary>
        /// <paramref name="x"/> converted to this program's <see cref="ResultType"/> — itself when
        /// <paramref name="xType"/> already is that dtype (no <c>Cast</c> node, so the fused kernel keeps its
        /// vector body), else an explicit <see cref="NDExpr.Cast(NDExpr, DType)"/>.
        /// </summary>
        /// <param name="x">A sub-tree of the bound weighted average (positional leaves).</param>
        /// <param name="xType">The sub-tree's own NumPy result dtype.</param>
        /// <returns>The sub-tree at the result dtype.</returns>
        private NDExpr AsResultDtype(NDExpr x, NPTypeCode xType)
            => xType == ResultType ? x : NDExpr.Cast(x, ResultType);

        /// <summary>
        /// Does this program serve these inputs: same count, same typecode per slot, and every input the
        /// program hoists as a parameter is still 0-d? (An operand-slot input may be any shape — the
        /// iterator handles a 0-d operand, just less cheaply — so a parameter-free program serves ANY
        /// shapes, which is what a positional <see cref="CompiledExpression"/> relies on.)
        /// </summary>
        /// <param name="inputs">The inputs of a call.</param>
        /// <returns>True when the program computes these inputs correctly.</returns>
        internal bool Matches(NDArray[] inputs)
        {
            if (inputs.Length == 0)
                return ReadsNothing;
            if (inputs.Length != InputTypes.Length)
                return false;
            for (int i = 0; i < inputs.Length; i++)
                if (inputs[i].typecode != InputTypes[i])
                    return false;
            return ParamsStillValid(inputs);
        }

        /// <summary>
        /// Whether the expression is one of literals alone. A kernel streams at least one operand, so such a program is compiled
        /// for one bool that it does not read; it is evaluated over an empty input list, and the engine supplies the bool.
        /// </summary>
        private bool ReadsNothing => !Bound.Holds(NDExprContent.Input);

        /// <summary>Is every input the program hoists as a parameter still a 0-d array? (A 0-d array can be resized in place.)</summary>
        /// <param name="inputs">The inputs the program was resolved for.</param>
        /// <returns>True when the hoisted reads are still correct.</returns>
        internal bool ParamsStillValid(NDArray[] inputs)
        {
            var mask = IsParam;
            if (mask is null)
                return true;
            for (int i = 0; i < mask.Length; i++)
                if (mask[i] && inputs[i].ndim != 0)
                    return false;
            return true;
        }

        /// <summary>Does this program carry exactly <paramref name="types"/> and <paramref name="mask"/> (empty = no parameters) as its signature?</summary>
        /// <param name="types">A dtype signature.</param>
        /// <param name="mask">A parameter mask; empty when no input is a parameter.</param>
        /// <returns>True when both agree exactly.</returns>
        internal bool SignatureEquals(ReadOnlySpan<NPTypeCode> types, ReadOnlySpan<bool> mask)
        {
            if (!types.SequenceEqual(InputTypes))
                return false;
            return IsParam is null ? mask.IsEmpty : mask.SequenceEqual(IsParam);
        }

        /// <summary>The inputs the iterator streams: <paramref name="inputs"/> itself without parameters, else the unflagged ones in order.</summary>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <returns>The iterator operand list.</returns>
        internal NDArray[] IteratorOperands(NDArray[] inputs)
        {
            if (IsParam is null)
                return inputs;
            var ops = new NDArray[inputs.Length - ParamCount];
            for (int i = 0, k = 0; i < inputs.Length; i++)
                if (!IsParam[i])
                    ops[k++] = inputs[i];
            return ops;
        }

        /// <summary>
        /// Copy each parameter's single element (its own dtype, raw bytes) into the aux block at
        /// <paramref name="dst"/> + 16·j — the layout the kernel prologue reads — and behind them the values
        /// that the running evaluation brings for the literals. Reading happens BEFORE
        /// the pass, so a parameter that aliases the output keeps its original value.
        /// </summary>
        /// <param name="inputs">Every input of the call, in input order.</param>
        /// <param name="dst">Slot 0 of the aux block (16 bytes per slot, <see cref="AuxSlots"/> of them).</param>
        /// <exception cref="InvalidOperationException">No evaluation of the expression runs that would bring the literals: a
        /// defect of the caller.</exception>
        /// <exception cref="OverflowException">A float literal has to become a decimal and does not fit one.</exception>
        internal unsafe void PackParams(NDArray[] inputs, byte* dst)
        {
            var mask = IsParam;
            for (int i = 0; mask is not null && i < mask.Length; i++)
            {
                if (!mask[i])
                    continue;
                var a = inputs[i];
                int size = a.typecode.SizeOf();
                // Logical element 0 of a 0-d view: base address + the view's element offset.
                byte* src = (byte*)a.Address + (long)a.Shape.offset * size;
                Buffer.MemoryCopy(src, dst, NDExprParamPlan.SlotBytes, size);
                dst += NDExprParamPlan.SlotBytes;
            }

            if (Literals.Length == 0)
                return;
            var numbers = NDExprSupply.CurrentNumbers();
            foreach (ref readonly var slot in Literals.AsSpan())
            {
                numbers[slot.Number].Write(slot, dst);
                dst += NDExprParamPlan.SlotBytes;
            }
        }

        /// <summary>
        /// Bind, type and compile <paramref name="root"/> for an input dtype signature and parameter mask.
        /// This is the cold path — bind clone, NEP50 typing pass, kernel JIT (~0.2–1 ms for a never-seen
        /// tree shape); every cache in front of it exists to keep it off the per-call path.
        /// </summary>
        /// <param name="root">The tree to compile.</param>
        /// <param name="positionalTypes">The positional dtype signature, or null for the embedded form (read off the embedded arrays in binding order).</param>
        /// <param name="isParam">Per input, whether it is hoisted as a parameter; null for none. Must be null or match the input count.</param>
        /// <param name="overScalars">Whether every input is a 0-d array, none of which is then hoisted (a kernel streams
        /// something): np.select words its refusal of a literal by it.</param>
        /// <param name="literals">The walk that numbered the literals of an expression, for the program of the expression itself;
        /// null for a part or a variant of one, whose literals have their numbers.</param>
        /// <returns>A fresh program.</returns>
        /// <exception cref="ArgumentException">
        /// The embedded form references no arrays, a positional signature is given for a tree that
        /// embeds arrays (mixed binding styles), or the mask flags every input.
        /// </exception>
        internal static NDExprProgram Build(NDExpr root, NPTypeCode[] positionalTypes, bool[] isParam = null, bool overScalars = false,
            NDExprOperandScratch literals = null)
        {
            try
            {
                return BuildHere(root, positionalTypes, isParam, overScalars, literals);
            }
            catch (InsufficientExecutionStackException)
            {
                return NDExprStack.OnLargeStack(() => BuildHere(root, positionalTypes, isParam, overScalars, literals));
            }
        }

        /// <summary><see cref="Build"/> on the calling thread.</summary>
        /// <param name="root">The tree to compile.</param>
        /// <param name="positionalTypes">The positional dtype signature, or null for the embedded form.</param>
        /// <param name="isParam">Per input, whether it is hoisted as a parameter; null for none.</param>
        /// <param name="overScalars">Whether every input is a 0-d array.</param>
        /// <param name="literals">The literals' numbers, or null.</param>
        /// <returns>A fresh program.</returns>
        /// <exception cref="ArgumentException">The binding styles are mixed, there is no array, or the mask does not
        /// fit.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private static NDExprProgram BuildHere(NDExpr root, NPTypeCode[] positionalTypes, bool[] isParam, bool overScalars, NDExprOperandScratch literals)
        {
            var bind = new NDExprBindContext { LiteralNumbers = literals };
            var bound = root.BindArrays(bind);

            NPTypeCode[] inputTypes;
            if (positionalTypes is null)
            {
                if (bind.Operands.Count == 0)
                    throw new ArgumentException(NDExpr.NoArraysMessage, "expr");
                inputTypes = new NPTypeCode[bind.Operands.Count];
                for (int i = 0; i < inputTypes.Length; i++)
                    inputTypes[i] = bind.Operands[i].typecode;
            }
            else
            {
                if (bind.Operands.Count != 0)
                    throw new ArgumentException(NDExpr.MixedBindingMessage, "expr");
                inputTypes = positionalTypes;
            }

            if (isParam is not null && isParam.Length != inputTypes.Length)
                throw new ArgumentException("parameter mask length must equal the input count.", nameof(isParam));

            var kernels = NDExpr.Kernels;

            bound = NDExprEqualNodes.Merge(bound);

            // Text inputs: the nodes that compute on text become per-call stages (NDExpr.Text.cs), and the numeric
            // remainder over their results is resolved per call through the positional program cache — so this program
            // holds only the plan, typed with the remainder's NumPy result dtype (String for a text result). A numpy.strings
            // node or a cast to text takes the plan even over numbers: neither has a kernel, and the stage gives NumPy's own
            // answer per call (StrLen over an int array is NumPy's no-loop error, Cast(age, "U5") formats the numbers).
            bool isText = Array.IndexOf(inputTypes, NPTypeCode.String) >= 0 || bound.Holds(NDExprContent.TextFunction);
            // A shift is a view of an operand, for everything that is computed beside it (NDExpr.Shifts.cs): before anything is taken out of
            // the tree. Several expressions are evaluated one by one then, as over text.
            bool hasShifts = NDExprShifts.AreIn(bound);
            if (bound is TupleNode tuple)
                return BuildTuple(tuple, inputTypes, isParam, kernels, isText || hasShifts, overScalars);
            if (hasShifts)
                return BuildShifted(bound, inputTypes, isParam, kernels, isText);
            if (isText)
            {
                var plan = NDExprTextPlan.Lower(bound, inputTypes);
                var textResult = plan.ResolveResultType();
                return new NDExprProgram(bound, inputTypes, isParam, kernels, null, textResult, reduce: null,
                    textPlan: plan);
            }

            // The nodes that run as NumPy statements of their own: a reduction inside the expression, a float fmax / fmin (its
            // answer depends on NumPy's inner-loop calls, which a fused kernel does not have), a delegate's value that NumPy
            // computes once (NDExpr.Statements.cs); the remainder over their results resolves per call like the text plan's. A statement's
            // result has its node's dtype, so the remainder's result has the tree's.
            // Which operands are 0-d words np.select's refusal of a literal.
            var zeroD = isParam;
            if (overScalars && bound.Holds(NDExprContent.Expands))
                Array.Fill(zeroD = new bool[inputTypes.Length], true);
            var resolved = bound.ResolveNumPyTypes(inputTypes, out var nodeTypes, zeroD);
            // (The body of a scan has none: each of its elements needs the one before, a float fmax among them.)
            var statementPlan = NDExprRecurrence.IsBody(bound) ? null : NDExprStatementPlan.TryLower(bound, inputTypes, isParam, nodeTypes);
            if (statementPlan is not null)
                return new NDExprProgram(bound, inputTypes, isParam, kernels, null, resolved, reduce: null,
                    statementPlan: statementPlan);

            var steps = NDExprStepNodes.Of(bound, nodeTypes, isParam);
            if (bound is ReduceNode reduce)
                return new NDExprProgram(bound, inputTypes, isParam, kernels, null, resolved, reduce, steps: steps);

            // The weighted average reduces over TWO sub-trees; like a ReduceNode it carries no kernel of
            // its own (the host runs np.average's statement over the operands AvgValues / AvgWeights, or streams
            // its two sums).
            if (bound is WeightedAverageNode avg)
                return new NDExprProgram(bound, inputTypes, isParam, kernels, null, resolved,
                    reduce: null, average: avg, steps: steps);

            var kernel = bound.CompileNumPy(inputTypes, isParam, out _, out var slots);
            // Phase 6.3: recognise a single-op-over-array-leaves root ONCE, here, so a cached program
            // carries the delegation plan and the per-call hot path is a single Kind != None check.
            var directOp = bound.AsDirectSingleOp();
            return new NDExprProgram(bound, inputTypes, isParam, kernels, kernel, resolved, null,
                average: null, directOp: directOp, steps: steps, literals: slots);
        }

        /// <summary>NumPy-style rendering of a dtype signature: <c>(float64, int32)</c>.</summary>
        /// <param name="types">The signature to render.</param>
        /// <returns>The parenthesized, comma-separated NumPy dtype names.</returns>
        internal static string SignatureText(IReadOnlyList<NPTypeCode> types)
        {
            var sb = new StringBuilder("(");
            for (int i = 0; i < types.Count; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(types[i].AsNumpyDtypeName());
            }

            return sb.Append(')').ToString();
        }
    }

    /// <summary>
    /// What a root resolved to: its program plus, for the embedded-array form, the input list the
    /// program evaluates against (null for the positional form, whose inputs arrive per call).
    /// One immutable object so the root publishes both with a single reference write — a reader can
    /// never pair a new program with a stale input list.
    /// </summary>
    /// <remarks>It is also what the root's evaluations bring to their kernels: the objects the expression calls and its
    ///     literals' values are the tree's own, whatever it is evaluated over. The inputs are the caller's arrays, which the tree
    ///     itself references.</remarks>
    [NDBorrowed]
    internal sealed class NDExprResolution : NDExprSupply
    {
        /// <summary>The program.</summary>
        public readonly NDExprProgram Program;

        /// <summary>The embedded form's input list; null for the positional form.</summary>
        public readonly NDArray[] Inputs;

        /// <summary>Where the positional form's inputs come from; null when the operand list is the input list, and for the
        /// embedded form.</summary>
        public readonly NDExprInputSources Sources;

        /// <summary>Pairs a program with its inputs.</summary>
        /// <param name="program">The program.</param>
        /// <param name="inputs">The embedded form's input list, or null.</param>
        /// <param name="sources">The positional form's sources, or null.</param>
        /// <param name="scratch">The walk over the tree, for the objects it calls and the numbers its literals are.</param>
        public NDExprResolution(NDExprProgram program, NDArray[] inputs, NDExprInputSources sources, NDExprOperandScratch scratch)
            : base(scratch.ToCallees(), scratch.ToNumbers())
        {
            Program = program;
            Inputs = inputs;
            Sources = sources;
        }
    }

    /// <summary>
    /// Where the inputs of a positional tree's program come from when they are not its operand list as it stands: the tree names
    /// the operands in another order, leaves some out, or compares with a C# string, which is an input of its own.
    /// </summary>
    /// <remarks>It holds the strings' arrays, which are the tree's.</remarks>
    [NDBorrowed]
    internal sealed class NDExprInputSources
    {
        private readonly int[] _positions;   // per input: its position in the operand list, or -1
        private readonly NDArray[] _own;     // per input: the array the tree holds, or null

        /// <summary>Lists the sources.</summary>
        /// <param name="positions">Per input, its position in the operand list, or -1 for an array of the tree's own.</param>
        /// <param name="own">Per input, the tree's own array, or null.</param>
        internal NDExprInputSources(int[] positions, NDArray[] own)
        {
            _positions = positions;
            _own = own;
        }

        /// <summary>The input list of one call.</summary>
        /// <param name="operands">The call's operand list.</param>
        /// <returns>A new list, empty when the tree reads nothing; null when a leaf names a position past the operands.</returns>
        internal NDArray[] Pick(NDArray[] operands)
        {
            if (_positions.Length == 0)
                return Array.Empty<NDArray>();
            var inputs = new NDArray[_positions.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                int position = _positions[i];
                if (position >= operands.Length)
                    return null;
                inputs[i] = position < 0 ? _own[i] : operands[position];
            }

            return inputs;
        }
    }

    /// <summary>
    /// The process-wide program cache keyed by a tree's structural hash + dtype signature + parameter
    /// mask (NDExpr.Structure.cs). It is what makes a tree REBUILT per call as cheap as a hoisted one.
    /// Every hit is verified structurally before use; the hash only picks the candidate. One entry per
    /// hash: a genuine 64-bit collision between two live structures merely makes them evict each other
    /// (correct, slower), it can never pair a tree with a foreign program. Bounded by
    /// <see cref="Capacity"/> — when full it is cleared wholesale, and the expressions' kernels with it, which are the memory
    /// (<see cref="DirectILKernelGenerator._fusedLoopCache"/>). An evaluation or a handle that has a program keeps it.
    /// </summary>
    internal static class NDExprProgramCache
    {
        /// <summary>
        /// Entry cap before a wholesale clear. A number that changes from call to call makes no new program (NDExpr.Literals.cs),
        /// so this counts FORMULAS: a process that keeps inventing them, one that builds an expression of a changing length for
        /// example, compiles each and must not keep them all, at 25 to 50 KB of kernel. Settable for tests.
        /// </summary>
        internal static int Capacity = 4096;

        private static readonly ConcurrentDictionary<ulong, NDExprProgram> s_entries = new();
        private static long s_hits;
        private static long s_misses;

        /// <summary>Number of cached programs.</summary>
        internal static int Count => s_entries.Count;

        /// <summary>Verified hits since process start (diagnostics / tests).</summary>
        internal static long Hits => Interlocked.Read(ref s_hits);

        /// <summary>Lookups that found no verified program since process start (diagnostics / tests).</summary>
        internal static long Misses => Interlocked.Read(ref s_misses);

        /// <summary>
        /// The cached program for <paramref name="root"/> under <paramref name="hash"/>, or null. A candidate
        /// is accepted only when its scalar/vector mode, dtype signature, parameter mask AND node-by-node
        /// structure agree.
        /// </summary>
        /// <param name="hash">The structural hash computed over <paramref name="root"/> with the same signature, mask and mode.</param>
        /// <param name="root">The tree being evaluated (array leaves allowed).</param>
        /// <param name="operands">The input list collected over <paramref name="root"/> by the hash walk.</param>
        /// <param name="types">The dtype signature of the call.</param>
        /// <param name="mask">The parameter mask of the call (empty = none).</param>
        /// <param name="kernels">How the call's kernels are compiled.</param>
        /// <returns>The verified program, or null.</returns>
        internal static NDExprProgram TryFind(ulong hash, NDExpr root, NDExprOperandScratch operands,
            ReadOnlySpan<NPTypeCode> types, ReadOnlySpan<bool> mask, NDExprKernels kernels)
        {
            if (s_entries.TryGetValue(hash, out var program) && Serves(program, root, operands, types, mask, kernels))
            {
                Interlocked.Increment(ref s_hits);
                return program;
            }

            Interlocked.Increment(ref s_misses);
            return null;
        }

        /// <summary>Whether a program under the right hash is the one for a tree: the hash only picks the candidate.</summary>
        /// <param name="program">The candidate.</param>
        /// <param name="root">The tree being evaluated (array leaves allowed).</param>
        /// <param name="operands">The scratch of the hash walk over <paramref name="root"/>.</param>
        /// <param name="types">The dtype signature of the call.</param>
        /// <param name="mask">The parameter mask of the call (empty = none).</param>
        /// <param name="kernels">How the call's kernels are compiled.</param>
        /// <returns>True when the mode, the signature, the mask and every node agree.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private static bool Serves(NDExprProgram program, NDExpr root, NDExprOperandScratch operands,
            ReadOnlySpan<NPTypeCode> types, ReadOnlySpan<bool> mask, NDExprKernels kernels)
        {
            if (program.Kernels != kernels || !program.SignatureEquals(types, mask)
                                                    || !operands.Revisits.SequenceEqual(program.Revisits))
                return false;
            operands.BeginComparing();
            return root.StructureEquals(program.Bound, operands);
        }

        /// <summary>Publishes a freshly built program under its hash, clearing the cache first when it is full.</summary>
        /// <param name="hash">The structural hash the program was built for.</param>
        /// <param name="root">The tree the program was built from.</param>
        /// <param name="program">The program.</param>
        /// <param name="operands">The scratch of the hash walk over <paramref name="root"/>.</param>
        /// <returns>The program to evaluate with: <paramref name="program"/>, or the one another thread published for the same
        /// structure while this one was building. The two compute the same, but a program carries what later calls add to it
        /// (its layouts, its parts), so one is kept.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExprProgram Add(ulong hash, NDExpr root, NDExprProgram program, NDExprOperandScratch operands)
        {
            if (operands.Revisits.Length != 0)
                program.Revisits = operands.Revisits.ToArray();
            if (s_entries.Count >= Capacity)
            {
                s_entries.Clear();
                DirectILKernelGenerator._fusedLoopCache.Clear();
            }

            var first = s_entries.GetOrAdd(hash, program);
            if (ReferenceEquals(first, program) || Serves(first, root, operands, program.InputTypes, program.IsParam, program.Kernels))
                return first;
            // another structure with this hash: the two take turns
            s_entries[hash] = program;
            return program;
        }

        /// <summary>Drop every entry and reset the counters (tests).</summary>
        internal static void Clear()
        {
            s_entries.Clear();
            Interlocked.Exchange(ref s_hits, 0);
            Interlocked.Exchange(ref s_misses, 0);
        }
    }

    [NDBorrowed] // a root's resolution references the caller's arrays through the tree that already holds them
    public abstract partial class NDExpr
    {
        internal const string NoArraysMessage =
            "expression references no arrays — embed NDArrays in the tree " +
            "(NDExpr.Arr / implicit conversion) or use the (expr, operands) overload with NDExpr.Input(i) leaves.";

        internal const string MixedBindingMessage =
            "expression mixes embedded array leaves with a positional operand list — use one binding style.";

        /// <summary>Input counts up to this many resolve their signature on the stack.</summary>
        private const int StackTypesLimit = 128;

        private NDExprResolution _resolved;

        // One scratch per thread, there while nobody uses it. A walk runs no user code, but what it found is read until the program
        // is built, and a build may run a function of np.* to learn its dtype (NDExprArrayFunction.DtypeOverOnes). np.trapezoid
        // evaluates an expression itself; that one finds no scratch here and makes its own.
        [ThreadStatic] private static NDExprOperandScratch t_scratch;

        /// <summary>Takes the thread's scratch, or a new one when an evaluation further out has it.</summary>
        /// <returns>An empty scratch, the caller's until <see cref="ReturnScratch"/>.</returns>
        private static NDExprOperandScratch TakeScratch()
        {
            var scratch = t_scratch;
            if (scratch is null)
                return new NDExprOperandScratch();
            t_scratch = null;
            return scratch;
        }

        /// <summary>Gives a scratch back to the thread, without anything of the caller's in it.</summary>
        /// <param name="scratch">What <see cref="TakeScratch"/> returned.</param>
        private static void ReturnScratch(NDExprOperandScratch scratch)
        {
            scratch.Reset();
            t_scratch = scratch;
        }

        /// <summary>
        /// The compiled program for this root (see <see cref="GetProgram(NDArray[], out NDArray[], out NDExprSupply)"/>);
        /// the input list and what the tree brings to its kernels are discarded: to look at a program, not to run it.
        /// </summary>
        /// <param name="positional">The positional operands, or null for the embedded-array form.</param>
        /// <returns>The program serving this root for these inputs' dtypes and shape class.</returns>
        internal NDExprProgram GetProgram(NDArray[] positional) => GetProgram(positional, out _, out _);

        /// <summary><see cref="GetProgram(NDArray[], out NDArray[], out NDExprSupply)"/> for a tree that is bound already: the
        /// objects it calls and its literals have their numbers, and the evaluation it is part of has published them.</summary>
        /// <param name="positional">The positional operands, or null for the embedded-array form.</param>
        /// <param name="inputs">The input list to evaluate over.</param>
        /// <returns>The program serving this root for these inputs' dtypes and shape class.</returns>
        /// <exception cref="InvalidOperationException">The tree brings something of its own, which nobody would publish: a defect
        /// of the caller, and a wrong answer if it went on.</exception>
        internal NDExprProgram GetProgram(NDArray[] positional, out NDArray[] inputs)
        {
            var program = GetProgram(positional, out inputs, out var supply);
            return supply is null ? program
                : throw new InvalidOperationException("an expression that is evaluated as a part of another has an unbound literal or delegate.");
        }

        /// <summary>
        /// The compiled program for this root and the input list to evaluate it against: the per-root
        /// slot when it still applies (same binding form, same input dtypes, same scalar/vector mode,
        /// hoisted parameters still 0-d), else the global structural cache (two allocation-free walks),
        /// else a fresh build that both caches then hold. The embedded form's input list is the distinct
        /// arrays the tree references in binding order (0-d ones included — the program says which are
        /// parameters); the positional form's is the operands its leaves name, in the same order, with the C# strings
        /// the tree holds among them.
        /// </summary>
        /// <param name="positional">The positional operands, or null for the embedded-array form.</param>
        /// <param name="inputs">The input list <see cref="TensorEngine.Evaluate(NDExprProgram, NDArray[], NDArray)"/> takes, and
        ///     the only one: <paramref name="positional"/> itself when the tree reads each operand at its place, empty for a tree
        ///     of literals.</param>
        /// <param name="supply">What the tree brings to its kernels besides arrays, to publish while the program runs
        ///     (<see cref="NDExprSupply.Enter"/>); null when there is nothing.</param>
        /// <returns>The program serving this root for these inputs' dtypes and shape class.</returns>
        /// <exception cref="ArgumentException">The tree mixes binding styles, or names positions without an operand
        ///     list.</exception>
        /// <exception cref="InvalidOperationException">A leaf names a position past the operands.</exception>
        internal NDExprProgram GetProgram(NDArray[] positional, out NDArray[] inputs, out NDExprSupply supply)
        {
            var kernels = Kernels;
            var r = _resolved;
            supply = r?.OrNull;   // a tree's own: the same whatever it is evaluated over
            if (r is not null && r.Program.Kernels == kernels)
            {
                if (positional is null)
                {
                    // An array can change under its tree: ReplaceData gives it another dtype, resizing a 0-d one another rank.
                    if (r.Inputs is not null && r.Program.Matches(r.Inputs))
                    {
                        inputs = r.Inputs;
                        return r.Program;
                    }
                }
                else if (r.Inputs is null)
                {
                    var picked = r.Sources is null ? positional : r.Sources.Pick(positional);
                    if (picked is not null && r.Program.Matches(picked))
                    {
                        inputs = picked;
                        return r.Program;
                    }
                }
            }

            NDExprResolution resolved;
            try
            {
                resolved = ResolveSlow(positional, kernels, out inputs);
            }
            catch (InsufficientExecutionStackException)
            {
                resolved = ResolveDeep(positional, kernels, out inputs);
            }

            supply = resolved.OrNull;
            return resolved.Program;
        }

        /// <summary><see cref="ResolveSlow"/> with a large stack, apart so that its closure costs no other call.</summary>
        /// <param name="positional">The positional operands, or null for the embedded-array form.</param>
        /// <param name="kernels">How the kernels are compiled.</param>
        /// <param name="inputs">Receives the input list the program evaluates against.</param>
        /// <returns>The program serving this root for these inputs, and the objects it calls.</returns>
        private NDExprResolution ResolveDeep(NDArray[] positional, NDExprKernels kernels, out NDArray[] inputs)
        {
            NDArray[] found = null;
            var program = NDExprStack.OnLargeStack(() => ResolveSlow(positional, kernels, out found));
            inputs = found;
            return program;
        }

        /// <summary>
        /// The per-root slot missed (fresh root, other dtypes, mode toggled, a parameter resized): walk
        /// the tree once to hash its structure and collect its arrays, consult the global cache, build on
        /// a miss, and publish the resolution on the root.
        /// </summary>
        /// <param name="positional">The positional operands, or null for the embedded-array form.</param>
        /// <param name="kernels">How the kernels are compiled: another way is another program.</param>
        /// <param name="inputs">Receives the input list the program evaluates against.</param>
        /// <returns>The program serving this root for these inputs, and the objects it calls.</returns>
        /// <exception cref="ArgumentException">The tree mixes binding styles: embedded arrays with an operand list, or
        ///     <see cref="Input"/> leaves without one.</exception>
        /// <exception cref="InvalidOperationException">A leaf names a position past the operands.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NDExprResolution ResolveSlow(NDArray[] positional, NDExprKernels kernels, out NDArray[] inputs)
        {
            var scratch = TakeScratch();
            try
            {
                var h = NDExprStructureHasher.Create();
                scratch.BeginHashing(this);
                HashStructure(ref h, scratch);

                bool embedded = positional is null;
                ThrowIfStylesMix(embedded, scratch);
                NDExprInputSources sources = null;
                if (embedded)
                    inputs = scratch.ToArray();
                else if ((sources = scratch.ToSources(positional.Length)) is null)
                    inputs = positional;
                else
                    inputs = sources.Pick(positional) ?? throw PastTheOperands(scratch, positional);

                // A tree of literals alone is compiled for one bool that it does not read (NDExprProgram.ReadsNothing).
                int n = Math.Max(inputs.Length, 1);
                Span<NPTypeCode> types = n <= StackTypesLimit ? stackalloc NPTypeCode[n] : new NPTypeCode[n];
                Span<bool> mask = n <= StackTypesLimit ? stackalloc bool[n] : new bool[n];
                bool anyParam = false, allParam = true;
                types[0] = NPTypeCode.Boolean;
                for (int i = 0; i < inputs.Length; i++)
                {
                    var a = inputs[i];
                    types[i] = a.typecode;
                    bool p = a.ndim == 0;
                    mask[i] = p;
                    anyParam |= p;
                    allParam &= p;
                }

                // A 0-d input is hoisted as a parameter — unless EVERY input is 0-d, in which case the
                // result is 0-d and the iterator keeps computing it as before (a kernel needs at least one
                // streamed operand).
                if (!anyParam || allParam)
                    mask = default;

                ulong hash = FinishHash(ref h, types, mask, kernels);
                var program = NDExprProgramCache.TryFind(hash, this, scratch, types, mask, kernels);
                if (program is null)
                {
                    program = BuildFor(sources, embedded && inputs.Length != 0 ? null : types.ToArray(), mask.IsEmpty ? null : mask.ToArray(), allParam, scratch);
                    program = NDExprProgramCache.Add(hash, this, program, scratch);
                }

                var resolved = new NDExprResolution(program, embedded ? inputs : null, sources, scratch);
                _resolved = resolved;
                return resolved;
            }
            finally
            {
                ReturnScratch(scratch);
            }
        }

        /// <summary>
        /// Compiles the program of this tree for the caches. The literals are published meanwhile: they are bound, a refusal names
        /// the value of one, and that is no part of what is compiled.
        /// </summary>
        /// <param name="sources">Where the inputs of a positional tree come from, or null when its operand list is the input
        /// list.</param>
        /// <param name="types">The dtype of each input; null to read them off the embedded arrays.</param>
        /// <param name="mask">Which inputs are hoisted, or null for none.</param>
        /// <param name="overScalars">Whether every input is a 0-d array.</param>
        /// <param name="scratch">The hash walk over this tree.</param>
        /// <returns>The program.</returns>
        /// <exception cref="ArgumentException">The tree mixes binding styles.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NDExprProgram BuildFor(NDExprInputSources sources, NPTypeCode[] types, bool[] mask, bool overScalars, NDExprOperandScratch scratch)
        {
            var outer = NDExprSupply.Enter(new NDExprSupply(null, scratch.ToNumbers()));
            try
            {
                return NDExprProgram.Build(sources is null ? this : NumberedBy(scratch), types, mask, overScalars, scratch);
            }
            finally
            {
                NDExprSupply.Leave(outer);
            }
        }

        /// <summary>
        /// Refuses a tree whose leaves do not agree on where the arrays come from. Both kinds of leaf are inputs numbered in one
        /// row, so a mix could be computed, but <c>Input(0)</c> beside embedded arrays reads like the first of those: before it
        /// was refused, <c>Input(0) + Arr(a)</c> without an operand list was <c>a + a</c>.
        /// </summary>
        /// <param name="embedded">Whether the call gives no operand list.</param>
        /// <param name="scratch">The leaves.</param>
        /// <exception cref="ArgumentException">Embedded arrays beside an operand list, a C# string excepted (it is a literal to
        ///     its writer), or positional leaves without one.</exception>
        private void ThrowIfStylesMix(bool embedded, NDExprOperandScratch scratch)
        {
            if (embedded && Holds(NDExprContent.Input))
                throw new ArgumentException(Holds(NDExprContent.Array) ? MixedBindingMessage : NoArraysMessage, "expr");
            if (!embedded && scratch.HoldsArray())
                throw new ArgumentException(MixedBindingMessage, "expr");
        }

        /// <summary>The refusal of a tree that names a position past the operand list.</summary>
        /// <param name="scratch">The leaves.</param>
        /// <param name="operands">The operand list.</param>
        /// <returns>Never.</returns>
        /// <exception cref="InvalidOperationException">Always: the first such leaf's.</exception>
        private static Exception PastTheOperands(NDExprOperandScratch scratch, NDArray[] operands)
        {
            var types = Array.ConvertAll(operands, a => a.typecode);
            for (int i = 0; i < scratch.Count; i++)
                scratch.TypeOf(i, types);
            return new InvalidOperationException("every leaf names an operand.");
        }

        /// <summary>This tree with every leaf as the input of its number.</summary>
        /// <param name="scratch">The leaves' numbers.</param>
        /// <returns>The bound tree.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NDExpr NumberedBy(NDExprOperandScratch scratch) => BindArrays(new NDExprBindContext { Numbering = scratch, LiteralNumbers = scratch });

        /// <summary>
        /// Close the structural hash with what else selects a program: the dtype signature (same tree,
        /// other dtypes → other kernel), the parameter mask (a hoisted input changes the emitted loads)
        /// and how the kernels are compiled.
        /// </summary>
        /// <param name="h">The hash of the structure so far.</param>
        /// <param name="types">The dtype signature.</param>
        /// <param name="mask">The parameter mask; empty for none.</param>
        /// <param name="kernels">How the kernels are compiled.</param>
        /// <returns>The hash a program is found under.</returns>
        private static ulong FinishHash(ref NDExprStructureHasher h, ReadOnlySpan<NPTypeCode> types, ReadOnlySpan<bool> mask, NDExprKernels kernels)
        {
            h.Add((ulong)types.Length);
            for (int i = 0; i < types.Length; i++)
                h.Add((ulong)types[i] | (mask.IsEmpty || !mask[i] ? 0UL : 1UL << 32));
            h.Add((ulong)kernels);
            return h.Value;
        }

        /// <summary>
        ///     Compile this tree ahead of its first evaluation (NumSharp extension; numexpr's
        ///     <c>NumExpr(expr)</c> object). The tree must reference its arrays directly
        ///     (<see cref="Arr"/> / implicit conversion): binding, the NumPy typing pass and the
        ///     kernel JIT (~1 ms for a new tree shape) run here, and every
        ///     <see cref="CompiledExpression.Evaluate(NDArray)"/> afterwards does only the per-call
        ///     work — the iteration shape, the result allocation and the iterator (~0.4 µs at n = 8).
        ///     <c>np.evaluate(expr)</c> reaches the same cached program implicitly — on this root's
        ///     second call, or on any root of the same structure through the global structural cache;
        ///     the handle makes the compile step explicit and hoistable. A 0-d array leaf is compiled
        ///     as a hoisted parameter (read per evaluation, never streamed).
        ///     A positional tree (<see cref="Input"/> leaves) compiles with
        ///     <see cref="Compile(NPTypeCode[])"/>, which pins its operand dtypes.
        /// </summary>
        /// <returns>The handle over this root's program and its input list.</returns>
        /// <exception cref="InvalidOperationException">The tree is positional: it has <see cref="Input"/> leaves and no
        ///     array.</exception>
        /// <exception cref="ArgumentException">The tree mixes its array leaves with <see cref="Input"/> leaves, which
        ///     have no operand list to read here.</exception>
        public CompiledExpression Compile()
        {
            if (FirstArray() is null && Holds(NDExprContent.Input))
                throw new InvalidOperationException(
                    "expression references no arrays — a positional tree (NDExpr.Input leaves) is compiled " +
                    "with Compile(params NPTypeCode[] inputTypes), which pins the operand dtypes.");

            var program = GetProgram(null, out var inputs, out var supply);
            return new CompiledExpression(this, program, inputs, null, null, supply);
        }

        /// <summary>
        ///     Compile a positional tree (<see cref="Input"/> leaves) for one operand dtype signature —
        ///     <c>inputTypes[i]</c> is the dtype <c>Input(i)</c> will be evaluated against. The handle's
        ///     <see cref="CompiledExpression.Evaluate(NDArray[], NDArray)"/> requires exactly that signature
        ///     (a different one is a <see cref="TypeError"/>, never a silent recompile), so a hot loop
        ///     pays no per-call typing. Every operand the tree reads streams through the iterator (a 0-d operand is a
        ///     stride-0 stream, not a hoisted parameter — the handle knows dtypes, not shapes); one it
        ///     does not read is only checked for its dtype.
        ///     Not the Tier-3C <see cref="Compile(NPTypeCode[], NPTypeCode, string)"/>,
        ///     which emits a raw inner-loop kernel computed entirely at ONE output dtype; this one types
        ///     every node with NumPy's result_type, exactly as <c>np.evaluate</c> does.
        /// </summary>
        /// <param name="inputTypes">The dtype of each positional operand.</param>
        /// <returns>The handle over the program compiled for that signature.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="inputTypes"/> is null.</exception>
        /// <exception cref="ArgumentException">
        /// The signature is empty or names a non-storage dtype, or the tree embeds arrays (mixed binding styles).
        /// </exception>
        /// <exception cref="InvalidOperationException">A leaf names a position past the signature.</exception>
        public CompiledExpression Compile(params NPTypeCode[] inputTypes)
        {
            if (inputTypes is null) throw new ArgumentNullException(nameof(inputTypes));
            if (inputTypes.Length == 0)
                throw new ArgumentException("inputTypes must name at least one operand dtype.", nameof(inputTypes));
            var types = CheckedInputTypes(inputTypes);

            var kernels = Kernels;
            var resolved = NDExprStack.WithRoom(() => ProgramFor(types, kernels));
            _resolved = resolved;
            return new CompiledExpression(this, resolved.Program, null, types, resolved.Sources, resolved.OrNull);
        }

        /// <summary>One signature for validation, cache lookup, type inference and emission.</summary>
        /// <param name="inputTypes">The caller's positional signature, which they can reuse.</param>
        /// <returns>A validated copy, including the types of unused operands.</returns>
        /// <exception cref="ArgumentException">An entry is not a storage dtype.</exception>
        private static NPTypeCode[] CheckedInputTypes(NPTypeCode[] inputTypes)
        {
            var types = (NPTypeCode[])inputTypes.Clone();
            for (int i = 0; i < types.Length; i++)
                if (!types[i].IsNumerical() && types[i] != NPTypeCode.String)
                    throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"inputTypes[{i}] is not a storage dtype."), nameof(inputTypes));
            return types;
        }

        /// <summary>The program of a positional tree for one dtype signature, from the global cache or built now.</summary>
        /// <param name="operands">The dtype of each positional operand.</param>
        /// <param name="kernels">How the kernels are compiled.</param>
        /// <returns>The program and where its inputs come from.</returns>
        /// <exception cref="ArgumentException">The tree embeds arrays.</exception>
        /// <exception cref="InvalidOperationException">A leaf names a position past the signature.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        private NDExprResolution ProgramFor(NPTypeCode[] operands, NDExprKernels kernels)
        {
            var scratch = TakeScratch();
            try
            {
                var h = NDExprStructureHasher.Create();
                scratch.BeginHashing(this);
                HashStructure(ref h, scratch);
                ThrowIfStylesMix(embedded: false, scratch);
                var types = new NPTypeCode[Math.Max(scratch.Count, 1)];
                types[0] = NPTypeCode.Boolean;   // a tree of literals: see NDExprProgram.ReadsNothing
                for (int i = 0; i < scratch.Count; i++)
                    types[i] = scratch.TypeOf(i, operands);
                ulong hash = FinishHash(ref h, types, default, kernels);

                var sources = scratch.ToSources(operands.Length);
                var program = NDExprProgramCache.TryFind(hash, this, scratch, types, default, kernels);
                if (program is null)
                {
                    program = BuildFor(sources, types, mask: null, overScalars: false, scratch);
                    program = NDExprProgramCache.Add(hash, this, program, scratch);
                }

                return new NDExprResolution(program, null, sources, scratch);
            }
            finally
            {
                ReturnScratch(scratch);
            }
        }
    }

    /// <summary>
    ///     An <see cref="NDExpr"/> tree compiled ahead of evaluation — the handle
    ///     <see cref="NDExpr.Compile()"/> / <see cref="NDExpr.Compile(NPTypeCode[])"/> return. Holds the
    ///     bound tree, the resolved dtypes and the fused kernel; <see cref="Evaluate(NDArray)"/> runs the
    ///     per-call work only. Immutable and safe to share across threads (each evaluation builds its own
    ///     iterator). The arrays an embedded-form handle references are the caller's: it neither owns nor
    ///     disposes them, and it reads their CURRENT contents on every evaluation.
    /// </summary>
    [NDBorrowed] // the inputs are the caller's arrays, referenced by the tree itself
    public sealed class CompiledExpression
    {
        private readonly NDExpr _root;
        private readonly NDExprProgram _program;
        private readonly NDArray[] _inputs;             // embedded form; null for the positional form
        private readonly NPTypeCode[] _signature;       // positional form: the dtypes it was compiled for, unread operands included
        private readonly NDExprInputSources _sources;   // positional form: null when the operand list is the input list
        private readonly NDExprSupply _supply;          // the objects the expression calls and its literals' values, or null

        /// <summary>A handle over a compiled program.</summary>
        /// <param name="root">The tree.</param>
        /// <param name="program">Its program.</param>
        /// <param name="inputs">The embedded form's input list, or null.</param>
        /// <param name="signature">The positional form's operand dtypes, or null.</param>
        /// <param name="sources">Where the positional form's inputs come from, or null.</param>
        /// <param name="supply">What the expression brings to its kernels besides arrays, or null.</param>
        internal CompiledExpression(NDExpr root, NDExprProgram program, NDArray[] inputs, NPTypeCode[] signature, NDExprInputSources sources, NDExprSupply supply)
        {
            _supply = supply;
            _root = root;
            _program = program;
            _inputs = inputs;
            _signature = signature;
            _sources = sources;
        }

        /// <summary>The tree this handle was compiled from.</summary>
        public NDExpr Expression => _root;

        /// <summary>True for a positional tree (<see cref="NDExpr.Input"/> leaves, operands supplied per call).</summary>
        public bool IsPositional => _inputs is null;

        /// <summary>True when the root is a reduction (Sum / Prod / Min / Max / Mean / … or a weighted Average), over text
        ///     comparisons too (<c>CountNonzero(NDExpr.Equal(city, "paris"))</c>).</summary>
        public bool IsReduction => _program.IsReduction;

        /// <summary>Number of arrays an evaluation is over: the distinct embedded ones (deduplicated by reference; hoisted 0-d
        ///     parameters count), or the operands a positional handle takes, whether its tree reads each of them or
        ///     not.</summary>
        public int OperandCount => _signature?.Length ?? _inputs.Length;

        /// <summary>The dtype signature this handle is compiled for, one dtype per <see cref="OperandCount"/>, in their
        ///     order.</summary>
        public NPTypeCode[] InputTypes
            => _signature is not null ? (NPTypeCode[])_signature.Clone() : _program.InputTypes.AsSpan(0, _inputs.Length).ToArray();

        /// <summary>The NumPy result dtype of an evaluation (the elementwise output, or the reduction's result).</summary>
        public NPTypeCode ResultType => _program.ResultType;

        /// <summary>
        ///     The NumPy statement this handle evaluates and the dtypes it was compiled for, for a log line or the debugger:
        ///     <c>in0 * in1 + 2.5  # (float64, int32) -> float64</c>. The dtypes are a comment, so the text still runs in Python.
        /// </summary>
        /// <returns>The statement as <see cref="NDExpr.ToString"/> prints it, then <see cref="InputTypes"/> and
        ///     <see cref="ResultType"/>.</returns>
        /// <exception cref="InsufficientExecutionStackException">The expression is deeper than half a million levels.</exception>
        public override string ToString() => $"{_root}  # {NDExprProgram.SignatureText(InputTypes)} -> {ResultType.AsNumpyDtypeName()}";

        /// <summary>
        ///     Evaluate an embedded-array handle over the arrays the tree references (their current contents), with the keywords of
        ///     <see cref="np.evaluate"/> and their meaning there: a masked update of a hot loop is
        ///     <c>handle.Evaluate(x, where: mask)</c>.
        /// </summary>
        /// <param name="out">An optional pre-allocated, writeable result. It joins the broadcast but is never stretched, and may
        ///     alias an input.</param>
        /// <param name="where">An optional bool mask of the elements to write; the others keep what <paramref name="out"/>
        ///     holds.</param>
        /// <param name="dtype">The dtype of a fresh result, cast from <see cref="ResultType"/>; not together with
        ///     <paramref name="out"/>.</param>
        /// <param name="casting">The rule for the cast into <paramref name="out"/>; null for <c>same_kind</c>.</param>
        /// <param name="order">The memory order of a fresh result: <c>'K'</c>, <c>'C'</c>, <c>'F'</c> or <c>'A'</c>.</param>
        /// <returns>The evaluated array (<paramref name="out"/> itself when given).</returns>
        /// <exception cref="InvalidOperationException">The handle is positional — pass its operands; or an array it was compiled
        ///     over has another dtype now, or a 0-d one another rank.</exception>
        /// <exception cref="ObjectDisposedException">An array it was compiled over, <paramref name="out"/> or
        ///     <paramref name="where"/> was disposed.</exception>
        /// <exception cref="Exception">Whatever <see cref="np.evaluate"/> raises for the same keywords and arrays.</exception>
        public NDArray Evaluate(NDArray @out = null, NDArray where = null, DType dtype = null, string casting = null, char order = 'K')
        {
            if (IsPositional)
                throw new InvalidOperationException(
                    string.Create(CultureInfo.InvariantCulture, $"this expression was compiled for {OperandCount} positional operand(s) — pass them: Evaluate(operands, out)."));

            var inputs = _inputs;
            if (!_program.Matches(inputs))
                throw NoLongerApplies();
            var options = Resolve(@out, where, dtype, casting, order);
            if (NDExprOverSubclass.Applies(_root, null))
                return NDExprOverSubclass.Evaluate(_root, null, @out, where, dtype, casting, order);
            return Run(inputs.Length == 0 ? TensorEngine.Default : inputs[0].TensorEngine, inputs, @out, options);
        }

        /// <summary>Checks the keywords of a call as np.evaluate does, in its order, before anything is computed.</summary>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="where">The mask, or null.</param>
        /// <param name="dtype">The dtype of a fresh result, or null.</param>
        /// <param name="casting">The cast rule, or null.</param>
        /// <param name="order">The memory order of a fresh result.</param>
        /// <returns>The resolved keywords.</returns>
        /// <exception cref="NumSharpException"><paramref name="out"/> is read-only (NumPy's <see cref="ValueError"/>).</exception>
        /// <exception cref="ValueError"><paramref name="casting"/> or <paramref name="order"/> is no such rule.</exception>
        /// <exception cref="ArgumentException">Both <paramref name="dtype"/> and <paramref name="out"/>.</exception>
        private static NDEvaluateOptions Resolve(NDArray @out, NDArray where, DType dtype, string casting, char order)
        {
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");
            return where is null && dtype is null && casting is null && order == 'K'
                ? NDEvaluateOptions.OfHandle
                : DefaultEngine.BuildEvaluateOptions(dtype, casting, order, @out is not null, where);
        }

        /// <summary>Evaluates the program with the objects the expression calls and the values of its literals.</summary>
        /// <param name="engine">The engine of the first operand.</param>
        /// <param name="inputs">The program's inputs.</param>
        /// <param name="out">The caller's result array, or null.</param>
        /// <param name="options">The resolved keywords.</param>
        /// <returns>The evaluated array.</returns>
        private NDArray Run(TensorEngine engine, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options)
        {
            if (_supply is null)
                return engine.Evaluate(_program, inputs, @out, options);
            var outer = NDExprSupply.Enter(_supply);
            try
            {
                return engine.Evaluate(_program, inputs, @out, options);
            }
            finally
            {
                NDExprSupply.Leave(outer);
            }
        }

        /// <summary>The refusal of a handle whose arrays changed under it.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private InvalidOperationException NoLongerApplies()
        {
            if (!_program.ParamsStillValid(_inputs))
                return new InvalidOperationException(
                    "a 0-d array this handle was compiled to read as a scalar parameter is no longer 0-d " +
                    "(resized in place) — compile the expression again.");
            return new InvalidOperationException(
                $"this handle was compiled for operand dtypes {NDExprProgram.SignatureText(_program.InputTypes)}, but its arrays are " +
                $"{NDExprProgram.SignatureText(Array.ConvertAll(_inputs, a => a.typecode))} now (replaced in place) — compile the expression again.");
        }

        /// <summary>
        ///     Evaluate a positional handle against <paramref name="operands"/> (<c>Input(i)</c> reads
        ///     <c>operands[i]</c>), which must carry exactly the dtype signature the handle was compiled
        ///     for (<see cref="InputTypes"/>); otherwise a <see cref="TypeError"/>. Shapes broadcast per
        ///     call like a ufunc's.
        /// </summary>
        /// <param name="operands">The positional operands, one per <see cref="NDExpr.Input"/> index.</param>
        /// <param name="out">An optional pre-allocated, writeable result.</param>
        /// <param name="where">An optional bool mask of the elements to write; the others keep what <paramref name="out"/>
        ///     holds.</param>
        /// <param name="dtype">The dtype of a fresh result, cast from <see cref="ResultType"/>; not together with
        ///     <paramref name="out"/>.</param>
        /// <param name="casting">The rule for the cast into <paramref name="out"/>; null for <c>same_kind</c>.</param>
        /// <param name="order">The memory order of a fresh result: <c>'K'</c>, <c>'C'</c>, <c>'F'</c> or <c>'A'</c>.</param>
        /// <returns>The evaluated array (<paramref name="out"/> itself when given).</returns>
        /// <exception cref="ArgumentNullException"><paramref name="operands"/> or one of its entries is null.</exception>
        /// <exception cref="InvalidOperationException">The handle is an embedded-array handle — evaluate it without an operand
        ///     list.</exception>
        /// <exception cref="TypeError">The operands' dtype signature differs from the compiled one.</exception>
        /// <exception cref="ObjectDisposedException">An operand, <paramref name="out"/> or <paramref name="where"/> was
        ///     disposed.</exception>
        /// <exception cref="Exception">Whatever <see cref="np.evaluate"/> raises for the same keywords and arrays.</exception>
        public NDArray Evaluate(NDArray[] operands, NDArray @out = null, NDArray where = null, DType dtype = null, string casting = null, char order = 'K')
        {
            if (operands is null) throw new ArgumentNullException(nameof(operands));
            if (!IsPositional)
                throw new InvalidOperationException(
                    "this expression was compiled over embedded arrays — evaluate it with Evaluate(out).");
            // A callback can let a concurrent evaluation reuse this list. Match the
            // signature against the very same bindings the reduction will read.
            if (_root.Holds(NDExprContent.Call))
                operands = (NDArray[])operands.Clone();
            foreach (var op in operands)
                if (op is null)
                    throw new ArgumentNullException(nameof(operands), "no operand may be null.");
            if (!HasSignature(operands))
            {
                var got = new NPTypeCode[operands.Length];
                for (int i = 0; i < operands.Length; i++)
                    got[i] = operands[i].typecode;
                throw new TypeError(
                    $"compiled expression expects operand dtypes {NDExprProgram.SignatureText(_signature)} " +
                    $"but was called with {NDExprProgram.SignatureText(got)} — compile a handle per signature " +
                    "(NDExpr.Compile(params NPTypeCode[])) or use np.evaluate, which recompiles per signature.");
            }

            var options = Resolve(@out, where, dtype, casting, order);
            if (NDExprOverSubclass.Applies(_root, operands))
                return NDExprOverSubclass.Evaluate(_root, operands, @out, where, dtype, casting, order);
            var inputs = operands;
            if (_sources is not null)
            {
                // Before the choice, so that the refusal counts the operands as the caller does.
                DefaultEngine.ThrowIfDisposed(operands, @out, where);
                inputs = _sources.Pick(operands);
            }

            return Run(operands[0].TensorEngine, inputs, @out, options);
        }

        /// <summary>Whether operands have the dtypes this positional handle was compiled for.</summary>
        /// <param name="operands">The operands of a call.</param>
        /// <returns>True when their number and every dtype agree.</returns>
        private bool HasSignature(NDArray[] operands)
        {
            if (operands.Length != _signature.Length)
                return false;
            for (int i = 0; i < operands.Length; i++)
                if (operands[i].typecode != _signature[i])
                    return false;
            return true;
        }
    }
}
