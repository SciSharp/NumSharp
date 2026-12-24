using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection.Emit;
using System.Text;

// =============================================================================
// NDExpr.ArrayFunctions.cs — functions of NumPy that need their operands whole
// =============================================================================
//
// np.isin looks an element up in all the others, and its second operand has a shape of its own that does not broadcast. No loop
// over elements computes such a function, and none has to: np.evaluate stands for a sequence of NumPy statements, so this is one
// of them. Its operands are evaluated as NumPy would have them, fused and in the layout NumPy gives them (NDExpr.Statements.cs),
// np.isin runs over them, and its result is an input of the rest, which stays fused around it.
//
//     (IsIn(x * 2, keys) & (y > 0))        one pass for x * 2, np.isin, one pass for the rest
//
// So are the running totals, the differences and the area under a curve (NDExpr.Scans.cs) and the quantiles (NDExpr.Quantiles.cs). Such a function says what it
// is in an NDExprArrayFunction: its dtype, its shape (for the error of a statement behind it) and the call. Everything else, the
// temporaries included, is the statement plan's. The call is the engine's member that np.* calls, so everything its function does it
// does here: refuse, lay out its result, write into out= where it takes one. Over a matrix np.* itself is called, from above the
// engine (np.evaluate.Subclass.cs): the class is its to follow.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     A function of NumPy that is computed over whole arrays (see the file header). Immutable; its settings are part of it.
    /// </summary>
    internal abstract class NDExprArrayFunction
    {
        /// <summary>The function's name on <c>np</c>.</summary>
        internal readonly string Name;

        /// <summary>Tells this function and its settings from every other: two nodes with equal keys and equal operands share a
        ///     program. (Of one that an evaluation brings it is the form alone: <see cref="IsBrought"/>.)</summary>
        internal readonly string Key;

        /// <summary>Stores what the function is called.</summary>
        /// <param name="name">Its name on <c>np</c>.</param>
        /// <param name="settings">Its settings, as text that tells any two apart.</param>
        protected NDExprArrayFunction(string name, string settings)
        {
            Name = name;
            Key = $"{name}[{settings}]";
        }

        /// <summary>Copies what another function is called.</summary>
        /// <param name="function">The function.</param>
        private protected NDExprArrayFunction(NDExprArrayFunction function)
        {
            Name = function.Name;
            Key = function.Key;
        }

        /// <summary>Whether NumPy has no such function. A matrix among its operands then gives the result its class, as it gives it to the
        ///     result of a ufunc; the functions that NumPy has follow their own rules (<c>NDExprOverSubclass.CallOver</c>).</summary>
        internal virtual bool IsNumSharpsOwn => false;

        /// <summary>How a caller writes the function, for messages.</summary>
        internal string CalledAs => (IsNumSharpsOwn ? "NDExpr." : "np.") + Name;

        /// <summary>
        ///     Whether the function holds numbers or delegates of the caller's, as the body of a scan does. Every evaluation then
        ///     brings its own function along, like a delegate (NDExpr.Callees.cs); a program, which outlives the expression and
        ///     serves every other one of the same form, only knows its number and <see cref="AsProgramsKnowIt"/>.
        /// </summary>
        internal virtual bool IsBrought => false;

        /// <summary>Whether an operand is read element by element beside others, as those of a scan are. A shift in one of them shortens them
        ///     all (NDExpr.Shifts.cs).</summary>
        /// <param name="operand">The operand's position.</param>
        /// <param name="count">How many operands there are.</param>
        /// <returns>False for an operand that is an array of its own.</returns>
        internal virtual bool ReadsTogether(int operand, int count) => false;

        /// <summary>The function without what belongs to the caller: enough to say what dtype and what shape it gives.</summary>
        /// <returns>This function when nothing does.</returns>
        internal virtual NDExprArrayFunction AsProgramsKnowIt() => this;

        /// <summary>The function a statement runs.</summary>
        /// <param name="function">The one its program knows.</param>
        /// <param name="number">Its number among the objects that the evaluation brings, or -1.</param>
        /// <returns>The caller's own, or <paramref name="function"/>.</returns>
        internal static NDExprArrayFunction Current(NDExprArrayFunction function, int number)
            => number < 0 ? function : (NDExprArrayFunction)NDExprSupply.CurrentCallees()[number];

        /// <summary>
        ///     The dtype of the function's result.
        /// </summary>
        /// <param name="operands">The operands' dtypes; a literal has that of its C# type (<see cref="NDExprTypeInfo.Own"/>).</param>
        /// <returns>The dtype.</returns>
        /// <exception cref="Exception">NumPy's refusal of operands of these dtypes.</exception>
        internal abstract NPTypeCode TypeOf(NDExprTypeInfo[] operands);

        /// <summary>
        ///     The shape of the function's result, for the error of a later statement that does not fit it.
        /// </summary>
        /// <param name="operands">The operands' shapes.</param>
        /// <param name="result">Receives it.</param>
        /// <returns>False when the function refuses operands of these shapes, which it says itself when it runs.</returns>
        internal abstract bool TryShapeOver(Shape[] operands, out Shape result);

        /// <summary>Whether NumPy's function has an <c>out=</c>. At the root of an expression it gets the evaluation's, with its own rules
        ///     about it; the result of any other is copied into it, as an elementwise one is.</summary>
        internal virtual bool HasOut => false;

        /// <summary>Calls the function.</summary>
        /// <param name="engine">The engine that evaluates the expression.</param>
        /// <param name="operands">The operands, plain arrays: the caller's, or temporaries of the evaluation.</param>
        /// <param name="out">The evaluation's <c>out=</c> for a function that takes it (<see cref="HasOut"/>), or null.</param>
        /// <returns><paramref name="out"/>, a fresh array, a view of an operand, or the operand itself.</returns>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        internal abstract NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out);

        /// <summary>
        ///     The dtype that a call over a few ones gives, for a function whose rules are long: what it does is what the node says.
        /// </summary>
        /// <param name="function">The function, or this one with an axis that a row has.</param>
        /// <param name="operands">The operands' dtypes. A literal is one of its kind.</param>
        /// <returns>The dtype. For text, text: such a call is a stage, whose result says what it is. float64 for operands that the
        ///     function refuses.</returns>
        /// <remarks>np.percentile of bools looks at the percentages and the axis before it comes to subtract two bools. Refused here, its
        ///     first complaint would be its last; so the call itself refuses.</remarks>
        private protected static NPTypeCode DtypeOverOnes(NDExprArrayFunction function, NDExprTypeInfo[] operands)
        {
            var ones = new NDArray[operands.Length];
            try
            {
                using var number = NDArray.Scalar(1);
                for (int i = 0; i < ones.Length; i++)
                {
                    if (operands[i].Own == NPTypeCode.String)
                        return NPTypeCode.String;
                    ones[i] = number.astype(operands[i].Own);
                    if (operands[i].IsWeak)
                        NDArray.MarkAsCSharpLiteral(ones[i]);
                    else
                        ones[i].Storage.SetShapeUnsafe(new Shape(1));   // a row of one: a 0-d operand has rules of its own
                }

                using var result = function.Run(TensorEngine.Default, ones, null);
                return result.typecode;
            }
            catch (Exception)
            {
                return NPTypeCode.Double;
            }
            finally
            {
                foreach (var one in ones)
                    one?.Dispose();
            }
        }

        /// <summary>Writes the call.</summary>
        /// <param name="formula">Receives the text.</param>
        /// <param name="operands">The operands.</param>
        internal abstract void Write(NDExprFormula formula, NDExpr[] operands);
    }

    /// <summary>
    ///     A call of an <see cref="NDExprArrayFunction"/>. A program that holds one runs it as a statement
    ///     (<see cref="NDExprStatementPlan"/>); no kernel ever sees it.
    /// </summary>
    internal sealed partial class ArrayFunctionNode : NDExpr
    {
        /// <summary>The function; in a program, what the program knows of it.</summary>
        internal readonly NDExprArrayFunction Function;

        /// <summary>Which of the objects that an evaluation brings the function is, once bound
        ///     (<see cref="NDExprArrayFunction.IsBrought"/>); else -1.</summary>
        internal readonly int Number = -1;

        private readonly NDExpr[] _operands;

        /// <summary>Builds the call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="operands">Its operands; the node keeps the array.</param>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        internal ArrayFunctionNode(NDExprArrayFunction function, params NDExpr[] operands)
        {
            Function = function;
            foreach (var operand in operands)
                Reads(operand, function.Name);
            _operands = operands;
            Is(NDExprContent.ArrayFunction);
        }

        /// <summary>The bound form of a call whose function the evaluation brings.</summary>
        /// <param name="function">What the program knows of the function.</param>
        /// <param name="number">The function's number, or -1.</param>
        /// <param name="operands">The operands.</param>
        private ArrayFunctionNode(NDExprArrayFunction function, int number, NDExpr[] operands) : this(function, operands) => Number = number;

        /// <inheritdoc/>
        internal override int OperandCount => _operands.Length;

        /// <inheritdoc/>
        internal override NDExpr OperandAt(int index) => (uint)index < (uint)_operands.Length ? _operands[index] : base.OperandAt(index);

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result) => Function.TryShapeOver(operands, out result);

        /// <summary>The same call over other operands.</summary>
        /// <param name="operands">What takes the place of each, by position; not kept.</param>
        /// <returns>This node when none of them changed.</returns>
        internal ArrayFunctionNode Over(NDExpr[] operands) => Over(i => operands[i], Number);

        /// <summary>The same call over other operands.</summary>
        /// <param name="operands">What takes the place of each, by position.</param>
        /// <param name="number">The function's number, or -1.</param>
        /// <returns>This node when neither changed.</returns>
        private ArrayFunctionNode Over(Func<int, NDExpr> operands, int number)
        {
            var own = new NDExpr[_operands.Length];
            bool same = number == Number;
            for (int i = 0; i < own.Length; i++)
                same &= ReferenceEquals(own[i] = operands(i), _operands[i]);
            return same ? this : new ArrayFunctionNode(number == Number ? Function : Function.AsProgramsKnowIt(), number, own);
        }

        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var operands = new NDExprTypeInfo[_operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                operands[i] = _operands[i].InferType(inputTypes, nodeTypes);
                ResolveChild(_operands[i], operands[i], operands[i].Own, nodeTypes);
            }

            return NDExprTypeInfo.Strong(nodeTypes[this] = Function.TypeOf(operands));
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types) => false;

        /// <inheritdoc/>
        /// <exception cref="NotSupportedException">Always: a raw kernel (<see cref="NDExpr.Compile(NPTypeCode[], NPTypeCode, string)"/>)
        ///     has no arrays to give the function; np.evaluate runs it as a statement.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw NoKernel();

        /// <inheritdoc/>
        /// <exception cref="NotSupportedException">Always (see <see cref="EmitScalar"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => throw NoKernel();

        /// <summary>The refusal of a kernel over this node.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private NotSupportedException NoKernel()
            => new($"{Function.CalledAs} needs its operands whole, so it has no element-wise kernel. Evaluate the expression with np.evaluate, which runs it as a statement.");

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.ArrayFunction, Function.Key.GetHashCode());
            if (Function.IsBrought)
                h.Add((ulong)(Number < 0 ? operands.NumberOf(Function) : Number));   // before the operands, as binding takes it
            h.Add((ulong)_operands.Length);
            foreach (var operand in _operands)
                operand.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not ArrayFunctionNode other || other.Function.Key != Function.Key || other._operands.Length != _operands.Length
                || other.Number != (Function.IsBrought && Number < 0 ? operands.IndexOf(Function) : Number))
                return false;
            for (int i = 0; i < _operands.Length; i++)
                if (!_operands[i].StructureEquals(other._operands[i], operands))
                    return false;
            return true;
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(Function.Key);
            if (Number >= 0)
                sb.Append('#').Append(Number);   // two of one form are two: their numbers and delegates may differ
            sb.Append('(');
            for (int i = 0; i < _operands.Length; i++)
            {
                if (i > 0)
                    sb.Append(',');
                nodes.Write(_operands[i]);
            }

            sb.Append(')');
        }

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => Function.Write(formula, _operands);

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            int number = Function.IsBrought && Number < 0 && !ctx.KeepsLeaves ? ctx.NumberOf(Function) : Number;
            return Over(i => _operands[i].BindArrays(ctx), number);
        }

        /// <inheritdoc/>
        /// <remarks>With text among its operands it is a stage; the call is the same.</remarks>
        internal override NDExprLowered LowerNode(NDExprTextLowering ctx)
        {
            var lowered = new NDExprLowered[_operands.Length];
            bool isText = false;
            for (int i = 0; i < lowered.Length; i++)
            {
                lowered[i] = _operands[i].LowerText(ctx);
                isText |= lowered[i].IsText;
            }

            if (!isText)
                return NDExprLowered.Numeric(Over(i => lowered[i].Node, Number));
            var operands = new NDExprStageOperand[lowered.Length];
            for (int i = 0; i < operands.Length; i++)
                operands[i] = ctx.Operand(lowered[i], _operands[i]);
            return ctx.AddStage(new NDExprArrayFunctionStage(Function, Number, operands));
        }
    }

    /// <summary>An <see cref="NDExprArrayFunction"/> as a statement before the fused rest.</summary>
    internal sealed class NDExprArrayStatement : NDExprStatement
    {
        private readonly NDExprArrayFunction _function;
        private readonly int _number;

        /// <summary>Stores the call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="number">Its number among the objects that the evaluation brings, or -1.</param>
        /// <param name="dtype">The dtype of its result.</param>
        /// <param name="operands">Its operands.</param>
        internal NDExprArrayStatement(NDExprArrayFunction function, int number, NPTypeCode dtype, NDExprStatementOperand[] operands) : base(dtype, operands)
        {
            _function = function;
            _number = number;
        }

        /// <inheritdoc/>
        internal override bool TakesOut => _function.HasOut;

        /// <inheritdoc/>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        /// <remarks>In a scope of its own: an engine's member leaves its temporaries to the scope of the np.* function that calls it,
        ///     and here no such function does.</remarks>
        [NDScoped]
        internal override NDArray Run(DefaultEngine engine, NDArray[] args, NDArray @out, NDArray where)
        {
            var result = NDExprArrayFunction.Current(_function, _number).Run(engine, args, @out);
            // An evaluation answers with an array, where the function may have given NumPy's scalar.
            return ReferenceEquals(result, @out) ? result : DefaultEngine.AsOwnWriteableResult(result);
        }
    }

    /// <summary>An <see cref="NDExprArrayFunction"/> with a text operand.</summary>
    internal sealed class NDExprArrayFunctionStage : NDExprTextStage
    {
        private readonly NDExprArrayFunction _function;
        private readonly int _number;

        /// <summary>Stores the call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="number">Its number among the objects that the evaluation brings, or -1.</param>
        /// <param name="operands">Its operands.</param>
        internal NDExprArrayFunctionStage(NDExprArrayFunction function, int number, NDExprStageOperand[] operands)
            : base(function.Name, function.TypeOf(Array.ConvertAll(operands, _ => NDExprTypeInfo.Strong(NPTypeCode.String))), operands)
        {
            _function = function;
            _number = number;
        }

        /// <inheritdoc/>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        /// <remarks>In a scope of its own, for the reason that <see cref="NDExprArrayStatement.Run"/> is.</remarks>
        [NDScoped]
        internal override NDArray Execute(DefaultEngine engine, NDArray[] args)
        {
            var result = NDExprArrayFunction.Current(_function, _number).Run(engine, args, null);
            // A stage's result is the call's own, whatever the function hands back.
            return Array.Exists(args, arg => ReferenceEquals(arg, result)) ? result.copy('K') : DefaultEngine.AsOwnWriteableResult(result);
        }
    }

    // ---- the functions --------------------------------------------------------------------------------------------------------

    /// <summary><c>np.isin</c>: whether each element of one array is among those of another.</summary>
    internal sealed class NDExprIsIn : NDExprArrayFunction
    {
        /// <summary>Whether neither array has an element twice.</summary>
        internal readonly bool IsUnique;

        /// <summary>Whether an element that is not there gives True.</summary>
        internal readonly bool IsInverted;

        /// <summary>The algorithm, or null.</summary>
        internal readonly string Kind;

        /// <summary>Stores the settings.</summary>
        /// <param name="assume_unique">Whether neither array has an element twice.</param>
        /// <param name="invert">Whether an element that is not there gives True.</param>
        /// <param name="kind">The algorithm: <c>"sort"</c>, <c>"table"</c>, or null for np.isin's choice.</param>
        internal NDExprIsIn(bool assume_unique, bool invert, string kind) : base("isin", $"{assume_unique},{invert},{kind}")
        {
            IsUnique = assume_unique;
            IsInverted = invert;
            Kind = kind;
        }

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => NPTypeCode.Boolean;

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0];
            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out) => engine.Isin(operands[0], operands[1], IsUnique, IsInverted, Kind);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.isin(");
            formula.Alone(operands[0]);
            formula.Write(", ");
            formula.Alone(operands[1]);
            if (IsUnique)
                formula.Keyword("assume_unique", "True");
            if (IsInverted)
                formula.Keyword("invert", "True");
            if (Kind is not null)
                formula.Keyword("kind", Backends.Printing.PyRepr.Str(Kind));
            formula.Write(")");
        }
    }

    /// <summary><c>np.nan_to_num</c> with an array among its fills, which it copies into x where x has a NaN or an infinity: the
    ///     fill broadcasts to x and never the other way round.</summary>
    internal sealed class NDExprArrayNanToNum : NDExprArrayFunction
    {
        private readonly int _given;   // a bit for each fill that is an operand: nan, posinf, neginf

        /// <summary>Stores which fills are given.</summary>
        /// <param name="given">A bit for each.</param>
        internal NDExprArrayNanToNum(int given) : base("nan_to_num", FormattableString.Invariant($"{given}")) => _given = given;

        /// <summary>One of the fills.</summary>
        /// <typeparam name="T">What the operands are here.</typeparam>
        /// <param name="operands">The operands of the call.</param>
        /// <param name="which">0, 1 or 2: for a NaN, +inf or -inf.</param>
        /// <returns>The fill, or null when it was left out.</returns>
        internal T Fill<T>(T[] operands, int which) where T : class
        {
            int at = 1;
            for (int i = 0; i < which; i++)
                at += _given >> i & 1;
            return (_given >> which & 1) != 0 ? operands[at] : null;
        }

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[0].Own;

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[0];
            for (int i = 1; i < operands.Length; i++)
                if (!DefaultEngine.TryBroadcast(new[] { result, operands[i] }, out var joint) || !joint.dimensions.AsSpan().SequenceEqual(result.dimensions))
                    return false;   // it does not go into x
            return true;
        }

        /// <inheritdoc/>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            => engine.NanToNum(operands[0], true, Fill(operands, 0), Fill(operands, 1), Fill(operands, 2));

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.nan_to_num(");
            formula.Alone(operands[0]);
            formula.Keyword("nan", Fill(operands, 0));
            formula.Keyword("posinf", Fill(operands, 1));
            formula.Keyword("neginf", Fill(operands, 2));
            formula.Write(")");
        }
    }

    /// <summary><c>np.take</c>: the elements of an array at given positions along an axis.</summary>
    internal sealed class NDExprTake : NDExprArrayFunction
    {
        /// <summary>The axis, or null.</summary>
        internal readonly int? Axis;

        /// <summary>What an index out of range is.</summary>
        internal readonly string Mode;

        /// <summary>Stores the settings.</summary>
        /// <param name="axis">The axis, or null for the elements in row-major order.</param>
        /// <param name="mode">What an index out of range is: <c>"raise"</c>, <c>"wrap"</c> or <c>"clip"</c>.</param>
        internal NDExprTake(int? axis, string mode) : base("take", $"{axis},{mode}")
        {
            Axis = axis;
            Mode = mode;
        }

        /// <inheritdoc/>
        internal override bool HasOut => true;

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[0].Own;

        /// <inheritdoc/>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = operands[1];
            if (Axis is not { } axis)
                return true;
            var dims = operands[0].dimensions;
            int nd = Math.Max(dims.Length, 1);   // a number counts as a row of one
            if (axis < -nd || axis >= nd)
                return false;
            int at = axis < 0 ? axis + nd : axis;
            var taken = new List<long>(dims.AsSpan(0, at).ToArray());
            taken.AddRange(result.dimensions);
            if (at + 1 < dims.Length)
                taken.AddRange(dims.AsSpan(at + 1).ToArray());
            result = new Shape(taken.ToArray(), copy: false);
            return true;
        }

        /// <inheritdoc/>
        /// <remarks>np.take converts its mode before it looks at anything else.</remarks>
        internal override NDArray Run(TensorEngine engine, NDArray[] operands, NDArray @out)
            => UnmanagedStorage.TakeFrom(operands[0], operands[1], Axis, @out, ClipModes.ClipmodeConverter(Mode));

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.take(");
            formula.Alone(operands[0]);
            formula.Write(", ");
            formula.Alone(operands[1]);
            if (Axis is { } axis)
                formula.Keyword("axis", axis.ToString(CultureInfo.InvariantCulture));
            if (Mode != "raise")
                formula.Keyword("mode", Mode is null ? "None" : Backends.Printing.PyRepr.Str(Mode));
            formula.Write(")");
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     The elements of an expression at given positions, <c>np.take</c>: a table looked up, <c>Take(palette, pixels, 0) * gain</c>,
        ///     or rows chosen by number.
        /// </summary>
        /// <param name="a">Where to take from.</param>
        /// <param name="indices">The positions, integers of any shape, or an expression of them. It takes no part in a broadcast.</param>
        /// <param name="axis">The axis they count along; null to count the elements in row-major order.</param>
        /// <param name="mode">What an index out of range is: <c>"raise"</c> an <see cref="IndexError"/>, <c>"wrap"</c> around, or
        ///     <c>"clip"</c> to the ends, which then has no negative ones.</param>
        /// <returns>The node. Its shape is that of <paramref name="indices"/>, put in the place of the axis.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="indices"/> is null.</exception>
        /// <remarks>A statement of its own: both operands are computed into arrays first. What np.take refuses (a mode it does not have,
        ///     indices that are no integers, an axis that is not there) the evaluation refuses.</remarks>
        public static NDExpr Take(NDExpr a, NDExpr indices, int? axis = null, string mode = "raise") => new ArrayFunctionNode(new NDExprTake(axis, mode), a, indices);

        /// <summary>
        ///     Whether each element of an expression is among those of another, <c>np.isin</c>: a bool for each. It replaces a chain of
        ///     comparisons, <c>IsIn(code, keys) &amp; (price &gt; 0)</c>.
        /// </summary>
        /// <param name="element">What to look up.</param>
        /// <param name="test_elements">Where to look it up: an array of any shape, which takes no part in the broadcast, or an
        ///     expression.</param>
        /// <param name="assume_unique">Whether neither has an element twice; it can be faster. Wrong when it is not true.</param>
        /// <param name="invert">Whether to ask for the elements that are not there: faster than <c>!IsIn(...)</c>.</param>
        /// <param name="kind">The algorithm, <c>"sort"</c> or <c>"table"</c> (integers of a small range, more memory); null lets
        ///     np.isin choose.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="element"/> or <paramref name="test_elements"/> is null.</exception>
        /// <remarks>A statement of its own: both operands are computed into arrays first. A <paramref name="kind"/> that np.isin does
        ///     not have is refused by the evaluation. Text is looked up as well.</remarks>
        public static NDExpr IsIn(NDExpr element, NDExpr test_elements, bool assume_unique = false, bool invert = false, string kind = null)
            => new ArrayFunctionNode(new NDExprIsIn(assume_unique, invert, kind), element, test_elements);
    }
}
