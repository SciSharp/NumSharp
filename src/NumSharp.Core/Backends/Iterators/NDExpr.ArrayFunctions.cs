using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Text;

// =============================================================================
// NDExpr.ArrayFunctions.cs — functions of NumPy that need their operands whole
// =============================================================================
//
// np.isin looks an element up in all the others, and its second operand has a shape of its own that does not broadcast. No loop
// over elements computes such a function, and none has to: np.evaluate stands for a sequence of NumPy statements, so this is one
// of them. Its operands are evaluated as NumPy would have them, fused and in the layout NumPy gives them (NDExpr.Statements.cs),
// the engine's own function runs over them, and its result is an input of the rest, which stays fused around it.
//
//     (IsIn(x * 2, keys) & (y > 0))        one pass for x * 2, np.isin, one pass for the rest
//
// Such a function says what it is in an NDExprArrayFunction: its dtype, its shape (for the error of a statement behind it) and the
// call. Everything else, the temporaries included, is the statement plan's.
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
        ///     program.</summary>
        internal readonly string Key;

        /// <summary>Stores what the function is called.</summary>
        /// <param name="name">Its name on <c>np</c>.</param>
        /// <param name="settings">Its settings, as text that tells any two apart.</param>
        protected NDExprArrayFunction(string name, string settings)
        {
            Name = name;
            Key = $"{name}[{settings}]";
        }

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
        /// <returns>The dimensions.</returns>
        internal abstract Shape ShapeOf(Shape[] operands);

        /// <summary>Runs the function.</summary>
        /// <param name="engine">The engine that evaluates the call.</param>
        /// <param name="operands">The operands: the caller's arrays, or temporaries of the evaluation.</param>
        /// <returns>A fresh array, or a view of an operand.</returns>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        internal abstract NDArray Run(DefaultEngine engine, NDArray[] operands);

        /// <summary>Whether the result has the class of an operand that is a matrix or a chararray.</summary>
        internal virtual bool KeepsSubclass => false;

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
        /// <summary>The function.</summary>
        internal readonly NDExprArrayFunction Function;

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

        /// <inheritdoc/>
        internal override int OperandCount => _operands.Length;

        /// <inheritdoc/>
        internal override NDExpr OperandAt(int index) => (uint)index < (uint)_operands.Length ? _operands[index] : base.OperandAt(index);

        /// <inheritdoc/>
        internal override bool KeepsSubclass(NDArray[] operands) => Function.KeepsSubclass;

        /// <inheritdoc/>
        /// <remarks>What the function refuses it refuses itself, when it runs.</remarks>
        internal override bool TryShapeOver(Shape[] operands, out Shape result)
        {
            result = Function.ShapeOf(operands);
            return true;
        }

        /// <summary>The same call over other operands.</summary>
        /// <param name="operands">What takes the place of each, by position.</param>
        /// <returns>This node when none of them changed.</returns>
        private ArrayFunctionNode Over(Func<int, NDExpr> operands)
        {
            var own = new NDExpr[_operands.Length];
            bool same = true;
            for (int i = 0; i < own.Length; i++)
                same &= ReferenceEquals(own[i] = operands(i), _operands[i]);
            return same ? this : new ArrayFunctionNode(Function, own);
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
            => new($"np.{Function.Name} needs its operands whole, so it has no element-wise kernel. Evaluate the expression with np.evaluate, which runs it as a statement.");

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.ArrayFunction, Function.Key.GetHashCode());
            h.Add((ulong)_operands.Length);
            foreach (var operand in _operands)
                operand.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not ArrayFunctionNode other || other.Function.Key != Function.Key || other._operands.Length != _operands.Length)
                return false;
            for (int i = 0; i < _operands.Length; i++)
                if (!_operands[i].StructureEquals(other._operands[i], operands))
                    return false;
            return true;
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(Function.Key).Append('(');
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
        internal override NDExpr BindNode(NDExprBindContext ctx) => Over(i => _operands[i].BindArrays(ctx));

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
                return NDExprLowered.Numeric(Over(i => lowered[i].Node));
            var operands = new NDExprStageOperand[lowered.Length];
            for (int i = 0; i < operands.Length; i++)
                operands[i] = ctx.Operand(lowered[i], _operands[i]);
            return ctx.AddStage(new NDExprArrayFunctionStage(Function, operands));
        }
    }

    /// <summary>An <see cref="NDExprArrayFunction"/> as a statement before the fused rest.</summary>
    internal sealed class NDExprArrayStatement : NDExprStatement
    {
        private readonly NDExprArrayFunction _function;

        /// <summary>Stores the call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="dtype">The dtype of its result.</param>
        /// <param name="operands">Its operands.</param>
        internal NDExprArrayStatement(NDExprArrayFunction function, NPTypeCode dtype, NDExprStatementOperand[] operands) : base(dtype, operands) => _function = function;

        /// <inheritdoc/>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        internal override NDArray Run(DefaultEngine engine, NDArray[] args, NDArray @out, NDArray where) => _function.Run(engine, args);
    }

    /// <summary>An <see cref="NDExprArrayFunction"/> with a text operand.</summary>
    internal sealed class NDExprArrayFunctionStage : NDExprTextStage
    {
        private readonly NDExprArrayFunction _function;

        /// <summary>Stores the call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="operands">Its operands.</param>
        internal NDExprArrayFunctionStage(NDExprArrayFunction function, NDExprStageOperand[] operands)
            : base(function.Name, function.TypeOf(Array.ConvertAll(operands, _ => NDExprTypeInfo.Strong(NPTypeCode.String))), operands) => _function = function;

        /// <inheritdoc/>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        internal override NDArray Execute(DefaultEngine engine, NDArray[] args) => _function.Run(engine, args);
    }

    // ---- the functions --------------------------------------------------------------------------------------------------------

    /// <summary><c>np.isin</c>: whether each element of one array is among those of another.</summary>
    internal sealed class NDExprIsIn : NDExprArrayFunction
    {
        private readonly bool _isUnique;
        private readonly bool _isInverted;
        private readonly string _kind;

        /// <summary>Stores the settings.</summary>
        /// <param name="assume_unique">Whether neither array has an element twice.</param>
        /// <param name="invert">Whether an element that is not there gives True.</param>
        /// <param name="kind">The algorithm: <c>"sort"</c>, <c>"table"</c>, or null for np.isin's choice.</param>
        internal NDExprIsIn(bool assume_unique, bool invert, string kind) : base("isin", $"{assume_unique},{invert},{kind}")
        {
            _isUnique = assume_unique;
            _isInverted = invert;
            _kind = kind;
        }

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => NPTypeCode.Boolean;

        /// <inheritdoc/>
        internal override Shape ShapeOf(Shape[] operands) => operands[0];

        /// <inheritdoc/>
        internal override NDArray Run(DefaultEngine engine, NDArray[] operands) => engine.Isin(operands[0], operands[1], _isUnique, _isInverted, _kind);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.isin(");
            formula.Alone(operands[0]);
            formula.Write(", ");
            formula.Alone(operands[1]);
            if (_isUnique)
                formula.Keyword("assume_unique", "True");
            if (_isInverted)
                formula.Keyword("invert", "True");
            if (_kind is not null)
                formula.Keyword("kind", Backends.Printing.PyRepr.Str(_kind));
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
        private T Fill<T>(T[] operands, int which) where T : class
        {
            int at = 1;
            for (int i = 0; i < which; i++)
                at += _given >> i & 1;
            return (_given >> which & 1) != 0 ? operands[at] : null;
        }

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands) => operands[0].Own;

        /// <inheritdoc/>
        internal override Shape ShapeOf(Shape[] operands) => operands[0];

        /// <inheritdoc/>
        internal override bool KeepsSubclass => true;

        /// <inheritdoc/>
        internal override NDArray Run(DefaultEngine engine, NDArray[] operands) => engine.NanToNum(operands[0], true, Fill(operands, 0), Fill(operands, 1), Fill(operands, 2));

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

    public abstract partial class NDExpr
    {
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
