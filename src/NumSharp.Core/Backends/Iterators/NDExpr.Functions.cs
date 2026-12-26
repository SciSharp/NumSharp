using System;
using System.Collections.Generic;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Functions.cs — functions of NumPy that other nodes compute
// =============================================================================
//
// np.sinc is four statements with a constant that depends on the dtype. np.i0 is another method for every float dtype,
// np.float_power is pow in float64 whatever the operands are, and np.nan_to_num puts the largest number of the dtype in the
// place of an infinity. None of them is a loop of a kernel, and none can be written out by a factory, which knows no dtypes.
//
// So each is ONE node, FunctionNode, until the dtypes are known. It is typed, compared, laid out and printed as the function it
// is, and a compile begins by putting the nodes in its place that compute it (Expand), as it does with np.select. Those are the
// ordinary ones, so what can be vectorized is, and what cannot runs in the loop its neighbours leave it (NDExpr.Blocks.cs). A
// scalar method of the library, where the function is one, is a call like NDExpr.Call's without its precautions: it has no
// memory, so it may be computed twice, or for an element nobody asked for (CallNode.OfLibrary).
//
// What a function is to NumPy is said once, in its NDExprFunction. The engine's np.sinc and np.i0 evaluate the same nodes.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     A function of NumPy that is computed by other nodes, chosen once the dtypes of its operands are known (see the file
    ///     header). Immutable; one object per function, which is its identity.
    /// </summary>
    internal abstract class NDExprFunction
    {
        /// <summary>The function's name on <c>np</c>.</summary>
        internal readonly string Name;

        /// <summary>Tells this function from every other one, its settings included: two nodes with equal keys and equal operands
        ///     share a program.</summary>
        internal readonly string Key;

        /// <summary>Stores what the function is called.</summary>
        /// <param name="name">Its name on <c>np</c>.</param>
        /// <param name="key">What tells it apart when the name does not; null for the name.</param>
        protected NDExprFunction(string name, string key = null)
        {
            Name = name;
            Key = key ?? name;
        }

        /// <summary>
        ///     The dtype of the function's result.
        /// </summary>
        /// <param name="operands">The operands' dtypes. A literal among them says so, and has the dtype of its C# type
        ///     (<see cref="NDExprTypeInfo.Own"/>) unless it is given another.</param>
        /// <param name="literals">Per operand the dtype a literal there becomes, its own to begin with.</param>
        /// <returns>The dtype.</returns>
        /// <exception cref="Exception">NumPy's refusal of operands of these dtypes.</exception>
        internal abstract NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals);

        /// <summary>
        ///     The nodes that compute the function.
        /// </summary>
        /// <param name="operands">The operands. None is a bare literal: each has the dtype beside it.</param>
        /// <param name="types">Their dtypes.</param>
        /// <returns>An expression with the dtype <see cref="TypeOf"/> gives. An operand may be read several times: it is computed
        ///     once.</returns>
        internal abstract NDExpr Expand(NDExpr[] operands, NPTypeCode[] types);

        /// <summary>
        ///     The function itself over whole arrays, for operands of which one is text: it answers, or refuses in NumPy's words.
        /// </summary>
        /// <param name="engine">The engine that evaluates the call.</param>
        /// <param name="operands">The operands.</param>
        /// <returns>A fresh array.</returns>
        /// <exception cref="Exception">NumPy's refusal.</exception>
        internal abstract NDArray OverText(DefaultEngine engine, NDArray[] operands);

        /// <summary>Whether the nodes of <see cref="Expand"/> raise for some elements, or for all, whatever the dtypes are: the function
        ///     is then computed for the elements NumPy computes it for, whether or not something reads them
        ///     (<see cref="NDExpr.MayRaise"/>).</summary>
        internal virtual bool MayRaise => false;

        /// <summary>The dtype of <see cref="OverText"/>'s answer; text when it never gives one.</summary>
        internal virtual NPTypeCode TextResult => NPTypeCode.String;

        /// <summary>How the result lies in memory.</summary>
        /// <param name="first">The dtype of the first operand.</param>
        /// <returns>The rule; a ufunc's unless a function says otherwise.</returns>
        internal virtual NDExprLayout LayoutOver(NPTypeCode first) => NDExprLayout.LikeTheOperands;

        /// <summary>Whether the result has the class of an operand that is a matrix.</summary>
        /// <param name="first">The first operand.</param>
        /// <param name="operands">The operands of a positional expression, or null.</param>
        /// <returns>True for a ufunc, and for a function that computes with x itself; false for one that makes an array of its
        ///     own.</returns>
        internal virtual bool KeepsSubclass(NDExpr first, NDArray[] operands) => true;

        /// <summary>Whether the call was written as a comparison operator (<see cref="NDExpr.IsOperator"/>), which is how it prints
        ///     then.</summary>
        internal virtual bool IsOperator => false;

        /// <summary>Writes the call.</summary>
        /// <param name="formula">Receives the text.</param>
        /// <param name="operands">The operands.</param>
        internal virtual void Write(NDExprFormula formula, NDExpr[] operands) => formula.Ufunc("np." + Name, operands);

        /// <summary>A method of the library, found by its name and parameters.</summary>
        /// <param name="type">The class that has it.</param>
        /// <param name="name">Its name.</param>
        /// <param name="parameters">The types of its parameters.</param>
        /// <returns>The method.</returns>
        /// <exception cref="MissingMethodException">There is none: it was renamed, which the first use tells.</exception>
        private protected static MethodInfo Method(Type type, string name, params Type[] parameters)
            => type.GetMethod(name, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic, null, parameters, null) ?? throw new MissingMethodException(type.FullName, name);

        /// <summary>NumPy's refusal of operands a ufunc has no loop for.</summary>
        /// <param name="ufunc">The ufunc's name.</param>
        /// <returns>The exception, for the caller to throw.</returns>
        private protected static TypeError NoLoop(string ufunc) => new(
            $"ufunc '{ufunc}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");

        /// <summary>A number that has a dtype, for a place where nothing beside it gives it one: np.where of two Python floats is
        ///     float64.</summary>
        /// <param name="value">The number.</param>
        /// <param name="type">The dtype.</param>
        /// <returns>The number, computed before the loop (NDExpr.Numbers.cs).</returns>
        private protected static NDExpr Literal(double value, NPTypeCode type) => NDExpr.Cast(value, type);

        /// <summary>An operand at another dtype.</summary>
        /// <param name="operand">The operand.</param>
        /// <param name="from">Its dtype.</param>
        /// <param name="to">The dtype asked for.</param>
        /// <returns>The operand itself when it has it.</returns>
        private protected static NDExpr At(NDExpr operand, NPTypeCode from, NPTypeCode to) => from == to ? operand : NDExpr.Cast(operand, to);
    }

    /// <summary>
    ///     A call of an <see cref="NDExprFunction"/>: one value to every pass, until a compile replaces it by what computes it.
    /// </summary>
    public sealed partial class FunctionNode : NDExpr
    {
        /// <summary>The function.</summary>
        internal readonly NDExprFunction Function;

        /// <summary>The operation name, independent of the compiled kernel.</summary>
        public string Name => Function.Name;

        private readonly NDExpr[] _operands;

        /// <summary>Builds the call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="operands">Its operands; the node keeps the array.</param>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        internal FunctionNode(NDExprFunction function, params NDExpr[] operands)
        {
            Function = function;
            foreach (var operand in operands)
                Reads(operand, function.Name);
            _operands = operands;
            Is(NDExprContent.Expands);
        }

        /// <inheritdoc/>
        public override int OperandCount => _operands.Length;

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => (uint)index < (uint)_operands.Length ? _operands[index] : base.OperandAt(index);

        /// <inheritdoc/>
        internal override bool KeepsSubclass(NDArray[] operands) => Function.KeepsSubclass(_operands[0], operands);

        /// <inheritdoc/>
        internal override bool IsOperator => Function.IsOperator;

        /// <inheritdoc/>
        internal override bool MayRaise(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => Function.MayRaise || base.MayRaise(types);

        /// <summary>The same call over other operands.</summary>
        /// <param name="operands">What takes the place of each, by position.</param>
        /// <returns>This node when none of them changed.</returns>
        private FunctionNode Over(Func<int, NDExpr> operands)
        {
            var own = new NDExpr[_operands.Length];
            bool same = true;
            for (int i = 0; i < own.Length; i++)
                same &= ReferenceEquals(own[i] = operands(i), _operands[i]);
            return same ? this : new FunctionNode(Function, own);
        }

        /// <inheritdoc/>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var operands = new NDExprTypeInfo[_operands.Length];
            var literals = new NPTypeCode[_operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                operands[i] = _operands[i].InferType(inputTypes, nodeTypes);
                literals[i] = operands[i].Own;
            }

            var result = Function.TypeOf(operands, literals);
            for (int i = 0; i < operands.Length; i++)
                ResolveChild(_operands[i], operands[i], literals[i], nodeTypes);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }

        /// <summary>The nodes that take this one's place in a compile.</summary>
        /// <param name="typeOf">The dtype of each operand of the node that was typed.</param>
        /// <returns>The expression.</returns>
        internal NDExpr Expansion(Func<int, NPTypeCode> typeOf)
        {
            var operands = new NDExpr[_operands.Length];
            var types = new NPTypeCode[_operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                types[i] = typeOf(i);
                // A literal takes its dtype along: in another node it would adopt that one's.
                operands[i] = _operands[i] is ConstNode { IsStrong: false } literal ? Cast(literal, types[i]) : _operands[i];
            }

            return Function.Expand(operands, types);
        }

        /// <inheritdoc/>
        internal override NDExprLayout ResultLayout(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => Function.LayoutOver(types[_operands[0]]);

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types) => false;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: every compile begins with <see cref="SelectNode.Expand"/>.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw NotExpanded();

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="EmitScalar"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => throw NotExpanded();

        /// <summary>The defect of a compile that emits this node itself.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private InvalidOperationException NotExpanded() => new($"np.{Function.Name} has no kernel body of its own: a compile did not expand it.");

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Function, Function.Key.GetHashCode());
            foreach (var operand in _operands)
                operand.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not FunctionNode other || other.Function.Key != Function.Key || other._operands.Length != _operands.Length)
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
        internal override NDExprBinding BindingIn(NDExprFormula formula) => IsOperator ? NDExprBinding.Comparison : NDExprBinding.Call;

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => Function.Write(formula, _operands);

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx) => Over(i => _operands[i].BindArrays(ctx));

        /// <inheritdoc/>
        /// <remarks>With text among its operands the function runs over whole arrays, NumPy's own way.</remarks>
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
            return ctx.AddStage(new NDExprFunctionStage(Function, operands));
        }

        /// <summary>An <see cref="NDExprFunction"/> with a text operand (<see cref="NDExprFunction.OverText"/>).</summary>
        private sealed class NDExprFunctionStage : NDExprTextStage
        {
            private readonly NDExprFunction _function;

            /// <summary>Stores the call.</summary>
            /// <param name="function">The function.</param>
            /// <param name="operands">Its operands.</param>
            public NDExprFunctionStage(NDExprFunction function, NDExprStageOperand[] operands) : base(function.Name, function.TextResult, operands) => _function = function;

            /// <inheritdoc/>
            /// <exception cref="Exception">NumPy's refusal.</exception>
            internal override NDArray Execute(DefaultEngine engine, NDArray[] args) => _function.OverText(engine, args);
        }
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     The normalized sinc function, <c>np.sinc</c>: <c>sin(pi*x) / (pi*x)</c>, and 1 at 0.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>The node. Its dtype is that of <c>pi * x</c>: float64 for integers of any width.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>For <c>sin(x)/x</c> divide by pi first: <c>Sinc(x / Math.PI)</c>.</remarks>
        public static NDExpr Sinc(NDExpr x) => new FunctionNode(NDExprSinc.Instance, x);

        /// <summary>
        ///     The modified Bessel function of the first kind and order 0, <c>np.i0</c>: what a Kaiser window is made of.
        /// </summary>
        /// <param name="x">The operand, not complex.</param>
        /// <returns>The node: a float dtype is kept, anything else gives float64.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>Computed one element at a time, some 30 multiplications each.</remarks>
        public static NDExpr I0(NDExpr x) => new FunctionNode(NDExprI0.Instance, x);

        /// <summary>
        ///     Rounds towards zero, <c>np.fix</c>: <see cref="Truncate"/> under its other name.
        /// </summary>
        /// <param name="x">The operand, not complex.</param>
        /// <returns>The node, with the dtype of <paramref name="x"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        public static NDExpr Fix(NDExpr x) => Truncate(x);

        /// <summary>
        ///     Whether a number has no imaginary part, <c>np.isreal</c>: True for every element of a dtype that is not complex.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>The node, a bool.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>It asks about the values. Whether an array has a complex dtype is <c>np.isrealobj</c>.</remarks>
        public static NDExpr IsReal(NDExpr x) => new FunctionNode(NDExprIsReal.IsReal, x);

        /// <summary>
        ///     Whether a number has an imaginary part, <c>np.iscomplex</c>: one that is not 0, a NaN included.
        /// </summary>
        /// <param name="x">The operand.</param>
        /// <returns>The node, a bool.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        public static NDExpr IsComplex(NDExpr x) => new FunctionNode(NDExprIsReal.IsComplex, x);

        /// <summary>
        ///     <paramref name="a"/> to the power <paramref name="b"/> in float64, or complex128, whatever the operands are:
        ///     <c>np.float_power</c>. A negative integer power of an integer is a number here, where <see cref="Power"/> raises.
        /// </summary>
        /// <param name="a">The base.</param>
        /// <param name="b">The exponent.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <remarks>Slower than <see cref="Power"/> for the exponents 2, 0.5 and -1, which that one computes without pow. The last
        ///     bit of the two can differ.</remarks>
        public static NDExpr FloatPower(NDExpr a, NDExpr b) => new FunctionNode(NDExprFloatPower.Instance, a, b);

        /// <summary>
        ///     <c>a * 2**b</c> with one rounding, <c>np.ldexp</c>: the inverse of <see cref="Frexp"/>.
        /// </summary>
        /// <param name="a">The number, not complex; an integer is a float first.</param>
        /// <param name="b">The exponent: an integer dtype but uint64, or an <c>int</c>.</param>
        /// <returns>The node, with the float dtype of <paramref name="a"/>.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <remarks>An exponent of a float dtype is NumPy's TypeError when the expression is evaluated.</remarks>
        public static NDExpr Ldexp(NDExpr a, NDExpr b) => new FunctionNode(NDExprLdexp.Instance, a, b);

        /// <summary>
        ///     Quotient and remainder, <c>np.divmod</c>, as two nodes: <c>a // b</c> and <c>a % b</c>.
        /// </summary>
        /// <param name="a">The dividend.</param>
        /// <param name="b">The divisor.</param>
        /// <returns>The two nodes, each computed when an expression reads it.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        public static (NDExpr Quotient, NDExpr Remainder) Divmod(NDExpr a, NDExpr b) => (FloorDivide(a, b), Mod(a, b));

        /// <summary>
        ///     A number's fraction and whole part, <c>np.modf</c>, as two nodes. Both have the sign of the number.
        /// </summary>
        /// <param name="x">The operand, not complex; an integer is a float first.</param>
        /// <returns>The two nodes. The whole part is a float too.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>The fraction of an infinity is 0.</remarks>
        public static (NDExpr Fractional, NDExpr Integral) Modf(NDExpr x)
            => (new FunctionNode(NDExprPartOfPair.Fraction, x), new FunctionNode(NDExprPartOfPair.Whole, x));

        /// <summary>
        ///     A number's mantissa, from 0.5 up to 1, and its power of two, <c>np.frexp</c>, as two nodes:
        ///     <c>x == mantissa * 2**exponent</c>.
        /// </summary>
        /// <param name="x">The operand, not complex; an integer is a float first.</param>
        /// <returns>The two nodes: a float and an int32.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>A 0, an infinity and a NaN are their own mantissa. The exponent of the last two is -1 on Windows, where the C
        ///     library says so, and has no meaning.</remarks>
        public static (NDExpr Mantissa, NDExpr Exponent) Frexp(NDExpr x)
            => (new FunctionNode(NDExprPartOfPair.Mantissa, x), new FunctionNode(NDExprPartOfPair.Exponent, x));

        /// <summary>
        ///     A number for every NaN and infinity, <c>np.nan_to_num</c>: 0 and the largest and smallest number of the dtype, or
        ///     those given.
        /// </summary>
        /// <param name="x">The operand. A dtype without a NaN is left as it is; of a complex number each part is filled.</param>
        /// <param name="nan">What a NaN becomes; null for 0.</param>
        /// <param name="posinf">What +inf becomes; null for the largest number of the dtype.</param>
        /// <param name="neginf">What -inf becomes; null for the smallest.</param>
        /// <returns>The node, with the dtype of <paramref name="x"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        /// <remarks>
        ///     Numbers for fills are part of the loop. A fill that is an array is copied into <paramref name="x"/>, as
        ///     np.nan_to_num does it: it broadcasts to x, x never to it, and <paramref name="x"/> is computed into an array first.
        ///     <para><see cref="NanTo"/> replaces the NaNs alone, by an operand like any other.</para>
        /// </remarks>
        public static NDExpr NanToNum(NDExpr x, NDExpr nan = null, NDExpr posinf = null, NDExpr neginf = null)
        {
            if (nan is null or ConstNode && posinf is null or ConstNode && neginf is null or ConstNode)
                return NDExprNanToNum.Of(x, (ConstNode)nan, (ConstNode)posinf, (ConstNode)neginf);

            var operands = new List<NDExpr> { x };
            int given = 0;
            foreach (var (fill, bit) in new[] { (nan, 1), (posinf, 2), (neginf, 4) })
            {
                if (fill is null)
                    continue;
                given |= bit;
                operands.Add(fill);
            }

            return new ArrayFunctionNode(new NDExprArrayNanToNum(given), operands.ToArray());
        }

        /// <summary>
        ///     Complex numbers from their real and imaginary parts.
        /// </summary>
        /// <param name="re">The real parts.</param>
        /// <param name="im">The imaginary parts.</param>
        /// <returns>The node, complex128.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <remarks>NumPy has no such function. Its idiom <c>re + 1j * im</c> multiplies, and <c>0 * inf</c> is a NaN: an infinite
        ///     imaginary part makes the real one NaN there, and is kept here. Text or a complex part is refused when the expression is
        ///     evaluated.</remarks>
        public static NDExpr Complex(NDExpr re, NDExpr im) => new FunctionNode(NDExprComplex.Instance, re, im);

        /// <summary>
        ///     Whether two values are equal within a tolerance, <c>np.isclose</c>: <c>|a - b| &lt;= atol + rtol * |b|</c>. The relative
        ///     tolerance is a part of <paramref name="b"/>, the reference, so the two are not interchangeable.
        /// </summary>
        /// <param name="a">What is compared.</param>
        /// <param name="b">What it is compared with. An integer or a bool becomes a float64 first, so the difference of two unsigned
        ///     ones does not wrap.</param>
        /// <param name="rtol">The relative tolerance; null for NumPy's 1e-05.</param>
        /// <param name="atol">The absolute tolerance; null for NumPy's 1e-08, which is too much for numbers far below 1.</param>
        /// <param name="equal_nan">Whether two NaNs are close.</param>
        /// <returns>The node, a bool.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="b"/> is null.</exception>
        /// <remarks>An infinity is close to itself alone. Compare float32 numbers with a literal, not with a 0-d float64 array: beside
        ///     that one the formula is computed in float64, where <c>0.1f</c> and <c>0.1</c> are 1.5e-9 apart.</remarks>
        public static NDExpr IsClose(NDExpr a, NDExpr b, NDExpr rtol = null, NDExpr atol = null, bool equal_nan = false)
            => NDExprIsClose.Of(a, b, rtol ?? NDExprIsClose.DefaultRtol, atol ?? NDExprIsClose.DefaultAtol, equal_nan);

        /// <summary><c>np.i0</c>, the modified Bessel function of the first kind and order 0, by Cephes' two Chebyshev series.</summary>
        private sealed class NDExprI0 : NDExprFunction
        {
            /// <summary>The function.</summary>
            public static readonly NDExprI0 Instance = new();

            /// <summary>Names the function; <see cref="Instance"/> is the only one.</summary>
            private NDExprI0() : base("i0")
            {
            }

            /// <inheritdoc/>
            /// <exception cref="IncorrectTypeException">The operand is complex: NumPy's text.</exception>
            internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals) => operands[0].Own switch
            {
                NPTypeCode.Complex => throw new IncorrectTypeException("i0 not supported for complex values"),
                NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Decimal => operands[0].Own,
                _ => NPTypeCode.Double,
            };

            /// <inheritdoc/>
            /// <remarks>Each float dtype has a method of its own: NumPy computes the series in the dtype of the operand, and a float64
            ///     series rounded to it differs in the last bits. An integer becomes a float64 on its way into the method.</remarks>
            internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types) => CallNode.OfLibrary(types[0] switch
            {
                NPTypeCode.Half => np._i0Half.Method,
                NPTypeCode.Single => np._i0Single.Method,
                NPTypeCode.Decimal => np._i0Decimal.Method,
                _ => np._i0Double.Method,
            }, operands[0]);

            /// <inheritdoc/>
            internal override NDArray OverText(DefaultEngine engine, NDArray[] operands) => engine.I0(operands[0]);

            /// <inheritdoc/>
            /// <remarks>np.i0 reads numbers out of text.</remarks>
            internal override NPTypeCode TextResult => NPTypeCode.Double;

            /// <inheritdoc/>
            /// <remarks>NumPy cannot compute it over a matrix (its series multiplies matrices); np.i0 of this library gives a plain
            ///     array.</remarks>
            internal override bool KeepsSubclass(NDExpr first, NDArray[] operands) => false;
        }

        /// <summary><c>np.isreal</c> and <c>np.iscomplex</c>: whether the imaginary part is 0, or is not.</summary>
        private sealed class NDExprIsReal : NDExprFunction
        {
            /// <summary><c>np.isreal</c>.</summary>
            public static readonly NDExprIsReal IsReal = new("isreal", true);

            /// <summary><c>np.iscomplex</c>.</summary>
            public static readonly NDExprIsReal IsComplex = new("iscomplex", false);

            private readonly bool _real;

            /// <summary>Stores which of the two it is.</summary>
            /// <param name="name">The name.</param>
            /// <param name="real">Whether an imaginary part of 0 gives True.</param>
            private NDExprIsReal(string name, bool real) : base(name) => _real = real;

            /// <inheritdoc/>
            internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals) => NPTypeCode.Boolean;

            /// <inheritdoc/>
            /// <remarks>The imaginary part of a real number is 0. NaN is not 0, so <c>1+nan*j</c> is complex.</remarks>
            internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
                => _real ? NDExpr.Equal(NDExpr.Imag(operands[0]), 0) : NDExpr.NotEqual(NDExpr.Imag(operands[0]), 0);

            /// <inheritdoc/>
            /// <remarks>Of real numbers np.isreal compares <c>x.imag</c>, new zeros in one of two orders, and np.iscomplex gives new
            ///     zeros itself.</remarks>
            internal override NDExprLayout LayoutOver(NPTypeCode first) => first == NPTypeCode.Complex ? NDExprLayout.LikeTheOperands
                : _real ? NDExprLayout.RowMajorUnlessFortran
                : NDExprLayout.RowMajor;

            /// <inheritdoc/>
            /// <remarks>np.iscomplex of a real array is new zeros.</remarks>
            internal override bool KeepsSubclass(NDExpr first, NDArray[] operands) => _real || first.GetProgram(operands).ResultType == NPTypeCode.Complex;

            /// <inheritdoc/>
            internal override NDArray OverText(DefaultEngine engine, NDArray[] operands) => _real ? engine.Isreal(operands[0]) : engine.Iscomplex(operands[0]);

            /// <inheritdoc/>
            internal override NPTypeCode TextResult => NPTypeCode.Boolean;
        }

        /// <summary>One of the two results of <c>np.modf</c> or <c>np.frexp</c>.</summary>
        private sealed class NDExprPartOfPair : NDExprFunction
        {
            /// <summary><c>np.modf(x)[0]</c>, the fraction, with the sign of x.</summary>
            public static readonly NDExprPartOfPair Fraction = new("modf", 0);

            /// <summary><c>np.modf(x)[1]</c>, the whole number, a float too.</summary>
            public static readonly NDExprPartOfPair Whole = new("modf", 1);

            /// <summary><c>np.frexp(x)[0]</c>, the mantissa.</summary>
            public static readonly NDExprPartOfPair Mantissa = new("frexp", 0);

            /// <summary><c>np.frexp(x)[1]</c>, the exponent, an int32.</summary>
            public static readonly NDExprPartOfPair Exponent = new("frexp", 1);

            private readonly int _part;

            /// <summary>Stores which result it is.</summary>
            /// <param name="function">The function.</param>
            /// <param name="part">The position of the result.</param>
            private NDExprPartOfPair(string function, int part) : base(function, function + part) => _part = part;

            /// <inheritdoc/>
            /// <exception cref="TypeError">The operand is complex: NumPy's text.</exception>
            internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
                => operands[0].Own == NPTypeCode.Complex ? throw NoLoop(Name)
                    : ReferenceEquals(this, Exponent) ? NPTypeCode.Int32
                    : NDExprLdexp.FloatOf(operands[0].Own);

            /// <inheritdoc/>
            internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
            {
                var type = NDExprLdexp.FloatOf(types[0]);
                if (Name == "modf")
                {
                    // The whole number is np.trunc, once the operand is a float, and an infinity is its own.
                    var x = At(operands[0], types[0], type);
                    var whole = NDExpr.Truncate(x);
                    if (ReferenceEquals(this, Whole))
                        return whole;
                    // (a decimal has the digits and the sign of a 0 in its difference, and no infinity)
                    if (type == NPTypeCode.Decimal)
                        return x - whole;
                    // Where nothing is left the fraction is a 0 with the sign of the number, which of a -0 is only the number itself.
                    NDExpr zero = Literal(0.0, type), negative = Literal(-0.0, type);
                    return NDExpr.Where(NDExpr.NotEqual(x, whole), x - whole, NDExpr.Where(NDExpr.Equal(x, zero), x, NDExpr.Where(x < zero, negative, zero)));
                }

                string method = ReferenceEquals(this, Mantissa) ? nameof(DirectILKernelGenerator.MantissaOf) : nameof(DirectILKernelGenerator.ExponentOf);
                return CallNode.OfLibrary(Method(typeof(DirectILKernelGenerator), method, type.AsType()), operands[0]);
            }

            /// <inheritdoc/>
            internal override NDArray OverText(DefaultEngine engine, NDArray[] operands)
            {
                var (first, second) = Name == "modf" ? engine.ModF(operands[0]) : engine.Frexp(operands[0]);
                (_part == 0 ? second : first).Dispose();
                return _part == 0 ? first : second;
            }

            /// <inheritdoc/>
            internal override void Write(NDExprFormula formula, NDExpr[] operands)
            {
                base.Write(formula, operands);
                formula.Write(_part == 0 ? "[0]" : "[1]");
            }
        }
    }

    // ---- the functions --------------------------------------------------------------------------------------------------------

    /// <summary><c>np.sinc</c>: <c>sin(pi*x) / (pi*x)</c>, and 1 where <c>pi*x</c> is 0.</summary>
    internal sealed class NDExprSinc : NDExprFunction
    {
        /// <summary>The function.</summary>
        internal static readonly NDExprSinc Instance = new();

        /// <summary>Names the function; <see cref="Instance"/> is the only one.</summary>
        private NDExprSinc() : base("sinc")
        {
        }

        /// <inheritdoc/>
        /// <remarks>That of <c>pi * x</c>, a Python float beside an array: an integer of any width gives float64, where np.sin of an
        ///     int8 gives float16.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
            => NDExprTypeRules.PromoteUfunc(NDExprTypeInfo.Strong(operands[0].Own), NDExprTypeInfo.OfLiteral(NPTypeCode.Double));

        /// <inheritdoc/>
        /// <remarks>
        ///     NumPy's statements: <c>x = pi * x; y = where(x, x, eps); return sin(y) / y</c>. <c>eps</c> is
        ///     <c>finfo(x.dtype).eps</c>, or 1e-20 for a dtype that is no real float; the sine of either divided by it is 1.
        /// </remarks>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
        {
            double eps = TypeOf(new[] { NDExprTypeInfo.Strong(types[0]) }, null) switch
            {
                NPTypeCode.Half => 0.0009765625,                 // 2^-10
                NPTypeCode.Single => 1.1920928955078125e-07,     // 2^-23
                NPTypeCode.Double => 2.220446049250313e-16,      // 2^-52
                _ => 1e-20,
            };
            var x = operands[0] * Math.PI;
            var y = NDExpr.Where(NDExpr.NotEqual(x, 0.0), x, eps);
            return NDExpr.Sin(y) / y;
        }

        /// <inheritdoc/>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands) => engine.Sinc(operands[0]);

        /// <inheritdoc/>
        /// <remarks>np.where makes a plain array of <c>pi * x</c>.</remarks>
        internal override bool KeepsSubclass(NDExpr first, NDArray[] operands) => false;
    }

    /// <summary><c>np.float_power</c>: pow with float64 and complex128 loops only.</summary>
    internal sealed class NDExprFloatPower : NDExprFunction
    {
        /// <summary>The function.</summary>
        internal static readonly NDExprFloatPower Instance = new();

        private static readonly MethodInfo s_real = Method(typeof(Math), nameof(Math.Pow), typeof(double), typeof(double));
        private static readonly MethodInfo s_complex = Method(typeof(DirectILKernelGenerator), nameof(DirectILKernelGenerator.ComplexPowNumPy), typeof(Complex), typeof(Complex));

        /// <summary>Names the function; <see cref="Instance"/> is the only one.</summary>
        private NDExprFloatPower() : base("float_power")
        {
        }

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
            => literals[0] = literals[1] = operands[0].Own == NPTypeCode.Complex || operands[1].Own == NPTypeCode.Complex ? NPTypeCode.Complex : NPTypeCode.Double;

        /// <inheritdoc/>
        /// <remarks>Always pow. np.power computes <c>x * x</c> for an exponent of 2, whose last bit can differ, and np.float_power has
        ///     no such loop.</remarks>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
            => CallNode.OfLibrary(types[0] == NPTypeCode.Complex || types[1] == NPTypeCode.Complex ? s_complex : s_real, operands[0], operands[1]);

        /// <inheritdoc/>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands) => engine.FloatPower(operands[0], operands[1]);
    }

    /// <summary><c>np.ldexp</c>: <c>x * 2**i</c>, with one rounding.</summary>
    internal sealed class NDExprLdexp : NDExprFunction
    {
        /// <summary>The function.</summary>
        internal static readonly NDExprLdexp Instance = new();

        /// <summary>Names the function; <see cref="Instance"/> is the only one.</summary>
        private NDExprLdexp() : base("ldexp")
        {
        }

        /// <inheritdoc/>
        /// <exception cref="TypeError">The first operand is complex, or the second is no integer that int64 holds: NumPy's
        ///     text.</exception>
        /// <remarks>The exponent has no say in the dtype.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
        {
            var exponent = operands[1].Own;
            if (operands[0].Own == NPTypeCode.Complex || exponent == NPTypeCode.UInt64 || exponent != NPTypeCode.Boolean && !NDExprTypeRules.IsIntegerKind(exponent))
                throw NoLoop(Name);
            return FloatOf(operands[0].Own);
        }

        /// <summary>The narrowest float dtype that holds a dtype's numbers: that of a ufunc with float loops only.</summary>
        /// <param name="type">The dtype, not complex.</param>
        /// <returns>float16, float32, float64 or decimal.</returns>
        internal static NPTypeCode FloatOf(NPTypeCode type)
            => type == NPTypeCode.Decimal || NDExprTypeRules.IsFloatKind(type) ? type : NDExprTypeRules.FloatTier(type);

        /// <inheritdoc/>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
            => CallNode.OfLibrary(Method(typeof(DirectILKernelGenerator), nameof(DirectILKernelGenerator.Ldexp), FloatOf(types[0]).AsType(), typeof(long)), operands[0], operands[1]);

        /// <inheritdoc/>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands) => engine.Ldexp(operands[0], operands[1]);
    }

    /// <summary><c>complex128</c> numbers from their two parts, which NumPy writes <c>re + 1j*im</c>, less the multiplication.</summary>
    internal sealed class NDExprComplex : NDExprFunction
    {
        /// <summary>The function.</summary>
        internal static readonly NDExprComplex Instance = new();

        private static readonly MethodInfo s_make = Method(typeof(NDExprComplex), nameof(Make), typeof(double), typeof(double));

        /// <summary>Names the function; <see cref="Instance"/> is the only one.</summary>
        private NDExprComplex() : base("complex")
        {
        }

        /// <summary>A complex number.</summary>
        /// <param name="real">Its real part.</param>
        /// <param name="imaginary">Its imaginary part.</param>
        /// <returns>The number, both parts bit for bit.</returns>
        private static Complex Make(double real, double imaginary) => new(real, imaginary);

        /// <inheritdoc/>
        /// <exception cref="TypeError">A part is complex itself.</exception>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
        {
            foreach (var operand in operands)
                if (operand.Own == NPTypeCode.Complex)
                    throw new TypeError("NDExpr.Complex takes a real and an imaginary part, and one of them is complex128. Add the numbers instead: re + z * new Complex(0, 1).");
            literals[0] = literals[1] = NPTypeCode.Double;
            return NPTypeCode.Complex;
        }

        /// <inheritdoc/>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types) => CallNode.OfLibrary(s_make, operands[0], operands[1]);

        /// <inheritdoc/>
        /// <exception cref="TypeError">Always: a part is a number.</exception>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands)
            => throw new TypeError($"NDExpr.Complex takes two real numbers, not {operands[0].dtype} and {operands[1].dtype}");

        /// <inheritdoc/>
        /// <remarks>NumPy has no such function. Python's own, element by element, gives the same numbers.</remarks>
        internal override void Write(NDExprFormula formula, NDExpr[] operands) => formula.Call("np.vectorize(complex, otypes=[complex])", operands);
    }

    /// <summary><c>np.isclose</c>: NumPy's formula, whose dtypes depend on which of its operands are numbers.</summary>
    internal sealed class NDExprIsClose : NDExprFunction
    {
        /// <summary>np.isclose's own relative tolerance.</summary>
        internal const double DefaultRtol = 1e-5;

        /// <summary>np.isclose's own absolute tolerance.</summary>
        internal const double DefaultAtol = 1e-8;

        /// <summary>The settings, a bit each: whether two NaNs are close, and which operands are numbers in the formula.</summary>
        private const int EqualNaN = 1, NumberB = 2, NumberRtol = 4, NumberAtol = 8;

        /// <summary>The function for every combination of settings.</summary>
        private static readonly NDExprIsClose[] s_all = CreateAll();

        private readonly int _settings;

        /// <summary>Stores the settings.</summary>
        /// <param name="settings">A bit for each.</param>
        private NDExprIsClose(int settings) : base("isclose", FormattableString.Invariant($"isclose{settings}")) => _settings = settings;

        /// <summary>Makes the function for every combination of settings.</summary>
        /// <returns>The functions, by their settings.</returns>
        private static NDExprIsClose[] CreateAll()
        {
            var all = new NDExprIsClose[(EqualNaN | NumberB | NumberRtol | NumberAtol) + 1];
            for (int i = 0; i < all.Length; i++)
                all[i] = new NDExprIsClose(i);
            return all;
        }

        /// <summary>The call.</summary>
        /// <param name="a">What is compared.</param>
        /// <param name="b">The reference.</param>
        /// <param name="rtol">The relative tolerance.</param>
        /// <param name="atol">The absolute tolerance.</param>
        /// <param name="equalNaN">Whether two NaNs are close.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        internal static NDExpr Of(NDExpr a, NDExpr b, NDExpr rtol, NDExpr atol, bool equalNaN)
        {
            return new FunctionNode(s_all[(equalNaN ? EqualNaN : 0) | Bit(b, NumberB) | Bit(rtol, NumberRtol) | Bit(atol, NumberAtol)], a, b, rtol, atol);

            static int Bit(NDExpr operand, int bit) => operand is ConstNode { IsStrong: false } ? bit : 0;
        }

        /// <summary>A value on the way, with its dtype.</summary>
        /// <param name="Node">What computes it.</param>
        /// <param name="Type">Its dtype.</param>
        /// <param name="IsNumber">Whether it is a Python number, made of numbers alone: it takes the dtype of what stands beside
        ///     it.</param>
        private readonly record struct Term(NDExpr Node, NPTypeCode Type, bool IsNumber)
        {
            /// <summary>This value and another one in an operation of two.</summary>
            /// <param name="other">The other one, on the right.</param>
            /// <param name="operation">Makes the node.</param>
            /// <returns>The result, whose dtype is the one the operation computes in.</returns>
            internal Term With(Term other, Func<NDExpr, NDExpr, NDExpr> operation)
            {
                var type = IsNumber == other.IsNumber ? NDExprTypeRules.PromoteStrong(Type, other.Type)
                    : (IsNumber ? this : other).Type == NPTypeCode.Complex ? NPTypeCode.Complex
                    : Inexact((IsNumber ? other : this).Type);
                return new Term(operation(In(type), other.In(type)), type, IsNumber && other.IsNumber);
            }

            /// <summary>What an operation at a dtype reads: a number is cast to it, anything else is the node's own business.</summary>
            /// <param name="type">The dtype.</param>
            /// <returns>The operand.</returns>
            private NDExpr In(NPTypeCode type) => IsNumber ? At(Node, Type, type) : Node;

            /// <summary>Its absolute value.</summary>
            /// <returns>The value, whose dtype is float64 for a complex one.</returns>
            internal Term Magnitude() => new(NDExpr.Abs(Node), Type == NPTypeCode.Complex ? NPTypeCode.Double : Type, IsNumber);
        }

        /// <summary>The dtype of <c>result_type(y, 1.)</c>.</summary>
        /// <param name="type">The dtype of y.</param>
        /// <returns>A float or complex dtype as it is; float64 for any other. (np.isclose takes a decimal for a float64.)</returns>
        private static NPTypeCode Inexact(NPTypeCode type)
            => type is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex ? type : NPTypeCode.Double;

        /// <summary>Whether an operand is a number of the formula.</summary>
        /// <param name="bit">The operand's bit.</param>
        /// <returns>True for a C# number that takes the dtype of what stands beside it.</returns>
        private bool Is(int bit) => (_settings & bit) != 0;

        /// <inheritdoc/>
        /// <remarks>Numbers are float64 here, Python's float, until they meet an array. A number that is compared has the reference's
        ///     dtype.</remarks>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
        {
            var reference = operands[1].Own;
            for (int i = 1; i < literals.Length; i++)
                literals[i] = operands[i].Own == NPTypeCode.Complex ? NPTypeCode.Complex : NPTypeCode.Double;
            literals[0] = operands[0].Own == NPTypeCode.Complex ? NPTypeCode.Complex : Is(NumberB) ? literals[1] : Inexact(reference);
            return NPTypeCode.Boolean;
        }

        /// <inheritdoc/>
        /// <remarks>
        ///     NumPy's statements: <c>y = asanyarray(b, dtype=result_type(b, 1.))</c>, where a number stays one, then
        ///     <c>less_equal(abs(x - y), atol + rtol * abs(y)) &amp; isfinite(y) | (x == y)</c>. With a number for a reference the
        ///     tolerance is Python's arithmetic, and so is the question whether the reference is finite: 1e300 is, beside float32
        ///     numbers too.
        /// </remarks>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
        {
            Term Operand(int i, int bit) => new(operands[i], types[i], Is(bit));
            var x = types[0] == NPTypeCode.Decimal ? new Term(NDExpr.Cast(operands[0], NPTypeCode.Double), NPTypeCode.Double, false) : new Term(operands[0], types[0], false);
            var y = Is(NumberB) ? Operand(1, NumberB) : new Term(At(operands[1], types[1], Inexact(types[1])), Inexact(types[1]), false);

            var tolerance = Operand(3, NumberAtol).With(Operand(2, NumberRtol).With(y.Magnitude(), NDExpr.Multiply), NDExpr.Add);
            var within = x.With(y, NDExpr.Subtract).Magnitude().With(tolerance, NDExpr.LessEqual).Node;
            var close = within & NDExpr.IsFinite(y.Node) | x.With(y, NDExpr.Equal).Node;
            return Is(EqualNaN) ? close | NDExpr.IsNaN(x.Node) & NDExpr.IsNaN(y.Node) : close;
        }

        /// <inheritdoc/>
        /// <remarks>np.isclose refuses text wherever it stands: the reference first, then a tolerance, then what is compared.</remarks>
        /// <exception cref="TypeError">A tolerance is text and the reference is not: NumPy's text.</exception>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands)
        {
            if (operands[1].typecode != NPTypeCode.String && (operands[2].typecode == NPTypeCode.String || operands[3].typecode == NPTypeCode.String))
                throw NoLoop("isfinite");
            return engine.IsClose(operands[0], operands[1], equal_nan: Is(EqualNaN));
        }

        /// <inheritdoc/>
        internal override NPTypeCode TextResult => NPTypeCode.Boolean;

        /// <inheritdoc/>
        /// <remarks>The tolerances that are np.isclose's own are left out.</remarks>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.isclose(");
            formula.Argument(operands[0]);
            formula.Write(", ");
            formula.Argument(operands[1]);
            if (!IsNumber(operands[2], DefaultRtol))
                formula.Keyword("rtol", operands[2]);
            if (!IsNumber(operands[3], DefaultAtol))
                formula.Keyword("atol", operands[3]);
            if (Is(EqualNaN))
                formula.Keyword("equal_nan", "True");
            formula.Write(")");

            static bool IsNumber(NDExpr operand, double value)
                => operand is ConstNode { IsStrong: false } literal && literal.Text(NDExprLiteralText.Number) == new ConstNode(value).Text(NDExprLiteralText.Number);
        }
    }

    /// <summary><c>np.nan_to_num</c> with numbers to fill in: each NaN and infinity becomes a number.</summary>
    /// <remarks>Fills that are arrays do not broadcast with x as operands do: np.nan_to_num copies them into it
    ///     (<see cref="NDExprArrayNanToNum"/>).</remarks>
    internal sealed class NDExprNanToNum : NDExprFunction
    {
        /// <summary>The function for every set of fills that can be given.</summary>
        private static readonly NDExprNanToNum[] s_all = Array.ConvertAll(new[] { 0, 1, 2, 3, 4, 5, 6, 7 }, given => new NDExprNanToNum(given));

        private readonly int _given;   // a bit for each fill that is an operand: nan, posinf, neginf

        /// <summary>Stores which fills are given.</summary>
        /// <param name="given">A bit for each.</param>
        private NDExprNanToNum(int given) : base("nan_to_num", FormattableString.Invariant($"nan_to_num{given}")) => _given = given;

        /// <summary>The call.</summary>
        /// <param name="x">What to fill.</param>
        /// <param name="fills">The numbers for a NaN, +inf and -inf, null for np.nan_to_num's own.</param>
        /// <returns>The node.</returns>
        internal static NDExpr Of(NDExpr x, params ConstNode[] fills)
        {
            var operands = new List<NDExpr> { x };
            int given = 0;
            for (int i = 0; i < fills.Length; i++)
            {
                if (fills[i] is null)
                    continue;
                given |= 1 << i;
                operands.Add(fills[i]);
            }

            return new FunctionNode(s_all[given], operands.ToArray());
        }

        /// <summary>The dtype of the numbers that are replaced: the parts of a complex one.</summary>
        /// <param name="type">The dtype of x.</param>
        /// <returns>It, or float64 for complex128.</returns>
        private static NPTypeCode PartOf(NPTypeCode type) => type == NPTypeCode.Complex ? NPTypeCode.Double : type;

        /// <summary>Whether a dtype has a NaN and infinities.</summary>
        /// <param name="type">The dtype.</param>
        /// <returns>False for the ones np.nan_to_num gives back as they are.</returns>
        private static bool IsInexact(NPTypeCode type) => type == NPTypeCode.Complex || NDExprTypeRules.IsFloatKind(type);

        /// <inheritdoc/>
        /// <exception cref="InvalidCastException">A fill is complex: np.copyto's refusal.</exception>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals)
        {
            var type = operands[0].Own;
            for (int i = 1; i < operands.Length && IsInexact(type); i++)
            {
                if (operands[i].Own == NPTypeCode.Complex)
                    throw new InvalidCastException($"Cannot cast scalar from dtype('complex128') to dtype('{PartOf(type).AsNumpyDtypeName()}') according to the rule 'same_kind'");
                literals[i] = PartOf(type);
            }

            return type;
        }

        /// <inheritdoc/>
        /// <remarks>Which elements are replaced is decided by x alone, so a NaN that becomes an infinity stays one.</remarks>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
        {
            var x = operands[0];
            if (!IsInexact(types[0]))
                return x;
            double largest = PartOf(types[0]) switch { NPTypeCode.Half => 65504, NPTypeCode.Single => float.MaxValue, _ => double.MaxValue };
            var fills = new NDExpr[] { 0.0, largest, -largest };
            for (int i = 0, at = 1; i < fills.Length; i++)
                if ((_given >> i & 1) != 0)
                    fills[i] = operands[at++];
            return types[0] == NPTypeCode.Complex
                ? new FunctionNode(NDExprComplex.Instance, Filled(NDExpr.Real(x)), Filled(NDExpr.Imag(x))).Expansion(_ => NPTypeCode.Double)
                : Filled(x);

            NDExpr Filled(NDExpr v) => NDExpr.Where(NDExpr.IsNaN(v), fills[0],
                NDExpr.Where(NDExpr.Equal(v, double.PositiveInfinity), fills[1], NDExpr.Where(NDExpr.Equal(v, double.NegativeInfinity), fills[2], v)));
        }

        /// <inheritdoc/>
        /// <remarks>np.nan_to_num fills a copy, in the memory order of x.</remarks>
        internal override NDExprLayout LayoutOver(NPTypeCode first) => NDExprLayout.SortedStrides;

        /// <inheritdoc/>
        /// <remarks>Text has no NaN, so x comes back.</remarks>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands) => engine.NanToNum(operands[0]);

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            formula.Write("np.nan_to_num(");
            formula.Alone(operands[0]);
            for (int i = 0, at = 1; i < 3; i++)
                if ((_given >> i & 1) != 0)
                    formula.Keyword(i switch { 0 => "nan", 1 => "posinf", _ => "neginf" }, operands[at++]);
            formula.Write(")");
        }
    }
}
