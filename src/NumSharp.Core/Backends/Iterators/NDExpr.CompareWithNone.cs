using System.Reflection;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.CompareWithNone.cs — a comparison with null, Python's None, in an expression
// =============================================================================
//
// `x == null` is NumPy's `x == None`, False for every element, and `x < null` its TypeError (Default.CompareWithNone.cs says why).
// Whether there IS an expression is `x is null`.
//
// It is one function of the operand that is there (NDExpr.Functions.cs), because the refusal names the operand's Python type, which
// only the evaluation knows. The operand is computed as in any other statement, and raises what it raises:
//
//     np.equal(x, None)    (x == x) & False, which has a vector body where x has one
//     np.less(x, None)     a call for each element, which raises
//
// So nothing is refused where nothing is compared: in an array without elements, and where a mask leaves every element out.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>One of the six comparison ufuncs with Python's <c>None</c> for one of its operands.</summary>
    internal sealed class NDExprCompareWithNone : NDExprFunction
    {
        private static readonly MethodInfo s_refuse = Method(typeof(NDExprCompareWithNone), nameof(Refuse), typeof(bool), typeof(int));

        private readonly ComparisonOp _op;
        private readonly bool _isNoneFirst;

        /// <summary>Stores which comparison it is.</summary>
        /// <param name="op">The comparison.</param>
        /// <param name="isNoneFirst">Whether None is the first operand, which a refusal tells.</param>
        /// <param name="isOperator">Whether it was written as an operator. That is no part of its identity: over a plain array the
        ///     operator is the function.</param>
        private NDExprCompareWithNone(ComparisonOp op, bool isNoneFirst, bool isOperator)
            : base(ComparisonNode.UfuncName(op), ComparisonNode.UfuncName(op) + (isNoneFirst ? " None first" : " None second"))
        {
            _op = op;
            _isNoneFirst = isNoneFirst;
            IsOperator = isOperator;
        }

        /// <summary>The comparison.</summary>
        internal ComparisonOp Op => _op;

        /// <inheritdoc/>
        internal override bool IsOperator { get; }

        /// <summary>A comparison of which at least one operand is null.</summary>
        /// <param name="op">The comparison.</param>
        /// <param name="a">The first operand, or null for None.</param>
        /// <param name="b">The second operand, or null for None.</param>
        /// <param name="isOperator">Whether it is written as an operator, which a chararray has for itself.</param>
        /// <returns>The node; for two nulls the literal that <c>None == None</c> or <c>None != None</c> is.</returns>
        /// <exception cref="TypeError">An ordering of two nulls.</exception>
        internal static NDExpr Of(ComparisonOp op, NDExpr a, NDExpr b, bool isOperator = false)
        {
            if ((a ?? b) is { } value)
                return new FunctionNode(new NDExprCompareWithNone(op, a is null, isOperator), value);
            return op switch
            {
                ComparisonOp.Equal => NDExpr.Const(true),
                ComparisonOp.NotEqual => NDExpr.Const(false),
                _ => throw DefaultEngine.NotOrdered(op, "NoneType", "NoneType"),
            };
        }

        /// <inheritdoc/>
        internal override bool MayRaise => _op is not (ComparisonOp.Equal or ComparisonOp.NotEqual);

        /// <inheritdoc/>
        internal override NPTypeCode TypeOf(NDExprTypeInfo[] operands, NPTypeCode[] literals) => NPTypeCode.Boolean;

        /// <inheritdoc/>
        internal override NDExpr Expand(NDExpr[] operands, NPTypeCode[] types)
        {
            var x = operands[0];
            return _op switch
            {
                // What x equals does not matter, only that it is computed.
                ComparisonOp.Equal => NDExpr.BitwiseAnd(NDExpr.Equal(x, x), false),
                ComparisonOp.NotEqual => NDExpr.BitwiseOr(NDExpr.NotEqual(x, x), true),
                _ => CallNode.OfLibraryThatRaises(s_refuse, NDExpr.Cast(x, NPTypeCode.Boolean), (int)_op << 16 | (_isNoneFirst ? 1 << 8 : 0) | (int)types[0]),
            };
        }

        /// <summary>What the loop of an ordering does with an element.</summary>
        /// <param name="value">The element's truth, which is not looked at: every dtype has one, so one method serves them all.</param>
        /// <param name="call">Which ordering it is, whether None is first, and the element's dtype (<see cref="Expand"/>).</param>
        /// <returns>Nothing.</returns>
        /// <exception cref="TypeError">Always: <c>'&lt;' not supported between instances of 'float' and 'NoneType'</c>.</exception>
        internal static bool Refuse(bool value, int call)
        {
            string element = NDListArray.PyElementTypeName((NPTypeCode)(call & 0xFF));
            bool isNoneFirst = (call & 1 << 8) != 0;
            throw DefaultEngine.NotOrdered((ComparisonOp)(call >> 16), isNoneFirst ? "NoneType" : element, isNoneFirst ? element : "NoneType");
        }

        /// <inheritdoc/>
        /// <remarks>A chararray of the caller's is refused as <c>np.equal(t, None)</c> refuses it, which wants it marked as a ufunc's
        ///     input. Its operators never come here: they are its own (np.evaluate.Subclass.cs).</remarks>
        internal override NDArray OverText(DefaultEngine engine, NDArray[] operands)
        {
            var x = NDSubclass.PlainUfuncInput(operands[0]);
            return engine.CompareWithNone(_op, _isNoneFirst ? null : x, _isNoneFirst ? x : null, null, null, null);
        }

        /// <inheritdoc/>
        internal override NPTypeCode TextResult => NPTypeCode.Boolean;

        /// <inheritdoc/>
        internal override void Write(NDExprFormula formula, NDExpr[] operands)
        {
            NDExpr left = _isNoneFirst ? null : operands[0], right = _isNoneFirst ? operands[0] : null;
            if (IsOperator)
                formula.Infix(left, ComparisonNode.Symbol(_op), right, NDExprBinding.Comparison);
            else
                formula.Call("np." + Name, left, right);
        }
    }
}
