namespace NumSharp
{
    /// <summary>
    ///     Bitwise shift operators for NDArray.
    ///
    ///     NumPy alignment: mirrors <c>__lshift__</c> / <c>__rshift__</c> on <c>ndarray</c>.
    ///     Wires straight into <see cref="TensorEngine.LeftShift"/> and
    ///     <see cref="TensorEngine.RightShift"/>, which validate integer dtype.
    ///
    ///     C# shift operator constraints:
    ///     <list type="bullet">
    ///       <item>First operand must be the declaring type (<see cref="NDArray"/>). So
    ///             <c>object &lt;&lt; NDArray</c> is impossible — use <c>np.left_shift(lhs, rhs)</c>
    ///             instead, or cast <c>lhs</c> to NDArray explicitly.</item>
    ///       <item>Second operand can be any type (C# 11+; LangVersion=latest, net8/net10 support this).</item>
    ///       <item>Compound <c>&lt;&lt;=</c> / <c>&gt;&gt;=</c> are synthesized by the compiler from these.</item>
    ///     </list>
    /// </summary>
    public partial class NDArray
    {
        /// <summary>
        /// Element-wise left shift. Integer dtypes only.
        /// Shifts bits of <paramref name="lhs"/> left by <paramref name="rhs"/>.
        /// Broadcast-aware.
        /// </summary>
        /// <param name="lhs">The values.</param>
        /// <param name="rhs">The shift counts.</param>
        /// <returns>A new array in the operands' common dtype; an <see cref="NDMatrix"/> when the counts are one, as NumPy's
        ///     <c>a &lt;&lt; m</c>.</returns>
        /// <exception cref="TypeError">An operand is not of integers.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="ValueError">The counts are a matrix and the result has more than two axes longer than 1 (<c>shape too large
        ///     to be a matrix.</c>).</exception>
        /// <remarks>The matrix is found at run time, as np.* functions find it, where every other operator has an overload for one:
        ///     <c>array &lt;&lt; matrix</c> has to be declared here, and beside such an overload <c>array &lt;&lt; 2</c> would bind to it, because
        ///     C# converts a number to a matrix as readily as to an array.</remarks>
        [SubclassAware]
        public static NDArray operator <<(NDArray lhs, NDArray rhs)
        {
            return rhs is NDMatrix ? np.left_shift(lhs, rhs) : lhs.TensorEngine.LeftShift(lhs, rhs);
        }

        /// <summary>
        /// <c>np.left_shift</c> of an array by an expression: an expression, evaluated with what it is part of.
        /// </summary>
        /// <param name="lhs">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="rhs">The shift counts.</param>
        /// <returns>The node.</returns>
        /// <exception cref="System.ArgumentNullException">An operand is null.</exception>
        /// <exception cref="System.ObjectDisposedException">The array was disposed.</exception>
        /// <remarks>Declared here because C# wants the left operand of a shift to be the declaring type; every other operator
        /// between the two is <see cref="Backends.Iteration.NDExpr"/>'s.</remarks>
        public static Backends.Iteration.NDExpr operator <<(NDArray lhs, Backends.Iteration.NDExpr rhs)
            => Backends.Iteration.NDExpr.LeftShift(lhs, rhs);

        /// <summary>
        /// <c>np.right_shift</c> of an array by an expression: an expression, evaluated with what it is part of.
        /// </summary>
        /// <param name="lhs">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="rhs">The shift counts.</param>
        /// <returns>The node.</returns>
        /// <exception cref="System.ArgumentNullException">An operand is null.</exception>
        /// <exception cref="System.ObjectDisposedException">The array was disposed.</exception>
        public static Backends.Iteration.NDExpr operator >>(NDArray lhs, Backends.Iteration.NDExpr rhs)
            => Backends.Iteration.NDExpr.RightShift(lhs, rhs);

        /// <summary>
        /// Element-wise left shift with any scalar or array-like on RHS.
        /// Converts RHS via <see cref="OperatorOperand"/>: a boxed C# number is the weak Python scalar NumPy's operator hands the ufunc, anything else np.asanyarray(rhs).
        /// </summary>
        // Scope: OperatorOperand(rhs) mints a temp for a scalar/array-like operand; [NDScoped]
        // reclaims it while leaving an NDArray-input passthrough untouched (see NDArray.AND.cs).
        [NDScoped]
        public static NDArray operator <<(NDArray lhs, object rhs)
        {
            return lhs << OperatorOperand(rhs);
        }

        /// <summary>
        /// Element-wise right shift. Integer dtypes only.
        /// Shifts bits of <paramref name="lhs"/> right by <paramref name="rhs"/>.
        /// Logical shift for unsigned types, arithmetic shift for signed types.
        /// Broadcast-aware.
        /// </summary>
        /// <param name="lhs">The values.</param>
        /// <param name="rhs">The shift counts.</param>
        /// <returns>A new array in the operands' common dtype; an <see cref="NDMatrix"/> when the counts are one
        ///     (<see cref="operator &lt;&lt;(NDArray, NDArray)"/> says why at run time).</returns>
        /// <exception cref="TypeError">An operand is not of integers.</exception>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="ValueError">The counts are a matrix and the result has more than two axes longer than 1.</exception>
        [SubclassAware]
        public static NDArray operator >>(NDArray lhs, NDArray rhs)
        {
            return rhs is NDMatrix ? np.right_shift(lhs, rhs) : lhs.TensorEngine.RightShift(lhs, rhs);
        }

        /// <summary>
        /// Element-wise right shift with any scalar or array-like on RHS.
        /// Converts RHS via <see cref="OperatorOperand"/>: a boxed C# number is the weak Python scalar NumPy's operator hands the ufunc, anything else np.asanyarray(rhs).
        /// </summary>
        // Scope: OperatorOperand(rhs) mints a temp for a scalar/array-like operand; [NDScoped]
        // reclaims it while leaving an NDArray-input passthrough untouched (see NDArray.AND.cs).
        [NDScoped]
        public static NDArray operator >>(NDArray lhs, object rhs)
        {
            return lhs >> OperatorOperand(rhs);
        }
    }
}
