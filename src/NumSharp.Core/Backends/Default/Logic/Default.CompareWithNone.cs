using System;
using NumSharp.Backends.Kernels;

// =============================================================================
// Default.CompareWithNone.cs — a comparison with Python's None, which C# writes null
// =============================================================================
//
// np.equal(a, None) has no loop over numbers. NumPy makes None an object array, casts `a` to object and lets Python compare each
// pair: an element never equals None, and an ordering of the two is a TypeError that names the element's Python type,
//
//     np.array([1., 2.]) == None     [False False]
//     np.array([1., 2.]) <  None     '<' not supported between instances of 'float' and 'NoneType'
//
// NumSharp has no object dtype and needs none for this: what an element is does not matter, only whether there is one. So the loop
// runs over a bool per element that says "this is None". Its shapes, its memory order, its out=, where= and dtype= are the ones of
// the call, and the engine checks and lays out as it always does.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        ///     One of the six comparison ufuncs with null, Python's <c>None</c>, for an operand: no element equals it, and none is
        ///     ordered with it.
        /// </summary>
        /// <param name="op">The comparison.</param>
        /// <param name="lhs">The first operand; null for None.</param>
        /// <param name="rhs">The second operand; null for None.</param>
        /// <param name="dtype">NumPy's <c>dtype=</c>: bool, the only loop there is, or null for it.</param>
        /// <param name="out">The array to write into, or null for a new one.</param>
        /// <param name="where">The mask, or null for none.</param>
        /// <returns><paramref name="out"/>, or an <c>NDArray&lt;bool&gt;</c> in the broadcast shape and the operand's memory order. An
        ///     ordering returns only when it compared nothing: <paramref name="out"/> as it was, or an array without a set
        ///     element.</returns>
        /// <exception cref="TypeError">An ordering that compares an element (<c>'&lt;' not supported between instances of 'float' and
        ///     'NoneType'</c>).</exception>
        /// <exception cref="IncorrectTypeException"><paramref name="dtype"/> is not bool.</exception>
        /// <exception cref="ValueError">A read-only <paramref name="out"/>, or a short <c>numpy.char.chararray</c>, which NumPy copies
        ///     into an object array first (<c>Can only create a chararray from string data.</c>).</exception>
        /// <exception cref="IncorrectShapeException">The operand, <paramref name="out"/> and <paramref name="where"/> do not
        ///     broadcast.</exception>
        /// <exception cref="ArgumentException"><paramref name="where"/> is not a bool array.</exception>
        /// <remarks>The operand's elements are not read. Two nulls are <c>None == None</c>: a 0-d True.</remarks>
        [NDScoped]
        internal NDArray CompareWithNone(ComparisonOp op, NDArray lhs, NDArray rhs, DType dtype, NDArray @out, NDArray where)
        {
            string ufunc = UfuncName(op);
            // False == True wherever an element meets None, True == True where None meets None: the comparison of these two is the
            // answer.
            NDArray x1 = IsNone(lhs), x2 = IsNone(rhs);
            ValidateBoolLoopDtype(UfuncLoopCode(dtype, ufunc, x1, x2, @out, where), ufunc);
            // NumPy's loop is over objects, no dtype a chararray can have: its copy of a short one is refused before the shapes are
            // looked at. Bool stands for that dtype here, which is none for text either.
            if (NDCharArray.TrivialLoopCopyError(lhs ?? rhs, np.@bool, null, null, where) is { } refused)
                throw refused;
            if (op is ComparisonOp.Equal or ComparisonOp.NotEqual)
                return ExecuteComparison(x1, x2, op, @out, where);

            // An ordering stops at the first element it compares, before it writes one, and what is wrong with the call is refused before
            // that. So the call is made without an effect first, into an array like out= or under a mask that selects nothing.
            var result = where is null
                ? ExecuteComparison(x1, x2, op, @out is null ? null : new NDArray(@out.dtype, @out.Shape.KeepOrder(), false), null)
                : ExecuteComparison(x1, x2, op, @out, new NDArray(where.dtype, where.Shape.KeepOrder(), true));
            if (result.size > 0 && (where is null || Any(where)))
                throw NotOrdered(op, PythonNameOf(lhs), PythonNameOf(rhs));
            return @out ?? result.IntoGeneric<bool>();
        }

        /// <summary>What a comparison with None reads in an operand's place: for each of its elements whether it is None.</summary>
        /// <param name="operand">The operand, or null for None itself.</param>
        /// <returns>A new bool array, False everywhere and laid out as a ufunc lays out its result over <paramref name="operand"/>; a
        ///     0-d True for None.</returns>
        private static NDArray IsNone(NDArray operand)
            => operand is null ? NDArray.Scalar(true) : new NDArray(NPTypeCode.Boolean, Shape.NpyIterOutputShape(operand.Shape.dimensions, [operand.Shape]), true);

        /// <summary>The Python type of an operand's elements, as an error names it.</summary>
        /// <param name="operand">The operand, or null for None.</param>
        /// <returns><c>bool</c>, <c>int</c>, <c>float</c>, <c>complex</c>, <c>str</c>, <c>bytes</c> or <c>NoneType</c>.</returns>
        private static string PythonNameOf(NDArray operand) => operand is null ? "NoneType" : NDListArray.PyElementTypeName(operand.dtype);

        /// <summary>Python's refusal to order two objects of different types.</summary>
        /// <param name="op">The ordering.</param>
        /// <param name="left">The Python type on its left.</param>
        /// <param name="right">The Python type on its right.</param>
        /// <returns>The exception, for the caller to throw.</returns>
        internal static TypeError NotOrdered(ComparisonOp op, string left, string right)
        {
            string symbol = op switch
            {
                ComparisonOp.Less => "<",
                ComparisonOp.LessEqual => "<=",
                ComparisonOp.Greater => ">",
                _ => ">=",
            };
            return new TypeError($"'{symbol}' not supported between instances of '{left}' and '{right}'");
        }
    }
}
