using System;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>
        ///     Evaluate an expression tree over NDArrays in ONE fused pass —
        ///     no intermediate arrays, one read of each operand, one write of
        ///     the result (NumSharp extension; the NumPy-ecosystem equivalent
        ///     is numexpr.evaluate).
        /// </summary>
        /// <param name="expr">
        ///     Expression with embedded array leaves, or with positional <see cref="NDExpr.Input"/> leaves that
        ///     <paramref name="operands"/> fills. NDArrays convert implicitly, so one cast lights up the whole operator
        ///     set:
        ///     <code>
        ///     NDArray r = np.evaluate((NDExpr)a * b + 2);                              // a*b+2 fused
        ///     NDArray d = np.evaluate((NDExpr.Arr(a) - b) / (NDExpr.Arr(a) + b));
        ///     NDArray s = np.evaluate(NDExpr.Sum((NDExpr)a * b));                     // one-pass sum(a*b)
        ///     NDArray p = np.evaluate(NDExpr.Input(0) * NDExpr.Input(1), new[] { a, b }); // positional operands
        ///     NDArray o = np.evaluate((NDExpr)a * b, @out: x);                         // into x
        ///     </code>
        ///     A repeated NDArray reference becomes ONE iterator operand. Text operands (<c>S</c>, <c>U</c> and
        ///     <c>StringDType</c> arrays, and a C# <c>string</c>, which is NumPy's <c>str</c>) take part through the six
        ///     comparisons, each computed as NumPy's own string comparison before the fused pass reads its bool result:
        ///     <code>
        ///     NDArray m = np.evaluate(NDExpr.Equal(city, "paris") &amp; ((NDExpr)age &gt; 30));   // text and numbers, one call
        ///     </code>
        /// </param>
        /// <param name="operands">
        ///     The operands of a tree built over positional <see cref="NDExpr.Input"/> leaves, by position, or null (the
        ///     default) for a tree whose leaves embed their arrays. An operand that no leaf names takes no part: neither its
        ///     shape nor its dtype matters. Text operands follow the same rule as embedded text leaves (see
        ///     <paramref name="expr"/>), and a C# <c>string</c> can stand in such a tree.
        /// </param>
        /// <param name="out">
        ///     Optional pre-allocated result (ufunc out= rules: joins the
        ///     broadcast but is never stretched; cast from the resolved dtype
        ///     under <paramref name="casting"/>; may alias an input — overlap-safe).
        ///     Mutually exclusive with <paramref name="dtype"/>. Pass it by name: the second position is
        ///     <paramref name="operands"/>.
        /// </param>
        /// <param name="where">
        ///     Optional boolean write mask (ufunc where= convention): the result is written only where the mask is
        ///     True. The other elements of <paramref name="out"/> are not touched, so threads may fill one array
        ///     through masks that exclude each other; without <paramref name="out"/> they are left uninitialised,
        ///     as NumPy's ufuncs leave them. A delegate (<c>NDExpr.Call</c>) sees the selected elements only. What
        ///     the call costs depends on the number of elements, hardly on how the selected ones are scattered.
        ///     The mask broadcasts with the inputs and <paramref name="out"/> but never stretches a provided
        ///     <paramref name="out"/>, and must be a boolean array. Refused for a reduction, whose mask selects
        ///     what is REDUCED: give it to the node, <c>NDExpr.Sum(expr, where: mask)</c>.
        /// </param>
        /// <param name="dtype">
        ///     Optional result dtype — an implicit root cast (plan P4.5): the tree still COMPUTES at its
        ///     natural per-node NEP50 dtypes and the RESULT is cast to this, so
        ///     <c>np.evaluate(expr, dtype: X)</c> equals <c>np.evaluate(expr).astype(X)</c> in one fused
        ///     pass. NOT the dtype a reduction accumulates in, so it is refused for a reduction: give that one to the
        ///     node, <c>NDExpr.Sum(expr, dtype: np.float64)</c>. Mutually exclusive with
        ///     <paramref name="out"/> (which already fixes the result dtype).
        /// </param>
        /// <param name="casting">
        ///     The cast rule enforced when a caller <paramref name="out"/> has a different dtype than the
        ///     resolved result ('no'/'equiv'/'safe'/'same_kind'/'unsafe'); default (null) is NumPy's ufunc
        ///     <c>same_kind</c>. With no <paramref name="out"/> it only validates the string.
        /// </param>
        /// <param name="order">
        ///     The memory layout of a FRESH result (plan P4.5): 'K' (default) keeps today's heuristic
        ///     (column-major only when every input is strictly F-contiguous, else row-major), 'C' forces
        ///     row-major, 'F' forces column-major, 'A' resolves like 'K'. A caller <paramref name="out"/>
        ///     keeps its own layout, and a reduction (a fixed-layout result) rejects a non-'K' order.
        /// </param>
        /// <returns>
        ///     The evaluated array at the tree's NumPy result_type (or <paramref name="dtype"/> if given) —
        ///     dtypes otherwise match the equivalent unfused NumPy expression node-for-node (NEP50,
        ///     including weak python-scalar literals), and so does the class: a <see cref="NDMatrix"/> operand makes
        ///     the result a matrix wherever NumPy's functions pass it on. Root reductions
        ///     (<see cref="NDExpr.Sum(NDExpr, NDAxis?, DType, bool, NDExpr, NDExpr)"/> and its siblings) return what
        ///     their np.* function returns; over every axis a 0-d array of the caller's own, writeable.
        /// </returns>
        /// <exception cref="TypeError"><paramref name="out"/> is not reachable from the result dtype under
        ///     <paramref name="casting"/> (NumPy's UFuncTypeError text); or a node NumPy has no loop for (a bitwise node
        ///     or invert of floats, floor / ceil / trunc / floor_divide / remainder of complex, ...), with NumPy's
        ///     text.</exception>
        /// <exception cref="ArgumentException">Both <paramref name="dtype"/> and <paramref name="out"/> were given;
        ///     <paramref name="where"/> is not a boolean array (NumPy's verbatim "Cannot cast … to dtype('bool')
        ///     according to the rule 'safe'"); <paramref name="operands"/> is empty; or the tree mixes binding styles
        ///     (embedded arrays with <paramref name="operands"/>, or <see cref="NDExpr.Input"/> leaves without
        ///     them).</exception>
        /// <exception cref="System.InvalidOperationException">An <see cref="NDExpr.Input"/> leaf names a position past
        ///     <paramref name="operands"/>.</exception>
        /// <exception cref="ValueError">A read-only <paramref name="out"/>; <paramref name="casting"/> is not a legal rule, or <paramref name="order"/> is not one of 'C'/'F'/'A'/'K';
        ///     a reduction's <paramref name="out"/> of another shape than its result (NumPy's reduction texts); a
        ///     <c>Min</c> / <c>Max</c> over an empty axis or array (<c>zero-size array to reduction operation maximum
        ///     which has no identity</c>).</exception>
        /// <exception cref="StringComputationNotSupportedException">A node takes a text operand where NumPy's answer is not a number or a bool — a text result (concatenation, a <c>Where</c> with text branches, a bare text leaf), a reduction of text other than <c>Any</c> / <c>All</c> / <c>CountNonzero</c>, an arithmetic or math node (the message names it); raised when the expression's program is built, before any text is read. The comparisons, the truth readers, <c>IsNaN</c>, <c>Cast</c> to a number and the numpy.strings factories compute on text.</exception>
        /// <exception cref="TypeError">A text node NumPy refuses (a comparison of <c>S</c> with <c>U</c> or of text with a number, a numpy.strings function over the wrong class, <c>IsNaN</c> of <c>S</c> / <c>U</c>), with NumPy's <c>UFuncTypeError</c> text.</exception>
        /// <exception cref="OverflowError">A <c>Cast</c> of text to an integer whose parsed value is out of the target's range (NumPy's <c>OverflowError</c>).</exception>
        /// <exception cref="ArgumentNullException"><paramref name="expr"/> is null, or an entry of <paramref name="operands"/> is.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="dtype"/>, a non-'K' <paramref name="order"/>, or a <paramref name="where"/> mask was given for a reduction tree (the message names the node's own argument); a reduction stands below another node; or the operands' engine has no fused evaluation.</exception>
        /// <remarks>
        ///     One overload, its optional parameters defaulted (the np-layer dtype plan's D11, D19: a function NumPy does not
        ///     have keeps one overload). The whole call is the engine member
        ///     <see cref="TensorEngine.Evaluate(NDExpr, NDArray[], NDArray, NDArray, DType, string, char)"/>, which takes the
        ///     keywords as given and checks them in this order: a read-only <paramref name="out"/>, then the keyword bundle,
        ///     then the tree itself when its program is built (a text node it does not compute among them).
        /// </remarks>
        public static NDArray evaluate(NDExpr expr, NDArray[] operands = null, NDArray @out = null, NDArray where = null,
            DType dtype = null, string casting = null, char order = 'K')
            => NDExprOverSubclass.Evaluate(expr, operands, @out, where, dtype, casting, order);

        /// <summary>
        ///     np.dot(a, b) dispatches on <c>a.TensorEngine</c>; np.evaluate follows the same rule
        ///     with the first array the tree references (ARCHITECTURE.md P2), so an array bound to
        ///     an alternative engine is evaluated by that engine. A constant-only tree names no
        ///     array, so no operand decides and <see cref="TensorEngine.Default"/> evaluates it (to
        ///     the 0-d array NumPy makes of the number).
        /// </summary>
        /// <param name="expr">The tree, or null (the engine member refuses it).</param>
        /// <param name="operands">The positional operands, or null when the tree's own leaves hold the arrays.</param>
        /// <returns>The engine of the first operand (or the tree's first array leaf), else <see cref="TensorEngine.Default"/>.</returns>
        internal static TensorEngine ResolveEngine(NDExpr expr, NDArray[] operands)
        {
            NDArray first = operands is { Length: > 0 } ? operands[0] : expr?.FirstArray();
            return first is null ? TensorEngine.Default : first.TensorEngine;
        }
    }
}
