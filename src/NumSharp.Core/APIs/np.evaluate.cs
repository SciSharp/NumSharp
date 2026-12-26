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
        ///     NDArray z = np.evaluate(((NDExpr)a - NDExpr.Mean(a)) / NDExpr.Std(a));   // reductions, then one pass
        ///     NDArray p = np.evaluate(NDExpr.Input(0) * NDExpr.Input(1), new[] { a, b }); // positional operands
        ///     NDArray o = np.evaluate((NDExpr)a * b, @out: x);                         // into x
        ///     </code>
        ///     A repeated NDArray reference becomes ONE iterator operand. A reduction inside the expression is computed before
        ///     the pass that reads it, and broadcasts like the array np.* returns; at the root it is the result. Text operands (<c>S</c>, <c>U</c> and
        ///     <c>StringDType</c> arrays, and a C# <c>string</c>, which is NumPy's <c>str</c>) take every node that NumPy has a
        ///     loop for, each computed as NumPy's own function before the fused pass reads its result:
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
        ///     <paramref name="out"/>, and must be a boolean array. Refused for a reduction at the root, whose mask selects
        ///     what is REDUCED: give it to the node, <c>NDExpr.Sum(expr, where: mask)</c>.
        /// </param>
        /// <param name="dtype">
        ///     Optional result dtype — an implicit root cast: the tree still COMPUTES at its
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
        ///     The memory order of a FRESH result, as NumPy's last statement takes it: 'K' (default) follows the
        ///     operands of each statement, 'C' is row-major, 'F' column-major, and 'A' column-major when every operand
        ///     of the last statement is F-contiguous, else row-major. A caller <paramref name="out"/> keeps its own
        ///     layout, and a reduction, whose function has no such keyword, refuses any order but 'K'.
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
        /// <exception cref="StringComputationNotSupportedException">A delegate (<c>NDExpr.Call</c>) is given text, which its
        ///     parameters, numbers all, cannot hold.</exception>
        /// <exception cref="TypeError">A text node NumPy refuses (a comparison of <c>S</c> with <c>U</c> or of text with a
        ///     number, the square root of text, a numpy.strings function over the wrong class, <c>IsNaN</c> of <c>S</c> /
        ///     <c>U</c>), with NumPy's <c>UFuncTypeError</c> text.</exception>
        /// <exception cref="OverflowError">A <c>Cast</c> of text to an integer whose parsed value is out of the target's range (NumPy's <c>OverflowError</c>).</exception>
        /// <exception cref="ArgumentNullException"><paramref name="expr"/> is null, or an entry of <paramref name="operands"/> is.</exception>
        /// <exception cref="System.NotSupportedException"><paramref name="dtype"/>, a non-'K' <paramref name="order"/>, or a <paramref name="where"/> mask was given for a reduction at the root (the message names the node's own argument); or the operands' engine has no fused evaluation.</exception>
        /// <remarks>
        ///     The first call over an expression compiles it, and later ones, over an equal expression built anew too, find
        ///     what it made. A loop that keeps its expression can hold on to it: <see cref="NDExpr.Compile()"/> returns a handle
        ///     that takes the same keywords.
        ///     <para>
        ///     The whole call is the engine member
        ///     <see cref="TensorEngine.Evaluate(NDExpr, NDArray[], NDArray, NDArray, DType, string, char)"/>, which takes the
        ///     keywords as given and checks them in this order: a read-only <paramref name="out"/>, then the other keywords,
        ///     then the tree itself when its program is built.
        ///     </para>
        /// </remarks>
        public static NDArray evaluate(NDExpr expr, NDArray[] operands = null, NDArray @out = null, NDArray where = null,
            DType dtype = null, string casting = null, char order = 'K')
            => NDExprOverSubclass.Evaluate(expr, operands, @out, where, dtype, casting, order);

        /// <summary>
        ///     Evaluates several expressions in one call: an array that all of them read is fetched from memory once, and a part that two
        ///     of them hold is computed once.
        /// </summary>
        /// <param name="exprs">
        ///     The expressions. Every one embeds its arrays, or every one has positional <see cref="NDExpr.Input"/> leaves, which name
        ///     <paramref name="operands"/>.
        ///     <code>
        ///     // One step of Adam: the new moments are written over the old ones, and the weights read the new.
        ///     var m2 = b1 * (NDExpr)m + (1 - b1) * g;
        ///     var v2 = b2 * (NDExpr)v + (1 - b2) * NDExpr.Square(g);
        ///     np.evaluate(new[] { m2, v2, p - rate * m2 / (NDExpr.Sqrt(v2) + eps) }, @out: new[] { m, v, p });
        ///     </code>
        /// </param>
        /// <param name="operands">The operands of expressions over positional leaves, which they share, or null.</param>
        /// <param name="out">
        ///     Per expression a pre-allocated result, null for a fresh one; null for none at all. One may be an operand, of its own
        ///     expression or of another: every expression reads the arrays as they were before the call. Where two share memory, the
        ///     later expression's values stay.
        /// </param>
        /// <returns>
        ///     The results in the order of the expressions, each what <see cref="evaluate(NDExpr, NDArray[], NDArray, NDArray, DType, string, char)"/>
        ///     gives for its expression alone: dtype, shape, layout and bits. The array of an <paramref name="out"/> is returned as it
        ///     is. Empty for no expressions.
        /// </returns>
        /// <exception cref="ArgumentNullException"><paramref name="exprs"/>, one of them, or an entry of <paramref name="operands"/> is
        ///     null.</exception>
        /// <exception cref="ArgumentException"><paramref name="operands"/> is empty, or the expressions mix the two kinds of leaves, one
        ///     with another as well.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> has another number of entries than <paramref name="exprs"/>, or one of them
        ///     is read-only.</exception>
        /// <exception cref="TypeError">An expression has a statement that NumPy has no loop for, or its result does not go into its
        ///     <paramref name="out"/>. Whatever else np.evaluate raises for one of them, it raises here.</exception>
        /// <exception cref="System.NotSupportedException">The operands' engine has no fused evaluation.</exception>
        /// <remarks>
        ///     Elementwise expressions of one shape run in one pass. One of another shape, a reduction, and one that calls a delegate is
        ///     evaluated by itself in the same call, after what it shares with the others has been computed once: a delegate's value that
        ///     two expressions read, a sum that one is and another divides by. When one expression is refused, the results of others may
        ///     already be in their <paramref name="out"/>.
        /// </remarks>
        public static NDArray[] evaluate(NDExpr[] exprs, NDArray[] operands = null, NDArray[] @out = null)
            => NDExprOverSubclass.Evaluate(exprs, operands, @out);

        /// <summary>
        ///     Evaluates two expressions in one call and gives a named pair:
        ///     <c>var (low, high) = np.evaluate((x - s, x + s));</c>, or the two parts of a function that has two,
        ///     <c>var (whole, rest) = np.evaluate(NDExpr.Divmod(a, b));</c>.
        /// </summary>
        /// <param name="exprs">The expressions.</param>
        /// <param name="operands">The operands of expressions over positional leaves, or null.</param>
        /// <param name="out">Per expression a pre-allocated result or null; null for none at all.</param>
        /// <returns>The results.</returns>
        /// <exception cref="ArgumentNullException">An expression or an operand is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="operands"/> is empty, or the expressions mix the two kinds of
        ///     leaves.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> does not have two entries, or one of them is read-only.</exception>
        /// <exception cref="TypeError">What <see cref="evaluate(NDExpr[], NDArray[], NDArray[])"/> raises, whose call this is.</exception>
        /// <exception cref="System.NotSupportedException">The operands' engine has no fused evaluation.</exception>
        public static (NDArray First, NDArray Second) evaluate((NDExpr First, NDExpr Second) exprs, NDArray[] operands = null, NDArray[] @out = null)
            => NDExprOverSubclass.Evaluate(exprs, operands, @out);

        /// <summary>Evaluates three expressions in one call and gives them as a named triple: the pair's twin.</summary>
        /// <param name="exprs">The expressions.</param>
        /// <param name="operands">The operands of expressions over positional leaves, or null.</param>
        /// <param name="out">Per expression a pre-allocated result or null; null for none at all.</param>
        /// <returns>The results.</returns>
        /// <exception cref="ArgumentNullException">An expression or an operand is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="operands"/> is empty, or the expressions mix the two kinds of
        ///     leaves.</exception>
        /// <exception cref="ValueError"><paramref name="out"/> does not have three entries, or one of them is read-only.</exception>
        /// <exception cref="TypeError">What <see cref="evaluate(NDExpr[], NDArray[], NDArray[])"/> raises, whose call this is.</exception>
        /// <exception cref="System.NotSupportedException">The operands' engine has no fused evaluation.</exception>
        public static (NDArray First, NDArray Second, NDArray Third) evaluate((NDExpr First, NDExpr Second, NDExpr Third) exprs, NDArray[] operands = null, NDArray[] @out = null)
            => NDExprOverSubclass.Evaluate(exprs, operands, @out);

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
