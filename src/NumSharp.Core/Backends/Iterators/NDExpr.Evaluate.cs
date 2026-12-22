using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Evaluate.cs — np.evaluate surface of the expression DSL (Wave 6.1)
// =============================================================================
//
// Adds the pieces that turn the Tier-3C compiler into a user-facing fused
// evaluator:
//
//   • ArrayNode — an NDArray embedded directly as a leaf, so trees read
//     naturally: (NDExpr)a * b + 2. np.evaluate REBINDS array leaves to
//     positional InputNodes, deduplicating repeated references — the same
//     NDArray instance appearing twice becomes ONE iterator operand
//     ((a-b)/(a+b) iterates 3 streams, not 5).
//   • implicit conversions NDArray→NDExpr and numeric→Const, so a single
//     cast at the head of an expression lights up the whole operator set.
//   • the reductions' kinds (NDExprReduceKind); their factories and nodes are
//     in NDExpr.Reductions.cs.
//
// Binding is a pure rewrite: nodes are immutable, so BindArrays returns the
// same instance when no array leaf lives below a node, or a rebuilt node
// otherwise. A node that several others read is rebuilt once, for all of them
// (NDExpr.Nodes.cs). The bound tree is what typing + emission consume.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    /// The NumPy functions a <see cref="ReduceNode"/> can stand for. Each kind is that function over the array NumPy's sequence
    /// holds for the child — its bits, dtype, empty-input rule and errors — whichever route computes it (streamed, or the
    /// engine's function itself: <c>DefaultEngine.Evaluate.Reduce.cs</c>).
    /// </summary>
    /// <remarks>
    /// <see cref="Any"/> / <see cref="All"/> are their OWN kinds, not <see cref="Max"/> / <see cref="Min"/>
    /// over a boolean child: <c>logical_or</c> / <c>logical_and</c> carry the identities <c>False</c> /
    /// <c>True</c>, so a reduction over an EMPTY input is <c>False</c> / <c>True</c> — where
    /// <c>maximum.reduce</c> / <c>minimum.reduce</c> raise "zero-size array … which has no identity". They
    /// also return <c>bool</c> where a bool <see cref="Sum"/> would widen to int64.
    /// </remarks>
    public enum NDExprReduceKind : byte
    {
        /// <summary><c>np.sum</c>: bool / signed integers sum in int64 (unsigned in uint64) and wrap; 0 for an empty input.
        /// Also the kind behind <c>NDExpr.CountNonzero</c> and <c>NDExpr.NanSum</c>.</summary>
        Sum,

        /// <summary><c>np.prod</c>: <see cref="Sum"/>'s dtypes; 1 for an empty input.</summary>
        Prod,

        /// <summary><c>np.min</c>: the child's dtype, a NaN propagates, an empty input raises.</summary>
        Min,

        /// <summary><c>np.max</c>: the child's dtype, a NaN propagates, an empty input raises.</summary>
        Max,

        /// <summary><c>np.mean</c>: float64 for integers and bool, the child's dtype otherwise; NaN for an empty input.</summary>
        Mean,

        /// <summary><c>np.any</c>: a bool, <c>False</c> for an empty input.</summary>
        Any,

        /// <summary><c>np.all</c>: a bool, <c>True</c> for an empty input.</summary>
        All,

        /// <summary>
        /// <c>np.ptp</c> — peak-to-peak (<c>max - min</c>) of the child. Result dtype is the child's
        /// (integer/unsigned overflow WRAPS exactly as NumPy's, since it is a plain subtract of two
        /// same-dtype reductions), a NaN in the child propagates to the result, and an empty input raises.
        /// It reads its operand twice, so a computed child is evaluated into an array first.
        /// </summary>
        Ptp,

        /// <summary>
        /// <c>np.nanmin</c> — minimum ignoring NaN. Result dtype is the child's; a float/complex child
        /// has its NaNs skipped (an ALL-NaN input yields NaN, matching NumPy's all-NaN-slice contract),
        /// while an integer/bool child carries no NaN and is a plain minimum.
        /// </summary>
        NanMin,

        /// <summary>
        /// <c>np.nanmax</c> — maximum ignoring NaN (the <see cref="NanMin"/> twin, all-NaN → NaN).
        /// </summary>
        NanMax,

        /// <summary>
        /// <c>np.argmax</c> — the index of the maximum: an int64 (NumPy's <c>intp</c>), NOT the child dtype. The FIRST
        /// maximum in C order wins, and a NaN counts as the largest, so the FIRST NaN wins; an empty input raises.
        /// </summary>
        ArgMax,

        /// <summary>
        /// <c>np.argmin</c> — the index of the minimum (the <see cref="ArgMax"/> twin: int64, first tie / first NaN wins).
        /// </summary>
        ArgMin,

        /// <summary>
        /// <c>np.nanmean</c> — the arithmetic mean with NaNs skipped. Result dtype follows <see cref="Mean"/>, an
        /// ALL-NaN input yields NaN, and an integer/bool child — carrying no NaN — is exactly <c>Mean</c>.
        /// It needs the count of the elements it kept, so a computed child is evaluated into an array first.
        /// </summary>
        NanMean,

        /// <summary>
        /// <c>np.var</c> — the variance <c>Σ|x−mean|² / (N−ddof)</c> (population variance at the default
        /// <c>ddof=0</c>). Result dtype follows <see cref="Mean"/>, except that a complex128 child yields a <b>real</b>
        /// float64 variance. A NaN anywhere PROPAGATES; <c>ddof ≥ N</c> divides by a clamped
        /// zero → <c>+inf</c> (or NaN when the numerator is zero), and an empty input yields NaN.
        /// It needs the mean before the deviations, so a computed child is evaluated into an array first.
        /// The degrees-of-freedom offset is carried in the node's arguments (<see cref="NDExprReduceArguments.Ddof"/>) and is
        /// part of the program identity.
        /// </summary>
        Var,

        /// <summary>
        /// <c>np.std</c> — the standard deviation <c>sqrt(var)</c> (the <see cref="Var"/> twin, same
        /// result dtypes / ddof / NaN-propagation / empty→NaN semantics).
        /// </summary>
        Std,
    }

    /// <summary>
    /// Operand collection for binding array leaves: deduplicates by reference
    /// so a repeated NDArray maps to one iterator operand.
    /// </summary>
    [NDBorrowed] // the operands an expression is bound over are the caller's arrays
    internal sealed class NDExprBindContext
    {
        /// <summary>The distinct arrays met so far, in first-visit order: array <c>i</c> becomes <c>Input(i)</c>.</summary>
        public readonly List<NDArray> Operands = new();

        /// <summary>
        /// A rewrite hook for a pass over an already-bound tree (null in ordinary binding): called for every node but the
        /// leaves with the original node and the one rebuilt over its rewritten operands (so nested nodes are rewritten first,
        /// in evaluation order); a non-null return takes the node's place for everything that reads it. The staging
        /// (NDExpr.Statements.cs) turns nodes into stage-result leaves through it.
        /// </summary>
        /// <remarks>Called once per node, not once per reader: a stage added here runs once however often its result is
        /// read.</remarks>
        public Func<NDExpr, NDExpr, NDExpr> NodeRewrite;

        /// <summary>
        /// A rewrite hook for positional leaves (null in ordinary binding): called by every <see cref="InputNode"/>; a
        /// non-null return replaces the leaf. The staging renumbers a child subtree's inputs through it, so
        /// the child is evaluated over exactly the operands it reads.
        /// </summary>
        public Func<InputNode, NDExpr> InputRewrite;

        /// <summary>
        /// The numbers of the leaves of a positional tree whose inputs are not simply its operand list, by the walk that
        /// collected them (null in ordinary binding): positional leaves and C# strings then become inputs of that numbering.
        /// </summary>
        public NDExprOperandScratch Numbering;

        /// <summary>
        /// Asked before a node is entered (null in ordinary binding): a non-null answer takes its place, and what it reads is
        /// not visited for its sake. The division of a large tree (NDExpr.Blocks.cs) puts the value another part computes there.
        /// </summary>
        public Func<NDExpr, NDExpr> NodeInstead;

        /// <summary>What this pass made of each node it has entered: the node itself, or the one that takes its place for
        /// everything that reads it.</summary>
        internal readonly NDExprNodeMap<NDExpr> Rebuilt = new();

        /// <summary>The literals the pass has given a reader; created with the first one.</summary>
        private HashSet<ConstNode> _literals;

        /// <summary>
        /// The node a literal's reader gets: the literal for the first of them, a copy for every other one, so that each reader
        /// types a literal of its own.
        /// </summary>
        /// <param name="literal">The literal.</param>
        /// <returns>The literal, or a copy of it.</returns>
        internal ConstNode ForReader(ConstNode literal)
            => (_literals ??= new HashSet<ConstNode>(ReferenceEqualityComparer.Instance)).Add(literal) ? literal : literal.Copy();

        /// <summary>The distinct objects met so far that the tree calls, in first-visit order.</summary>
        public readonly List<object> Callees = new();

        /// <summary>The number of an object the tree calls, adding it the first time it is met.</summary>
        /// <param name="callee">The object, compared by reference.</param>
        /// <returns>Its position in <see cref="Callees"/>, or its number in <see cref="Numbering"/>, which has met them
        /// all.</returns>
        public int NumberOf(object callee)
        {
            if (Numbering is not null)
                return Numbering.IndexOf(callee);
            int known = Callees.FindIndex(c => ReferenceEquals(c, callee));
            if (known >= 0)
                return known;
            Callees.Add(callee);
            return Callees.Count - 1;
        }

        /// <summary>The operand number of an array, adding it the first time it is met.</summary>
        /// <param name="array">The array, compared by reference: two views of one buffer are two operands.</param>
        /// <returns>Its position in <see cref="Operands"/>, or its number in <see cref="Numbering"/>, where every leaf has one
        /// already.</returns>
        public int IndexOf(NDArray array)
        {
            if (Numbering is not null)
                return Numbering.IndexOf(array);
            for (int i = 0; i < Operands.Count; i++)
            {
                if (ReferenceEquals(Operands[i], array))
                    return i;
            }

            // A text leaf (S, U or StringDType) binds like any other: the program build lowers the nodes that compute on
            // it into stages (NDExpr.Text.cs), so the fused kernel itself only ever sees numbers.
            Operands.Add(array);
            return Operands.Count - 1;
        }
    }

    public abstract partial class NDExpr
    {
        // ===================================================================
        // Array leaves + literal sugar
        // ===================================================================

        /// <summary>
        /// Embed an NDArray directly as an expression leaf. np.evaluate binds
        /// every distinct array (by reference) to one iterator operand.
        /// </summary>
        /// <param name="array">The array; captured without a check that it is still alive, which the evaluation
        /// makes.</param>
        /// <returns>A leaf over it.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
        public static NDExpr Arr(NDArray array) => new ArrayNode(array);

        /// <summary>
        ///     Captures an NDArray as an expression leaf - the array itself, by reference (no copy): <c>np.evaluate</c> binds
        ///     it to an iterator operand when the expression runs, so the values read are the array's at that time.
        /// </summary>
        /// <param name="array">The array to capture.</param>
        /// <returns>An <see cref="ArrayNode"/> leaf referencing <paramref name="array"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="array"/> is null (<see cref="ArrayNode"/>'s own
        ///     check).</exception>
        /// <exception cref="ObjectDisposedException"><paramref name="array"/> was disposed: the leaf would reference a
        ///     buffer the pool may already have handed to another array (the owner's decision of 2026-12-18: every alias
        ///     conversion refuses a disposed array).</exception>
        /// <remarks>
        ///     An array disposed AFTER the expression was built, or captured by <see cref="Arr"/> - a method, not a
        ///     conversion - is refused when the expression is evaluated.
        /// </remarks>
        public static implicit operator NDExpr(NDArray array)
        {
            // null keeps ArrayNode's ArgumentNullException; a disposed array is refused before it is captured.
            if (array is not null)
                NDArray.ThrowIfDisposedForCast(array);
            return new ArrayNode(array);
        }
        public static implicit operator NDExpr(double value) => Const(value);
        public static implicit operator NDExpr(float value) => Const(value);
        public static implicit operator NDExpr(int value) => Const(value);
        public static implicit operator NDExpr(long value) => Const(value);
        public static implicit operator NDExpr(uint value) => Const(value);
        public static implicit operator NDExpr(ulong value) => Const(value);
        public static implicit operator NDExpr(bool value) => Const(value);
        public static implicit operator NDExpr(System.Numerics.Complex value) => Const(value);
        public static implicit operator NDExpr(Half value) => Const(value);
        public static implicit operator NDExpr(decimal value) => Const(value);

        // Mixed NDExpr/NDArray operators. Exact-match overloads are required:
        // through implicit conversions alone, `expr * ndarray` is ambiguous
        // between NDExpr.op_*(NDExpr, NDExpr) and NDArray's own
        // object-accepting operator overloads. Each captures its array through the
        // conversion it saves the caller, the check for a disposed one included.

        /// <summary><c>np.add</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator +(NDExpr a, NDArray b) => Add(a, (NDExpr)b);

        /// <summary><c>np.add</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator +(NDArray a, NDExpr b) => Add((NDExpr)a, b);

        /// <summary><c>np.subtract</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator -(NDExpr a, NDArray b) => Subtract(a, (NDExpr)b);

        /// <summary><c>np.subtract</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator -(NDArray a, NDExpr b) => Subtract((NDExpr)a, b);

        /// <summary><c>np.multiply</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator *(NDExpr a, NDArray b) => Multiply(a, (NDExpr)b);

        /// <summary><c>np.multiply</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator *(NDArray a, NDExpr b) => Multiply((NDExpr)a, b);

        /// <summary><c>np.true_divide</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator /(NDExpr a, NDArray b) => Divide(a, (NDExpr)b);

        /// <summary><c>np.true_divide</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator /(NDArray a, NDExpr b) => Divide((NDExpr)a, b);

        /// <summary><c>np.remainder</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator %(NDExpr a, NDArray b) => Mod(a, (NDExpr)b);

        /// <summary><c>np.remainder</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator %(NDArray a, NDExpr b) => Mod((NDExpr)a, b);

        /// <summary><c>np.bitwise_and</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator &(NDExpr a, NDArray b) => BitwiseAnd(a, (NDExpr)b);

        /// <summary><c>np.bitwise_and</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator &(NDArray a, NDExpr b) => BitwiseAnd((NDExpr)a, b);

        /// <summary><c>np.bitwise_or</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator |(NDExpr a, NDArray b) => BitwiseOr(a, (NDExpr)b);

        /// <summary><c>np.bitwise_or</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator |(NDArray a, NDExpr b) => BitwiseOr((NDExpr)a, b);

        /// <summary><c>np.bitwise_xor</c> of an expression and an array, fused with what they are part of.</summary>
        /// <param name="a">The expression.</param>
        /// <param name="b">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator ^(NDExpr a, NDArray b) => BitwiseXor(a, (NDExpr)b);

        /// <summary><c>np.bitwise_xor</c> of an array and an expression, fused with what they are part of.</summary>
        /// <param name="a">The array, captured by reference: its elements are read when the expression is evaluated.</param>
        /// <param name="b">The expression.</param>
        /// <returns>The node.</returns>
        /// <exception cref="ArgumentNullException">An operand is null.</exception>
        /// <exception cref="ObjectDisposedException">The array was disposed.</exception>
        public static NDExpr operator ^(NDArray a, NDExpr b) => BitwiseXor((NDExpr)a, b);


        // Scalar operators. Also required as exact matches: without them a
        // literal binds to the (NDExpr, NDArray) overload through NDArray's
        // implicit numeric conversions (NDArray is the better conversion
        // target because NDArray→NDExpr exists), silently turning a WEAK
        // NEP50 literal into a strong scalar array — f4+2.5 would promote to
        // f8 instead of staying f4.
        public static NDExpr operator +(NDExpr a, double b) => Add(a, Const(b));
        public static NDExpr operator +(double a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator +(NDExpr a, long b) => Add(a, Const(b));
        public static NDExpr operator +(long a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator +(NDExpr a, int b) => Add(a, Const(b));
        public static NDExpr operator +(int a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator -(NDExpr a, double b) => Subtract(a, Const(b));
        public static NDExpr operator -(double a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator -(NDExpr a, long b) => Subtract(a, Const(b));
        public static NDExpr operator -(long a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator -(NDExpr a, int b) => Subtract(a, Const(b));
        public static NDExpr operator -(int a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator *(NDExpr a, double b) => Multiply(a, Const(b));
        public static NDExpr operator *(double a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator *(NDExpr a, long b) => Multiply(a, Const(b));
        public static NDExpr operator *(long a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator *(NDExpr a, int b) => Multiply(a, Const(b));
        public static NDExpr operator *(int a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator /(NDExpr a, double b) => Divide(a, Const(b));
        public static NDExpr operator /(double a, NDExpr b) => Divide(Const(a), b);
        public static NDExpr operator /(NDExpr a, long b) => Divide(a, Const(b));
        public static NDExpr operator /(long a, NDExpr b) => Divide(Const(a), b);
        public static NDExpr operator /(NDExpr a, int b) => Divide(a, Const(b));
        public static NDExpr operator /(int a, NDExpr b) => Divide(Const(a), b);
        public static NDExpr operator %(NDExpr a, double b) => Mod(a, Const(b));
        public static NDExpr operator %(double a, NDExpr b) => Mod(Const(a), b);
        public static NDExpr operator %(NDExpr a, long b) => Mod(a, Const(b));
        public static NDExpr operator %(long a, NDExpr b) => Mod(Const(a), b);
        public static NDExpr operator %(NDExpr a, int b) => Mod(a, Const(b));
        public static NDExpr operator %(int a, NDExpr b) => Mod(Const(a), b);
        public static NDExpr operator &(NDExpr a, long b) => BitwiseAnd(a, Const(b));
        public static NDExpr operator &(long a, NDExpr b) => BitwiseAnd(Const(a), b);
        public static NDExpr operator &(NDExpr a, int b) => BitwiseAnd(a, Const(b));
        public static NDExpr operator &(int a, NDExpr b) => BitwiseAnd(Const(a), b);
        public static NDExpr operator |(NDExpr a, long b) => BitwiseOr(a, Const(b));
        public static NDExpr operator |(long a, NDExpr b) => BitwiseOr(Const(a), b);
        public static NDExpr operator |(NDExpr a, int b) => BitwiseOr(a, Const(b));
        public static NDExpr operator |(int a, NDExpr b) => BitwiseOr(Const(a), b);
        public static NDExpr operator ^(NDExpr a, long b) => BitwiseXor(a, Const(b));
        public static NDExpr operator ^(long a, NDExpr b) => BitwiseXor(Const(a), b);
        public static NDExpr operator ^(NDExpr a, int b) => BitwiseXor(a, Const(b));
        public static NDExpr operator ^(int a, NDExpr b) => BitwiseXor(Const(a), b);

        // ulong: without an exact match a ulong literal has no implicit path to int/long and
        // would bind through double — turning `u8 + 18446744073709551615UL` into a float64
        // expression where NumPy keeps uint64 (and wraps). Complex: keeps the literal WEAK
        // (a Complex→NDArray conversion would make it a strong 0-d array and cost an operand).
        public static NDExpr operator +(NDExpr a, ulong b) => Add(a, Const(b));
        public static NDExpr operator +(ulong a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator -(NDExpr a, ulong b) => Subtract(a, Const(b));
        public static NDExpr operator -(ulong a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator *(NDExpr a, ulong b) => Multiply(a, Const(b));
        public static NDExpr operator *(ulong a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator /(NDExpr a, ulong b) => Divide(a, Const(b));
        public static NDExpr operator /(ulong a, NDExpr b) => Divide(Const(a), b);
        public static NDExpr operator %(NDExpr a, ulong b) => Mod(a, Const(b));
        public static NDExpr operator %(ulong a, NDExpr b) => Mod(Const(a), b);
        public static NDExpr operator &(NDExpr a, ulong b) => BitwiseAnd(a, Const(b));
        public static NDExpr operator &(ulong a, NDExpr b) => BitwiseAnd(Const(a), b);
        public static NDExpr operator |(NDExpr a, ulong b) => BitwiseOr(a, Const(b));
        public static NDExpr operator |(ulong a, NDExpr b) => BitwiseOr(Const(a), b);
        public static NDExpr operator ^(NDExpr a, ulong b) => BitwiseXor(a, Const(b));
        public static NDExpr operator ^(ulong a, NDExpr b) => BitwiseXor(Const(a), b);
        public static NDExpr operator +(NDExpr a, System.Numerics.Complex b) => Add(a, Const(b));
        public static NDExpr operator +(System.Numerics.Complex a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator -(NDExpr a, System.Numerics.Complex b) => Subtract(a, Const(b));
        public static NDExpr operator -(System.Numerics.Complex a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator *(NDExpr a, System.Numerics.Complex b) => Multiply(a, Const(b));
        public static NDExpr operator *(System.Numerics.Complex a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator /(NDExpr a, System.Numerics.Complex b) => Divide(a, Const(b));
        public static NDExpr operator /(System.Numerics.Complex a, NDExpr b) => Divide(Const(a), b);

        // Half / decimal: System.Numerics.Complex declares implicit conversions from BOTH (as from
        // every primitive), and Complex converts implicitly to NDExpr, so without an exact match the
        // Complex overloads above would capture `expr + (Half)2` and `expr + 0.1m` and type them
        // complex. The exact overloads keep them the STRONG float16 / decimal scalars they are.
        public static NDExpr operator +(NDExpr a, Half b) => Add(a, Const(b));
        public static NDExpr operator +(Half a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator -(NDExpr a, Half b) => Subtract(a, Const(b));
        public static NDExpr operator -(Half a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator *(NDExpr a, Half b) => Multiply(a, Const(b));
        public static NDExpr operator *(Half a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator /(NDExpr a, Half b) => Divide(a, Const(b));
        public static NDExpr operator /(Half a, NDExpr b) => Divide(Const(a), b);
        public static NDExpr operator +(NDExpr a, decimal b) => Add(a, Const(b));
        public static NDExpr operator +(decimal a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator -(NDExpr a, decimal b) => Subtract(a, Const(b));
        public static NDExpr operator -(decimal a, NDExpr b) => Subtract(Const(a), b);
        public static NDExpr operator *(NDExpr a, decimal b) => Multiply(a, Const(b));
        public static NDExpr operator *(decimal a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator /(NDExpr a, decimal b) => Divide(a, Const(b));
        public static NDExpr operator /(decimal a, NDExpr b) => Divide(Const(a), b);
        public static NDExpr operator %(NDExpr a, decimal b) => Mod(a, Const(b));
        public static NDExpr operator %(decimal a, NDExpr b) => Mod(Const(a), b);

        // bool: a WEAK Python bool (adopts any dtype); without the exact match it would bind through
        // NDArray's bool conversion as a strong 0-d operand — same dtype, one more iterator stream.
        public static NDExpr operator +(NDExpr a, bool b) => Add(a, Const(b));
        public static NDExpr operator +(bool a, NDExpr b) => Add(Const(a), b);
        public static NDExpr operator *(NDExpr a, bool b) => Multiply(a, Const(b));
        public static NDExpr operator *(bool a, NDExpr b) => Multiply(Const(a), b);
        public static NDExpr operator &(NDExpr a, bool b) => BitwiseAnd(a, Const(b));
        public static NDExpr operator &(bool a, NDExpr b) => BitwiseAnd(Const(a), b);
        public static NDExpr operator |(NDExpr a, bool b) => BitwiseOr(a, Const(b));
        public static NDExpr operator |(bool a, NDExpr b) => BitwiseOr(Const(a), b);
        public static NDExpr operator ^(NDExpr a, bool b) => BitwiseXor(a, Const(b));
        public static NDExpr operator ^(bool a, NDExpr b) => BitwiseXor(Const(a), b);

        // ===================================================================
        // Binding
        // ===================================================================

        /// <summary>
        /// Rewrite array leaves into positional inputs, collecting the distinct
        /// arrays into <paramref name="ctx"/>. Returns the same instance when
        /// the subtree contains no array leaf.
        /// </summary>
        /// <param name="ctx">The binding pass: its operand list, its rewrite hooks, and the shared nodes met so far.</param>
        /// <returns>The bound node. A node that several others read is bound once and the same instance answers all of them, so
        /// that the bound tree shares what the caller's tree shared.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal NDExpr BindArrays(NDExprBindContext ctx)
        {
            if (IsLeaf)
                return BindNode(ctx);
            NDExprStack.Descend();
            if (ctx.Rebuilt.TryGet(this, out var done))
                return done;
            var bound = ctx.NodeInstead?.Invoke(this) ?? BindNode(ctx);
            if (ctx.NodeRewrite is not null)
                bound = ctx.NodeRewrite(this, bound) ?? bound;
            ctx.Rebuilt.Set(this, bound);
            return bound;
        }

        /// <summary>One node's part of <see cref="BindArrays"/>.</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node over its bound operands: itself when none of them changed.</returns>
        internal abstract NDExpr BindNode(NDExprBindContext ctx);
    }

    public sealed partial class InputNode
    {
        /// <summary>
        /// A positional leaf is already bound, so binding keeps it — unless its input has another number
        /// (<see cref="NDExprBindContext.Numbering"/>) or a pass over a bound tree supplied
        /// <see cref="NDExprBindContext.InputRewrite"/>, which may renumber it (the fmax / fmin staging evaluates a child
        /// subtree over just the operands it reads).
        /// </summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This leaf, or the one of its input's number, or the rewrite's replacement.</returns>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            if (ctx.Numbering?.IndexOf(_index) is { } number && number != _index)
                return new InputNode(number);
            return ctx.InputRewrite?.Invoke(this) ?? this;
        }
    }

    public sealed partial class ConstNode
    {
        /// <summary>A literal is bound already; its second reader in the tree gets a copy
        /// (<see cref="NDExprBindContext.ForReader"/>).</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This literal or a copy of it.</returns>
        internal override NDExpr BindNode(NDExprBindContext ctx) => ctx.ForReader(this);
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx) => Over(_left.BindArrays(ctx), _right.BindArrays(ctx));
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var c = _child.BindArrays(ctx);
            return ReferenceEquals(c, _child) ? this : new UnaryNode(_op, c);
        }
    }

    public sealed partial class CastNode
    {
        /// <summary>
        ///     Binds the child, rebuilding this node over it (this node itself when it did not change); the rebuilt node keeps
        ///     a text target's descriptor.
        /// </summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node, or a copy over the bound child.</returns>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var c = _child.BindArrays(ctx);
            if (ReferenceEquals(c, _child))
                return this;
            return _textTarget is not null ? new CastNode(c, _textTarget) : new CastNode(c, _target);
        }
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var c = _child.BindArrays(ctx);
            return ReferenceEquals(c, _child) ? this : new RoundNode(c, _decimals);
        }
    }

    public sealed partial class ComparisonNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            // The rebuilt node keeps the truth-test flag (dropping it would let a factory's Any / All / CountNonzero of
            // text lower as a plain comparison).
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new ComparisonNode(_op, l, r, _truthTest);
        }
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new MinMaxNode(_isMin, l, r);
        }
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var c = _cond.BindArrays(ctx);
            var a = _a.BindArrays(ctx);
            var b = _b.BindArrays(ctx);
            return ReferenceEquals(c, _cond) && ReferenceEquals(a, _a) && ReferenceEquals(b, _b)
                ? this
                : new WhereNode(c, a, b, _dtype);
        }
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new LogicalNode(_op, l, r);
        }
    }

    public sealed partial class CallNode
    {
        /// <inheritdoc/>
        /// <remarks>The object the call needs gets its number, and the bound node does not hold it: a program outlives the
        ///     expression it was built from.</remarks>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            int number = _callee is null ? _number : ctx.NumberOf(_callee);   // before the arguments, as HashNode takes it
            NDExpr[]? rebound = null;
            for (int i = 0; i < _args.Length; i++)
            {
                var b = _args[i].BindArrays(ctx);
                if (!ReferenceEquals(b, _args[i]) && rebound is null)
                {
                    rebound = new NDExpr[_args.Length];
                    Array.Copy(_args, rebound, i);
                }

                if (rebound is not null)
                    rebound[i] = b;
            }

            return rebound is null && number == _number ? this : new CallNode(this, rebound ?? _args, number);
        }
    }

    // =========================================================================
    // Node: ArrayNode — an NDArray leaf, replaced by Input(i) during binding.
    // Never reaches typing or emission: np.evaluate always binds first.
    // =========================================================================

    [NDBorrowed] // an expression leaf references the caller's array; np.evaluate never owns its inputs
    public sealed partial class ArrayNode : NDExpr
    {
        private readonly NDArray _array;

        /// <summary>A leaf over <paramref name="array"/>, read when the expression is evaluated.</summary>
        /// <param name="array">The caller's array; neither copied nor owned.</param>
        /// <exception cref="ArgumentNullException"><paramref name="array"/> is null.</exception>
        public ArrayNode(NDArray array) : base(NDExprContent.Array)
            => _array = array ?? throw new ArgumentNullException(nameof(array));

        /// <summary>The caller's array.</summary>
        internal NDArray Array => _array;

        /// <inheritdoc/>
        internal override bool HasSimd => true;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: a kernel reads its operands from the iterator, so binding
        /// replaces every array by its operand number first.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw NotBound();

        /// <summary>The refusal of a compile that meets an embedded array.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        internal static InvalidOperationException NotBound()
            => new("ArrayNode must be bound before compilation — evaluate the tree via np.evaluate, " +
                   "or rewrite array leaves to NDExpr.Input(i) and pass the arrays to the iterator.");

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="EmitScalar"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "ArrayNode must be bound before compilation — evaluate the tree via np.evaluate.");

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
            => sb.Append("Arr[unbound]");

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: an array has a dtype once binding made it an input.</exception>
        internal override NDExprTypeInfo InferNode(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
            => throw new InvalidOperationException(
                "ArrayNode must be bound before typing — evaluate the tree via np.evaluate.");

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
            => new InputNode(ctx.IndexOf(_array));
    }
}
