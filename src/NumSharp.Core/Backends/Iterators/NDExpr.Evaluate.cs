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
//   • ReduceNode — root-only reductions of an arbitrary elementwise tree:
//     NumPy's function over the tree's values, streamed when the operands
//     allow (sum(a*b) reads a and b once and never writes a*b).
//
// Binding is a pure rewrite: nodes are immutable, so BindArrays returns the
// same instance when no array leaf lives below a node, or a rebuilt node
// otherwise. The bound tree is what typing + emission consume.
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
        /// Also the kind behind <see cref="NDExpr.CountNonzero(NDExpr)"/> and <see cref="NDExpr.NanSum(NDExpr)"/>.</summary>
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
        /// The degrees-of-freedom offset is carried on the node (<see cref="ReduceNode.Ddof"/>) and is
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
        public readonly List<NDArray> Operands = new();

        /// <summary>
        /// A rewrite hook for a pass over an already-bound tree (null in ordinary binding): called by every
        /// <see cref="BinaryNode"/> with the original node and its rewritten children, AFTER the children (so nested
        /// nodes are rewritten first, in evaluation order); a non-null return replaces the node. The float fmax / fmin
        /// staging (NDExpr.FMaxStages.cs) lowers those nodes into stage-result leaves through it.
        /// </summary>
        public Func<BinaryNode, NDExpr, NDExpr, NDExpr> BinaryRewrite;

        /// <summary>
        /// A rewrite hook for positional leaves (null in ordinary binding): called by every <see cref="InputNode"/>; a
        /// non-null return replaces the leaf. The fmax / fmin staging renumbers a child subtree's inputs through it, so
        /// the child is evaluated over exactly the operands it reads.
        /// </summary>
        public Func<InputNode, NDExpr> InputRewrite;

        /// <summary>
        /// Set by a node that only a text plan runs (a numpy.strings function, <see cref="StringsNode"/>, or a cast to a text
        /// dtype, <see cref="CastNode"/>) when it is bound: the program build then lowers the tree into stages even when no
        /// input is text, so the stage gives NumPy's answer per call (<c>StrLen</c> over an int array raises NumPy's no-loop
        /// error, <c>Cast(age, "U5")</c> formats the numbers) instead of a kernel build failing on a node that has no IL.
        /// </summary>
        public bool HoldsStageOnlyNode;

        /// <summary>
        /// Set by every <see cref="CallNode"/> the pass visits: the tree runs the caller's own code for each element. A
        /// route that would evaluate such a tree twice must evaluate it once into an array instead, as NumPy's statement
        /// does — a random source would give the two passes different values, and a slow function would run twice.
        /// </summary>
        public bool HoldsCall;

        public int IndexOf(NDArray array)
        {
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
        ///     Footgun: the check runs at capture only. An array disposed AFTER the expression was built is not caught here,
        ///     and <see cref="Arr"/> - a method, not a conversion - captures without the check, as every NumSharp entry point
        ///     does.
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
        // object-accepting operator overloads.
        public static NDExpr operator +(NDExpr a, NDArray b) => Add(a, Arr(b));
        public static NDExpr operator +(NDArray a, NDExpr b) => Add(Arr(a), b);
        public static NDExpr operator -(NDExpr a, NDArray b) => Subtract(a, Arr(b));
        public static NDExpr operator -(NDArray a, NDExpr b) => Subtract(Arr(a), b);
        public static NDExpr operator *(NDExpr a, NDArray b) => Multiply(a, Arr(b));
        public static NDExpr operator *(NDArray a, NDExpr b) => Multiply(Arr(a), b);
        public static NDExpr operator /(NDExpr a, NDArray b) => Divide(a, Arr(b));
        public static NDExpr operator /(NDArray a, NDExpr b) => Divide(Arr(a), b);
        public static NDExpr operator %(NDExpr a, NDArray b) => Mod(a, Arr(b));
        public static NDExpr operator %(NDArray a, NDExpr b) => Mod(Arr(a), b);
        public static NDExpr operator &(NDExpr a, NDArray b) => BitwiseAnd(a, Arr(b));
        public static NDExpr operator &(NDArray a, NDExpr b) => BitwiseAnd(Arr(a), b);
        public static NDExpr operator |(NDExpr a, NDArray b) => BitwiseOr(a, Arr(b));
        public static NDExpr operator |(NDArray a, NDExpr b) => BitwiseOr(Arr(a), b);
        public static NDExpr operator ^(NDExpr a, NDArray b) => BitwiseXor(a, Arr(b));
        public static NDExpr operator ^(NDArray a, NDExpr b) => BitwiseXor(Arr(a), b);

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
        // Reduction factories (root-only — see ReduceNode)
        // ===================================================================

        /// <summary>One-pass fused sum of the expression (NumPy dtype rules: int→int64, uint→uint64, floats preserved).</summary>
        public static NDExpr Sum(NDExpr x) => new ReduceNode(NDExprReduceKind.Sum, x);

        /// <summary>One-pass fused product of the expression.</summary>
        public static NDExpr Prod(NDExpr x) => new ReduceNode(NDExprReduceKind.Prod, x);

        /// <summary>One-pass fused minimum of the expression (NaN-propagating, like np.min).</summary>
        public static NDExpr Min(NDExpr x) => new ReduceNode(NDExprReduceKind.Min, x);

        /// <summary>One-pass fused maximum of the expression (NaN-propagating, like np.max).</summary>
        public static NDExpr Max(NDExpr x) => new ReduceNode(NDExprReduceKind.Max, x);

        /// <summary>One-pass fused arithmetic mean of the expression (ints→float64, floats preserved).</summary>
        public static NDExpr Mean(NDExpr x) => new ReduceNode(NDExprReduceKind.Mean, x);

        // --- axis-aware fused reductions (one pass, no intermediate; e.g. evaluate(Sum(a*b, axis:0))) ---

        /// <summary>One-pass fused sum of the expression along <paramref name="axis"/>.</summary>
        public static NDExpr Sum(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Sum, x, axis, keepdims);

        /// <summary>One-pass fused product of the expression along <paramref name="axis"/>.</summary>
        public static NDExpr Prod(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Prod, x, axis, keepdims);

        /// <summary>One-pass fused minimum of the expression along <paramref name="axis"/> (NaN-propagating).</summary>
        public static NDExpr Min(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Min, x, axis, keepdims);

        /// <summary>One-pass fused maximum of the expression along <paramref name="axis"/> (NaN-propagating).</summary>
        public static NDExpr Max(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Max, x, axis, keepdims);

        /// <summary>One-pass fused arithmetic mean of the expression along <paramref name="axis"/>.</summary>
        public static NDExpr Mean(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Mean, x, axis, keepdims);

        // --- presence / count / NaN-aware reductions (plan P2 M4) --------------------------------
        //
        // Any/All are their OWN kinds (bool result, logical OR/AND fold, False/True identity — the empty
        // input is False/True, not the "no identity" throw of max/min); the child is the nonzero-test
        // x != 0 (ComparisonNode.TruthTest: flagged, because over text NumPy reads the truth value where a
        // comparison with 0 has no loop), so the reduce just folds a bool stream.  CountNonzero/NanSum/NanProd are pure
        // COMPOSITIONS over the (M1/M2-exact) Sum/Prod, so they inherit flat+axis+bit-exactness for free:
        // a rewrite is the whole implementation, no new kernel or host path.

        /// <summary>
        /// One-pass fused <c>np.any</c>: <c>True</c> iff any element of the expression is truthy
        /// (nonzero). Result is <c>bool</c> and the identity is <c>False</c>, so <c>Any</c> of an EMPTY
        /// input is <c>False</c> — unlike <see cref="Max(NDExpr)"/>, which raises on a zero-size input.
        /// NaN is truthy (<c>nan != 0</c>), so <c>Any([nan])</c> is <c>True</c>, matching NumPy.
        /// </summary>
        public static NDExpr Any(NDExpr x) => new ReduceNode(NDExprReduceKind.Any, ComparisonNode.TruthTest(x));

        /// <summary>
        /// One-pass fused <c>np.all</c>: <c>True</c> iff every element of the expression is truthy
        /// (nonzero). Result is <c>bool</c> and the identity is <c>True</c>, so <c>All</c> of an EMPTY
        /// input is <c>True</c> (vacuous truth) — unlike <see cref="Min(NDExpr)"/>, which raises on a
        /// zero-size input.
        /// </summary>
        public static NDExpr All(NDExpr x) => new ReduceNode(NDExprReduceKind.All, ComparisonNode.TruthTest(x));

        /// <summary>
        /// One-pass fused <c>np.count_nonzero</c>: the int64 count of truthy (nonzero) elements. Composed
        /// as <c>Sum(x != 0)</c> — a sum over the bool nonzero-test — so the result is int64 (NumPy's
        /// <c>intp</c>) at every child dtype, and an empty input counts to 0.
        /// </summary>
        public static NDExpr CountNonzero(NDExpr x) => new ReduceNode(NDExprReduceKind.Sum, ComparisonNode.TruthTest(x));

        /// <summary>
        /// One-pass fused <c>np.nansum</c>: the sum with NaNs treated as 0. Composed as
        /// <c>Sum(Where(IsNaN(x), 0, x))</c>, so it is BIT-EXACT wherever the plain <see cref="Sum(NDExpr)"/>
        /// is (float32/float64/complex via the M1 pairwise divert). An integer/bool child never carries a
        /// NaN — <c>IsNaN</c> is all-false there and the <c>Where</c> passes the child through unchanged —
        /// so <c>NanSum(int)</c> is exactly <c>Sum(int)</c> (int64), matching NumPy. An empty / all-NaN
        /// input sums to 0. Over TEXT it is <c>np.nansum</c>'s own answer: NumPy's NaN replacement leaves a
        /// string array as it is (a string dtype is not inexact), so the result is <c>np.sum</c>'s — a
        /// StringDType concatenation, NumPy's <c>add.reduce</c> refusal for <c>S</c> / <c>U</c>.
        /// </summary>
        public static NDExpr NanSum(NDExpr x) => new ReduceNode(NDExprReduceKind.Sum, Where(IsNaN(x), Const(0), x), null, false, 0, nanFamily: true);

        /// <summary>
        /// One-pass fused <c>np.nanprod</c>: the product with NaNs treated as 1. Composed as
        /// <c>Prod(Where(IsNaN(x), 1, x))</c> — bit-exact wherever the plain <see cref="Prod(NDExpr)"/> is
        /// (float32/float64 via the M1 sequential divert), an identity pass-through for integer children,
        /// and 1 for an empty / all-NaN input, matching NumPy. Over TEXT it is <c>np.nanprod</c>'s answer,
        /// <c>np.prod</c>'s: NumPy's <c>multiply.reduce</c> refusal (no string loop multiplies two strings).
        /// </summary>
        public static NDExpr NanProd(NDExpr x) => new ReduceNode(NDExprReduceKind.Prod, Where(IsNaN(x), Const(1), x), null, false, 0, nanFamily: true);

        // --- range / NaN-aware min-max reductions (plan P2 M4-tail) -------------------------------
        //
        // Unlike NanSum/NanProd these are NOT tree rewrites: they are their OWN kinds whose child is the
        // RAW expression, because their semantics need machinery an NDExpr cannot carry.  Ptp is two
        // reductions (max - min) and cannot be spelled as one root reduce; NanMin/NanMax must be
        // TYPE-AWARE (a float child's NaNs are replaced with the ±inf sentinel, an int child's are not —
        // an NDExpr rewrite spelling `Where(IsNaN(x), +inf, x)` would promote every int child to float64,
        // which NumPy does not).  All three are ORDER-INDEPENDENT (min / max / their difference are the
        // same whatever the summation order), so the host materializes the child once and reduces it
        // through the already-NumPy-exact engine reduction (np.ptp / np.nanmin / np.nanmax) — bit-exact
        // by construction, needing no pairwise divert and carrying no MisalignedRegistry excuse (unlike
        // the summation kinds).  See the host divert in DefaultEngine.EvaluateReduce.

        /// <summary>
        /// One-pass fused <c>np.ptp</c>: the peak-to-peak range <c>max - min</c> of the expression. The
        /// result dtype is the child's, so integer/unsigned overflow WRAPS exactly as NumPy's does, and a
        /// NaN anywhere in the child propagates to the result. There is NO empty identity — a zero-size
        /// input raises, like <see cref="Max(NDExpr)"/>.
        /// </summary>
        public static NDExpr Ptp(NDExpr x) => new ReduceNode(NDExprReduceKind.Ptp, x);

        /// <summary>
        /// One-pass fused <c>np.nanmin</c>: the minimum of the expression with NaNs ignored. On a
        /// float/complex child NaNs are skipped (an ALL-NaN input yields NaN); on an integer/bool child —
        /// which carries no NaN — it is exactly the plain minimum, preserving the child dtype. A zero-size
        /// input raises (no identity), like <see cref="Min(NDExpr)"/>.
        /// </summary>
        public static NDExpr NanMin(NDExpr x) => new ReduceNode(NDExprReduceKind.NanMin, x);

        /// <summary>
        /// One-pass fused <c>np.nanmax</c>: the maximum of the expression with NaNs ignored — the
        /// <see cref="NanMin(NDExpr)"/> twin.
        /// </summary>
        public static NDExpr NanMax(NDExpr x) => new ReduceNode(NDExprReduceKind.NanMax, x);

        // --- index reductions (plan P2 M4c) -------------------------------------------------------
        //
        // ArgMax/ArgMin are the M4c kinds that land NOW (unlike NanMean/Std/Var/weighted Average, which
        // are summation-bound and wait on M3's streaming pairwise): they are ORDER-DETERMINISTIC over a
        // C-order buffer rather than value-order-independent, so they ride the SAME host-delegation the
        // M4-tail min/max kinds do — materialize the child once, then reduce it through the engine's
        // already-NumPy-exact np.argmax / np.argmin.  Two things set them apart from the value kinds:
        // the result dtype is int64 (an INDEX, not a child-typed value), and the answer depends on the
        // C-order tie/NaN rule (first maximum / first NaN wins) — which is bit-exact only because the
        // materialized child is the fresh C-contiguous buffer NumPy's own argmax would build.  Because
        // that index is deterministic, they carry NO MisalignedRegistry excuse.

        /// <summary>
        /// One-pass fused <c>np.argmax</c>: the <b>int64</b> index of the maximum element of the
        /// expression (flattened). Ties break to the FIRST occurrence and a NaN is treated as the
        /// largest value (so the first NaN's index wins), matching NumPy over the C-order materialized
        /// child. A zero-size input raises (no identity), like <see cref="Max(NDExpr)"/>.
        /// </summary>
        public static NDExpr ArgMax(NDExpr x) => new ReduceNode(NDExprReduceKind.ArgMax, x);

        /// <summary>
        /// One-pass fused <c>np.argmin</c>: the <b>int64</b> index of the minimum element of the
        /// expression (flattened) — the <see cref="ArgMax(NDExpr)"/> twin (first-tie / first-NaN wins).
        /// </summary>
        public static NDExpr ArgMin(NDExpr x) => new ReduceNode(NDExprReduceKind.ArgMin, x);

        // --- axis-aware forms of the M4 reductions (one pass along `axis`) ------------------------

        /// <summary>One-pass fused <c>np.any</c> along <paramref name="axis"/> (bool result; identity <c>False</c>).</summary>
        public static NDExpr Any(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Any, ComparisonNode.TruthTest(x), axis, keepdims);

        /// <summary>One-pass fused <c>np.all</c> along <paramref name="axis"/> (bool result; identity <c>True</c>).</summary>
        public static NDExpr All(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.All, ComparisonNode.TruthTest(x), axis, keepdims);

        /// <summary>One-pass fused <c>np.count_nonzero</c> along <paramref name="axis"/> (int64 count).</summary>
        public static NDExpr CountNonzero(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Sum, ComparisonNode.TruthTest(x), axis, keepdims);

        /// <summary>One-pass fused <c>np.nansum</c> along <paramref name="axis"/> (NaNs treated as 0).</summary>
        public static NDExpr NanSum(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Sum, Where(IsNaN(x), Const(0), x), axis, keepdims, 0, nanFamily: true);

        /// <summary>One-pass fused <c>np.nanprod</c> along <paramref name="axis"/> (NaNs treated as 1).</summary>
        public static NDExpr NanProd(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Prod, Where(IsNaN(x), Const(1), x), axis, keepdims, 0, nanFamily: true);

        /// <summary>One-pass fused <c>np.ptp</c> along <paramref name="axis"/> (max − min; dtype preserved, wrapping).</summary>
        public static NDExpr Ptp(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.Ptp, x, axis, keepdims);

        /// <summary>One-pass fused <c>np.nanmin</c> along <paramref name="axis"/> (NaNs ignored; all-NaN slice → NaN).</summary>
        public static NDExpr NanMin(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.NanMin, x, axis, keepdims);

        /// <summary>One-pass fused <c>np.nanmax</c> along <paramref name="axis"/> (NaNs ignored; all-NaN slice → NaN).</summary>
        public static NDExpr NanMax(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.NanMax, x, axis, keepdims);

        /// <summary>One-pass fused <c>np.argmax</c> along <paramref name="axis"/> (int64 indices; first-tie / first-NaN wins).</summary>
        public static NDExpr ArgMax(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.ArgMax, x, axis, keepdims);

        /// <summary>One-pass fused <c>np.argmin</c> along <paramref name="axis"/> (int64 indices; first-tie / first-NaN wins).</summary>
        public static NDExpr ArgMin(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.ArgMin, x, axis, keepdims);

        // --- mean / variance / std reductions (plan P2 M4c summation kinds) -----------------------
        //
        // These need the mean (or the count of non-NaN values) before their sum, so they read the reduced array twice: the
        // host evaluates the expression once and calls np.var / np.std / np.nanmean, NumPy's statements over it.
        // (The weighted np.average reduces over TWO expressions, its values and its weights: WeightedAverageNode below.)

        /// <summary>
        /// One-pass fused <c>np.nanmean</c>: the arithmetic mean with NaNs skipped. Result dtype follows
        /// <see cref="Mean(NDExpr)"/> (int/bool→float64, float16→float16, float32/float64 preserved,
        /// complex128 preserved); an ALL-NaN input yields NaN, and an integer/bool child (no NaN) is
        /// exactly <see cref="Mean(NDExpr)"/>.
        /// </summary>
        public static NDExpr NanMean(NDExpr x) => new ReduceNode(NDExprReduceKind.NanMean, x);

        /// <summary>One-pass fused <c>np.nanmean</c> along <paramref name="axis"/> (NaNs skipped per slab).</summary>
        public static NDExpr NanMean(NDExpr x, int axis, bool keepdims = false) => new ReduceNode(NDExprReduceKind.NanMean, x, axis, keepdims);

        /// <summary>
        /// One-pass fused <c>np.var</c>: the variance with <paramref name="ddof"/> delta degrees of
        /// freedom (<c>Σ(x−mean)² / (N−ddof)</c>; <c>ddof=0</c> is the population variance). Result dtype:
        /// int/bool→float64, float16→float16, float32/float64 preserved, and a complex128 child yields a
        /// <b>real</b> float64 variance. A NaN PROPAGATES; <c>ddof ≥ N</c> → <c>+inf</c>; empty → NaN.
        /// </summary>
        /// <param name="x">The expression to reduce.</param>
        /// <param name="ddof">Delta degrees of freedom; the divisor is <c>max(N − ddof, 0)</c>.</param>
        public static NDExpr Var(NDExpr x, int ddof = 0) => new ReduceNode(NDExprReduceKind.Var, x, ddof: ddof);

        /// <summary>One-pass fused <c>np.var</c> along <paramref name="axis"/> with <paramref name="ddof"/> delta degrees of freedom.</summary>
        public static NDExpr Var(NDExpr x, int axis, bool keepdims = false, int ddof = 0) => new ReduceNode(NDExprReduceKind.Var, x, axis, keepdims, ddof);

        /// <summary>
        /// One-pass fused <c>np.std</c>: the standard deviation <c>sqrt(var)</c> with <paramref name="ddof"/>
        /// delta degrees of freedom (the <see cref="Var(NDExpr,int)"/> twin — same dtypes, NaN-propagation
        /// and empty→NaN semantics, a real float64 for a complex128 child).
        /// </summary>
        /// <param name="x">The expression to reduce.</param>
        /// <param name="ddof">Delta degrees of freedom; the divisor is <c>max(N − ddof, 0)</c>.</param>
        public static NDExpr Std(NDExpr x, int ddof = 0) => new ReduceNode(NDExprReduceKind.Std, x, ddof: ddof);

        /// <summary>One-pass fused <c>np.std</c> along <paramref name="axis"/> with <paramref name="ddof"/> delta degrees of freedom.</summary>
        public static NDExpr Std(NDExpr x, int axis, bool keepdims = false, int ddof = 0) => new ReduceNode(NDExprReduceKind.Std, x, axis, keepdims, ddof);

        // --- weighted average (plan P2 M4c-average) -----------------------------------------------
        //
        // np.average(values, weights) = Σ(values·weights) / Σ(weights) — the FIRST reduction that
        // reduces over TWO operand trees, which the single-child ReduceNode cannot carry.  It is its
        // own node (WeightedAverageNode) rather than a factory rewrite because both sums must run at
        // ONE result dtype that neither child's natural dtype equals (NumPy forces the product AND both
        // sums to `result_dtype`, e.g. int·int → a float64 product, never the wrapping int64 one),
        // because the division of two reductions is not itself an elementwise node, and because the
        // weights' own SHAPE decides how they meet the values.  The host (DefaultEngine.EvaluateWeightedAverage)
        // streams both sums when the two trees have one shape, and otherwise runs the engine's np.average
        // over the two evaluated trees; both are bit-exact with NumPy.

        /// <summary>
        /// Fused <c>np.average(values, weights=weights)</c>: the weighted mean <c>Σ(values·weights) / Σ(weights)</c> over
        /// every element, without the product array NumPy allocates. Use it only for weights of the values' own shape:
        /// one weight per row or column needs the axis it stands along
        /// (<see cref="Average(NDExpr,NDExpr,int,bool)"/>), and any other shape raises NumPy's error instead of broadcasting.
        /// </summary>
        /// <param name="values">The value expression to average.</param>
        /// <param name="weights">The weight expression, of the values' shape.</param>
        /// <returns>The fused weighted-average node (root-only, like every reduction).</returns>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> or <paramref name="weights"/> is null.</exception>
        /// <remarks>
        /// <para>
        /// The result dtype is NumPy's, keyed on the VALUES: an integer or bool values tree gives
        /// <c>result_type(values, weights, float64)</c>, any other <c>result_type(values, weights)</c>. The product and both
        /// sums run at that dtype, so an integer average never wraps. A NaN in either tree gives NaN.
        /// </para>
        /// <para>
        /// Evaluating it raises <see cref="TypeError"/> <c>Axis must be specified when shapes of a and weights differ.</c>
        /// for weights of another shape (a scalar weight included), and <see cref="ZeroDivisionError"/> <c>Weights sum to
        /// zero, can't be normalized</c> for a zero total weight, an empty average included.
        /// </para>
        /// </remarks>
        public static NDExpr Average(NDExpr values, NDExpr weights) => new WeightedAverageNode(values, weights);

        /// <summary>
        /// Fused <c>np.average(values, axis, weights)</c>: the weighted mean along one axis. The weights are either of the
        /// values' shape or ONE-dimensional with the axis's length, and then stand along <paramref name="axis"/> — one weight
        /// per row for <c>axis: 0</c>, whichever axis that is. They never broadcast: a <c>(3, 1)</c> column of weights for a
        /// <c>(3, 4)</c> array is refused, as in NumPy.
        /// </summary>
        /// <param name="values">The value expression to average.</param>
        /// <param name="weights">The weight expression: of the values' shape, or one-dimensional with the length of
        /// <paramref name="axis"/>.</param>
        /// <param name="axis">The axis to reduce (negative counts from the end of the values' rank).</param>
        /// <param name="keepdims">When true, the reduced axis is kept as a size-1 dimension.</param>
        /// <returns>The fused weighted-average node reducing along <paramref name="axis"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> or <paramref name="weights"/> is null.</exception>
        /// <remarks>
        /// Same result dtype and NaN rule as <see cref="Average(NDExpr,NDExpr)"/>. Evaluating it raises
        /// <see cref="AxisError"/> for an axis outside the values' rank (<c>axis: axis 2 is out of bounds for array of
        /// dimension 2</c>), <see cref="ValueError"/> <c>Shape of weights must be consistent with shape of a along specified
        /// axis.</c> for weights of any other shape, and <see cref="ZeroDivisionError"/> when the weights of any slice sum to
        /// zero.
        /// </remarks>
        public static NDExpr Average(NDExpr values, NDExpr weights, int axis, bool keepdims = false)
            => new WeightedAverageNode(values, weights, axis, keepdims);

        // --- axis=None + keepdims flat forms (plan P2 M5) -----------------------------------------
        //
        // NumPy's reductions take keepdims with axis=None too: np.sum(a, keepdims=True) reduces the
        // whole array yet returns shape (1,)*a.ndim — the broadcast-friendly form behind idioms like
        // `a / a.sum(axis=None, keepdims=True)`. The flat factories above return a 0-d scalar
        // (keepdims=False); these are their keepdims twins. The bool is REQUIRED (no default) on
        // purpose: `Sum(x)` must stay unambiguously the 0-d form, so `Sum(x, keepdims: true)` — a
        // required argument — is the only way into the size-1-everywhere form (a defaulted overload
        // would collide with `Sum(x)`). The host reshapes the 0-d result to (1,)*childNdim, so the
        // VALUE is identical to the 0-d form and only the wrapper rank differs; a 0-d child stays 0-d
        // (np.sum(scalar, keepdims=True) is 0-d), matching NumPy. TUPLE axis is deliberately NOT
        // offered — every NumSharp reduction is single-axis (int?), so multi-axis is a library-wide
        // gap, not an evaluate-specific one (plan P2 M5, deferred).

        /// <summary>One-pass fused <c>np.sum(x, axis=None, keepdims=True)</c> — the whole-array sum kept as shape (1,…,1) for broadcasting back against the input.</summary>
        public static NDExpr Sum(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Sum, x, null, keepdims);

        /// <summary>One-pass fused <c>np.prod(x, axis=None, keepdims=True)</c> — the whole-array product kept as shape (1,…,1).</summary>
        public static NDExpr Prod(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Prod, x, null, keepdims);

        /// <summary>One-pass fused <c>np.min(x, axis=None, keepdims=True)</c> — the whole-array minimum kept as shape (1,…,1) (NaN-propagating).</summary>
        public static NDExpr Min(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Min, x, null, keepdims);

        /// <summary>One-pass fused <c>np.max(x, axis=None, keepdims=True)</c> — the whole-array maximum kept as shape (1,…,1) (NaN-propagating).</summary>
        public static NDExpr Max(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Max, x, null, keepdims);

        /// <summary>One-pass fused <c>np.mean(x, axis=None, keepdims=True)</c> — the whole-array mean kept as shape (1,…,1).</summary>
        public static NDExpr Mean(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Mean, x, null, keepdims);

        /// <summary>One-pass fused <c>np.any(x, axis=None, keepdims=True)</c> — the whole-array presence test kept as shape (1,…,1) (bool).</summary>
        public static NDExpr Any(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Any, ComparisonNode.TruthTest(x), null, keepdims);

        /// <summary>One-pass fused <c>np.all(x, axis=None, keepdims=True)</c> — the whole-array universal test kept as shape (1,…,1) (bool).</summary>
        public static NDExpr All(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.All, ComparisonNode.TruthTest(x), null, keepdims);

        /// <summary>One-pass fused <c>np.count_nonzero(x, axis=None, keepdims=True)</c> — the whole-array nonzero count kept as shape (1,…,1) (int64).</summary>
        public static NDExpr CountNonzero(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Sum, ComparisonNode.TruthTest(x), null, keepdims);

        /// <summary>One-pass fused <c>np.nansum(x, axis=None, keepdims=True)</c> — the whole-array NaN-skipping sum kept as shape (1,…,1).</summary>
        public static NDExpr NanSum(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Sum, Where(IsNaN(x), Const(0), x), null, keepdims, 0, nanFamily: true);

        /// <summary>One-pass fused <c>np.nanprod(x, axis=None, keepdims=True)</c> — the whole-array NaN-skipping product kept as shape (1,…,1).</summary>
        public static NDExpr NanProd(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Prod, Where(IsNaN(x), Const(1), x), null, keepdims, 0, nanFamily: true);

        /// <summary>One-pass fused <c>np.ptp(x, axis=None, keepdims=True)</c> — the whole-array peak-to-peak range kept as shape (1,…,1) (dtype preserved, wrapping).</summary>
        public static NDExpr Ptp(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.Ptp, x, null, keepdims);

        /// <summary>One-pass fused <c>np.nanmin(x, axis=None, keepdims=True)</c> — the whole-array NaN-skipping minimum kept as shape (1,…,1).</summary>
        public static NDExpr NanMin(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.NanMin, x, null, keepdims);

        /// <summary>One-pass fused <c>np.nanmax(x, axis=None, keepdims=True)</c> — the whole-array NaN-skipping maximum kept as shape (1,…,1).</summary>
        public static NDExpr NanMax(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.NanMax, x, null, keepdims);

        /// <summary>One-pass fused <c>np.argmax(x, axis=None, keepdims=True)</c> — the flat int64 index of the maximum kept as shape (1,…,1) (first-tie / first-NaN wins).</summary>
        public static NDExpr ArgMax(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.ArgMax, x, null, keepdims);

        /// <summary>One-pass fused <c>np.argmin(x, axis=None, keepdims=True)</c> — the flat int64 index of the minimum kept as shape (1,…,1) (first-tie / first-NaN wins).</summary>
        public static NDExpr ArgMin(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.ArgMin, x, null, keepdims);

        /// <summary>One-pass fused <c>np.nanmean(x, axis=None, keepdims=True)</c> — the whole-array NaN-skipping mean kept as shape (1,…,1).</summary>
        public static NDExpr NanMean(NDExpr x, bool keepdims) => new ReduceNode(NDExprReduceKind.NanMean, x, null, keepdims);

        /// <summary>One-pass fused <c>np.var(x, axis=None, keepdims=True, ddof=ddof)</c> — the whole-array variance kept as shape (1,…,1) (real float64 for a complex child).</summary>
        /// <param name="x">The expression to reduce.</param>
        /// <param name="keepdims">Kept for API shape; a flat variance kept as size-1 everywhere.</param>
        /// <param name="ddof">Delta degrees of freedom; the divisor is <c>max(N − ddof, 0)</c>.</param>
        public static NDExpr Var(NDExpr x, bool keepdims, int ddof = 0) => new ReduceNode(NDExprReduceKind.Var, x, null, keepdims, ddof);

        /// <summary>One-pass fused <c>np.std(x, axis=None, keepdims=True, ddof=ddof)</c> — the whole-array standard deviation kept as shape (1,…,1).</summary>
        /// <param name="x">The expression to reduce.</param>
        /// <param name="keepdims">Kept for API shape; a flat std kept as size-1 everywhere.</param>
        /// <param name="ddof">Delta degrees of freedom; the divisor is <c>max(N − ddof, 0)</c>.</param>
        public static NDExpr Std(NDExpr x, bool keepdims, int ddof = 0) => new ReduceNode(NDExprReduceKind.Std, x, null, keepdims, ddof);

        /// <summary>Fused <c>np.average(values, weights=weights, keepdims=True)</c> — the whole-array weighted mean kept as
        /// shape (1,…,1), so it broadcasts back against the values; the weights need the values' shape, as in
        /// <see cref="Average(NDExpr,NDExpr)"/>.</summary>
        /// <param name="values">The value expression to average.</param>
        /// <param name="weights">The weight expression, of the values' shape.</param>
        /// <param name="keepdims">True keeps every axis as size 1; false is the 0-d form.</param>
        /// <returns>The fused weighted-average node reducing the whole array, result kept as shape (1,…,1).</returns>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> or <paramref name="weights"/> is null.</exception>
        public static NDExpr Average(NDExpr values, NDExpr weights, bool keepdims)
            => new WeightedAverageNode(values, weights, null, keepdims);

        // ===================================================================
        // Binding
        // ===================================================================

        /// <summary>
        /// Rewrite array leaves into positional inputs, collecting the distinct
        /// arrays into <paramref name="ctx"/>. Returns the same instance when
        /// the subtree contains no array leaf.
        /// </summary>
        internal abstract NDExpr BindArrays(NDExprBindContext ctx);

        /// <summary>True if any node in the subtree is a <see cref="ReduceNode"/>.</summary>
        internal abstract bool ContainsReduce { get; }

        /// <summary>
        /// The first embedded <see cref="NDArray"/> leaf in evaluation order, or null for a tree
        /// built over positional inputs / constants. np.evaluate dispatches on its engine.
        /// </summary>
        internal virtual NDArray FirstArray() => null;
    }

    public sealed partial class InputNode
    {
        /// <summary>
        /// A positional leaf is already bound, so binding keeps it — unless a pass over a bound tree supplied
        /// <see cref="NDExprBindContext.InputRewrite"/>, which may renumber it (the fmax / fmin staging evaluates a child
        /// subtree over just the operands it reads).
        /// </summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This leaf, or the rewrite's replacement.</returns>
        internal override NDExpr BindArrays(NDExprBindContext ctx) => ctx.InputRewrite?.Invoke(this) ?? this;
        internal override bool ContainsReduce => false;
    }

    public sealed partial class ConstNode
    {
        internal override NDExpr BindArrays(NDExprBindContext ctx) => this;
        internal override bool ContainsReduce => false;
    }

    public sealed partial class BinaryNode
    {
        /// <summary>
        /// Binds both children, then rebuilds this node over them (this node itself when neither changed). A pass over a
        /// bound tree may replace the whole node through <see cref="NDExprBindContext.BinaryRewrite"/>, which sees the
        /// children already rewritten — the fmax / fmin staging turns a float fmax / fmin into a stage-result leaf there.
        /// </summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>The bound node: this node, a rebuilt one, or the rewrite's replacement.</returns>
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            // A staging pass may replace this node once its children are rewritten (null in ordinary binding).
            if (ctx.BinaryRewrite?.Invoke(this, l, r) is { } replaced)
                return replaced;
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new BinaryNode(_op, l, r);
        }

        internal override bool ContainsReduce => _left.ContainsReduce || _right.ContainsReduce;
        internal override NDArray FirstArray() => _left.FirstArray() ?? _right.FirstArray();
    }

    public sealed partial class UnaryNode
    {
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var c = _child.BindArrays(ctx);
            return ReferenceEquals(c, _child) ? this : new UnaryNode(_op, c);
        }

        internal override bool ContainsReduce => _child.ContainsReduce;
        internal override NDArray FirstArray() => _child.FirstArray();
    }

    public sealed partial class CastNode
    {
        /// <summary>
        ///     Binds the child, rebuilding this node over it (this node itself when it did not change); the rebuilt node keeps
        ///     a text target's descriptor. A cast TO text has no kernel — only the text plan runs it, as NumPy's
        ///     <c>astype</c> stage — so binding one marks the tree as holding a stage-only node, which sends a tree over numbers
        ///     alone (<c>Cast(age, "U5")</c>) to the text plan too.
        /// </summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node, or a copy over the bound child.</returns>
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            if (_textTarget is not null)
                ctx.HoldsStageOnlyNode = true;
            var c = _child.BindArrays(ctx);
            if (ReferenceEquals(c, _child))
                return this;
            return _textTarget is not null ? new CastNode(c, _textTarget) : new CastNode(c, _target);
        }

        internal override bool ContainsReduce => _child.ContainsReduce;
        internal override NDArray FirstArray() => _child.FirstArray();
    }

    public sealed partial class RoundNode
    {
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var c = _child.BindArrays(ctx);
            return ReferenceEquals(c, _child) ? this : new RoundNode(c, _decimals);
        }

        internal override bool ContainsReduce => _child.ContainsReduce;
        internal override NDArray FirstArray() => _child.FirstArray();
    }

    public sealed partial class ComparisonNode
    {
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            // The rebuilt node keeps the truth-test flag (dropping it would let a factory's Any / All / CountNonzero of
            // text lower as a plain comparison).
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new ComparisonNode(_op, l, r, _truthTest);
        }

        internal override bool ContainsReduce => _left.ContainsReduce || _right.ContainsReduce;
        internal override NDArray FirstArray() => _left.FirstArray() ?? _right.FirstArray();
    }

    public sealed partial class MinMaxNode
    {
        /// <summary>
        /// Binds the array leaves below this node, rebuilding the node only when a child changed; the rebuilt node keeps
        /// the min/max kind and the clip-half flag (dropping the flag would turn a complex clip into np.maximum's selection).
        /// </summary>
        /// <param name="ctx">The binding context that deduplicates array operands.</param>
        /// <returns>This node, or a copy over the bound children.</returns>
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new MinMaxNode(_isMin, l, r, _clipSelection);
        }

        internal override bool ContainsReduce => _left.ContainsReduce || _right.ContainsReduce;
        internal override NDArray FirstArray() => _left.FirstArray() ?? _right.FirstArray();
    }

    public sealed partial class WhereNode
    {
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var c = _cond.BindArrays(ctx);
            var a = _a.BindArrays(ctx);
            var b = _b.BindArrays(ctx);
            return ReferenceEquals(c, _cond) && ReferenceEquals(a, _a) && ReferenceEquals(b, _b)
                ? this
                : new WhereNode(c, a, b);
        }

        internal override bool ContainsReduce => _cond.ContainsReduce || _a.ContainsReduce || _b.ContainsReduce;
        internal override NDArray FirstArray() => _cond.FirstArray() ?? _a.FirstArray() ?? _b.FirstArray();
    }

    public sealed partial class LogicalNode
    {
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var l = _left.BindArrays(ctx);
            var r = _right.BindArrays(ctx);
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new LogicalNode(_op, l, r);
        }

        internal override bool ContainsReduce => _left.ContainsReduce || _right.ContainsReduce;
        internal override NDArray FirstArray() => _left.FirstArray() ?? _right.FirstArray();
    }

    public sealed partial class CallNode
    {
        /// <summary>Clone with new args — reuses the registered slot/method, no re-registration.</summary>
        private CallNode(CallNode source, NDExpr[] args)
        {
            _kind = source._kind;
            _method = source._method;
            _delegateType = source._delegateType;
            _slotId = source._slotId;
            _args = args;
            _paramCodes = source._paramCodes;
            _returnCode = source._returnCode;
            _signatureId = source._signatureId;
        }

        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            ctx.HoldsCall = true;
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

            return rebound is null ? this : new CallNode(this, rebound);
        }

        internal override bool ContainsReduce
        {
            get
            {
                foreach (var a in _args)
                    if (a.ContainsReduce)
                        return true;
                return false;
            }
        }

        internal override NDArray FirstArray()
        {
            foreach (var a in _args)
            {
                var arr = a.FirstArray();
                if (arr is not null)
                    return arr;
            }
            return null;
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

        public ArrayNode(NDArray array)
            => _array = array ?? throw new ArgumentNullException(nameof(array));

        internal NDArray Array => _array;

        public override bool SupportsSimd => true;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "ArrayNode must be bound before compilation — evaluate the tree via np.evaluate, " +
                "or rewrite array leaves to NDExpr.Input(i) and pass the arrays to the iterator.");

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "ArrayNode must be bound before compilation — evaluate the tree via np.evaluate.");

        public override void AppendSignature(StringBuilder sb)
            => sb.Append("Arr[unbound]");

        internal override NDExprTypeInfo InferType(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
            => throw new InvalidOperationException(
                "ArrayNode must be bound before typing — evaluate the tree via np.evaluate.");

        internal override NDExpr BindArrays(NDExprBindContext ctx)
            => new InputNode(ctx.IndexOf(_array));

        internal override bool ContainsReduce => false;
        internal override NDArray FirstArray() => _array;
    }

    // =========================================================================
    // Node: ReduceNode — root-only reduction over an elementwise tree.
    //
    // The node is np.<function>(t, axis, keepdims=...) over the array t NumPy's sequence holds for its child. The host
    // (DefaultEngine.Evaluate.Reduce.cs) streams t through the function's own schedule when the operands allow, and
    // otherwise runs the engine's function over it, so a reduction has NumPy's bits, dtype and layout on either route.
    //
    // dtype rules (NumPy 2.4.2, probed):
    //   sum/prod: bool/int→int64, uint→uint64, floats preserved
    //   min/max:  input dtype preserved
    //   mean:     bool/int→float64, floats preserved
    // =========================================================================

    public sealed partial class ReduceNode : NDExpr
    {
        private readonly NDExprReduceKind _kind;
        private readonly NDExpr _child;
        private readonly int? _axis;       // null = flat (reduce-all); else reduce this axis
        private readonly bool _keepdims;
        private readonly int _ddof;        // Var/Std delta degrees of freedom (divisor N-ddof); 0 for every other kind

        /// <summary>
        ///     Set by the <c>NanSum</c> / <c>NanProd</c> factories, whose child is their NaN replacement
        ///     <c>Where(IsNaN(x), fill, x)</c>: the node IS <c>np.nansum</c> / <c>np.nanprod</c> of <c>x</c>. Over numbers the
        ///     replacement is exactly NumPy's, so the streamed kernels run it as it stands and the function is called on
        ///     <c>x</c> (<see cref="StatementOperand"/>); over TEXT NumPy's <c>_replace_nan</c> returns the
        ///     array unchanged (a string dtype is not inexact) and the call is <c>np.sum</c> / <c>np.prod</c> of <c>x</c>, which
        ///     the text lowering reads the flag for — a user's own <c>Sum(Where(IsNaN(x), 0, x))</c> runs its statements
        ///     (<c>np.where</c> of a Python int beside StringDType raises). Part of the node identity.
        /// </summary>
        private readonly bool _nanFamily;

        public ReduceNode(NDExprReduceKind kind, NDExpr child, int? axis = null, bool keepdims = false, int ddof = 0)
            : this(kind, child, axis, keepdims, ddof, nanFamily: false)
        {
        }

        /// <summary>
        ///     Constructs a reduction, optionally marked as the NaN-skipping factories' (<see cref="_nanFamily"/>).
        /// </summary>
        /// <param name="kind">The reduction.</param>
        /// <param name="child">The reduced expression.</param>
        /// <param name="axis">The axis, or null for a flat reduction.</param>
        /// <param name="keepdims">Whether the reduced axes stay as length 1.</param>
        /// <param name="ddof">Var / Std's delta degrees of freedom.</param>
        /// <param name="nanFamily">True for <c>NanSum</c> / <c>NanProd</c>: <paramref name="child"/> is their NaN replacement
        ///     of one <c>x</c>.</param>
        /// <exception cref="ArgumentNullException"><paramref name="child"/> is null.</exception>
        internal ReduceNode(NDExprReduceKind kind, NDExpr child, int? axis, bool keepdims, int ddof, bool nanFamily)
        {
            _kind = kind;
            _child = child ?? throw new ArgumentNullException(nameof(child));
            _axis = axis;
            _keepdims = keepdims;
            _ddof = ddof;
            _nanFamily = nanFamily;
        }

        internal NDExprReduceKind Kind => _kind;
        internal NDExpr Child => _child;

        /// <summary>
        ///     Whether this is the <c>CountNonzero</c> factories' node, <c>Sum</c> of their truth test: NumPy's function is
        ///     <c>np.count_nonzero(x)</c>, not <c>np.sum(x != 0)</c>. A user's own <c>Sum(NotEqual(x, 0))</c> is the latter.
        /// </summary>
        internal bool IsCountNonzero => _kind == NDExprReduceKind.Sum && _child is ComparisonNode { IsTruthTest: true };

        /// <summary>
        ///     The expression NumPy's function is called on. It is the child, except for the factories that spell their
        ///     function as a rewrite for the streamed kernels: <c>Any</c> / <c>All</c> / <c>CountNonzero</c> (a truth test of
        ///     <c>x</c>) and <c>NanSum</c> / <c>NanProd</c> (a replacement of <c>x</c>'s NaNs) are <c>np.any(x)</c>,
        ///     <c>np.nansum(x)</c>, ... — the function reads <c>x</c> itself, so a plain array needs no temporary at all.
        /// </summary>
        internal NDExpr StatementOperand
        {
            get
            {
                if (_child is ComparisonNode { IsTruthTest: true } test
                    && _kind is NDExprReduceKind.Any or NDExprReduceKind.All or NDExprReduceKind.Sum)
                    return test.NonzeroTestOperand;
                return TryGetNanReplacement(out var x, out _) ? x : _child;
            }
        }

        internal int? Axis => _axis;
        internal bool Keepdims => _keepdims;

        /// <summary>Var/Std delta degrees of freedom — the divisor is <c>max(N − Ddof, 0)</c>. 0 for all other kinds.</summary>
        internal int Ddof => _ddof;

        /// <summary>Whether this is the <c>NanSum</c> / <c>NanProd</c> factories' node (see <see cref="_nanFamily"/>).</summary>
        internal bool IsNanFamily => _nanFamily;

        /// <summary>
        ///     The factories' NaN replacement of this node's child, <c>Where(IsNaN(x), fill, x)</c>, taken apart: the replaced
        ///     operand <c>x</c> (the where's else branch, the same expression the IsNaN tests) and the fill literal.
        /// </summary>
        /// <param name="x">Receives the replaced operand.</param>
        /// <param name="fill">Receives the fill (0 for NanSum, 1 for NanProd).</param>
        /// <returns>True for a NaN-family node whose child has the factories' shape; false otherwise (the general lowering
        ///     then applies, which is only reachable through a hand-built node).</returns>
        internal bool TryGetNanReplacement(out NDExpr x, out NDExpr fill)
        {
            if (_nanFamily && _child is WhereNode { Condition: UnaryNode { Op: UnaryOp.IsNan } } where)
            {
                x = where.Else;
                fill = where.Then;
                return true;
            }

            x = fill = null;
            return false;
        }

        public override bool SupportsSimd => false;

        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                $"Reduction nodes are driven by np.evaluate as the tree root — " +
                $"{_kind} cannot be emitted as an elementwise value.");

        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "Reduction nodes have no vector path — they are driven by np.evaluate.");

        public override void AppendSignature(StringBuilder sb)
        {
            // ddof is folded into the legacy string cache key so two Var/Std trees that differ only in
            // ddof never share a compiled program (the structural cache guards this too — see
            // NDExpr.Structure.cs — but the string key must be independent as well).
            sb.Append("Reduce").Append(_kind);
            if (_ddof != 0) sb.Append("_dd").Append(_ddof);
            sb.Append('(');
            _child.AppendSignature(sb);
            sb.Append(')');
        }

        /// <summary>Binds the child, rebuilding this node over it (keeping the NaN-family mark, part of its identity).</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node, or a copy over the bound child.</returns>
        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            var c = _child.BindArrays(ctx);
            return ReferenceEquals(c, _child) ? this : new ReduceNode(_kind, c, _axis, _keepdims, _ddof, _nanFamily);
        }

        internal override bool ContainsReduce => true;
        internal override NDArray FirstArray() => _child.FirstArray();

        internal override NDExprTypeInfo InferType(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var ct = _child.InferType(inputTypes, nodeTypes);
            var childType = ResolveChild(_child, ct, ct.IsWeak ? ct.DefaultCode : ct.Code, nodeTypes);

            var result = ResolveReduceResultType(_kind, childType);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }

        internal static NPTypeCode ResolveReduceResultType(NDExprReduceKind kind, NPTypeCode child)
        {
            switch (kind)
            {
                case NDExprReduceKind.Sum:
                case NDExprReduceKind.Prod:
                    return child switch
                    {
                        NPTypeCode.Boolean or NPTypeCode.SByte or NPTypeCode.Int16 or
                        NPTypeCode.Int32 or NPTypeCode.Int64 => NPTypeCode.Int64,
                        NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.Char or
                        NPTypeCode.UInt32 or NPTypeCode.UInt64 => NPTypeCode.UInt64,
                        _ => child, // floats / Decimal / Complex preserved
                    };

                case NDExprReduceKind.Min:
                case NDExprReduceKind.Max:
                    // dtype preserved; complex compares lexicographically on (real, imag) with the
                    // first NaN sticking — np.min([3-4j, 0, nan]) is (nan+0j) — and is delegated to the
                    // engine's np.max / np.min (DefaultEngine.Evaluate.Reduce.cs), which picks that
                    // first NaN and the earlier of a tie in NumPy's visiting order (parity QA-21).
                    return child;

                case NDExprReduceKind.Ptp:
                case NDExprReduceKind.NanMin:
                case NDExprReduceKind.NanMax:
                    // dtype preserved (np.ptp is amax-amin at the input dtype; np.nanmin/nanmax skip
                    // NaN without changing width) — the host delegates to those engine reductions over
                    // the materialized child, so the result dtype IS the child dtype.
                    return child;

                case NDExprReduceKind.ArgMax:
                case NDExprReduceKind.ArgMin:
                    // an INDEX, not a value — always int64 (NumPy's intp), regardless of the child dtype.
                    // Host-delegated to np.argmax / np.argmin over the materialized child.
                    return NPTypeCode.Int64;

                case NDExprReduceKind.Mean:
                case NDExprReduceKind.NanMean:
                    // nanmean shares mean's dtype tier: the float widths are preserved (float16 via a
                    // float32 intermediate), complex128 stays complex (its mean is complex), and every
                    // integer/bool/char widens to float64.
                    return child switch
                    {
                        NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or
                        NPTypeCode.Decimal or NPTypeCode.Complex => child,
                        _ => NPTypeCode.Double,
                    };

                case NDExprReduceKind.Var:
                case NDExprReduceKind.Std:
                    // var/std preserve the float widths (float16 computed in float32), but — like NumPy —
                    // a complex128 child yields a REAL float64 result (the variance of complex data is the
                    // mean squared |deviation|). Integer/bool/char widen to float64.
                    return child switch
                    {
                        NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Decimal => child,
                        _ => NPTypeCode.Double, // Complex → real float64; int/bool/char → float64
                    };

                case NDExprReduceKind.Any:
                case NDExprReduceKind.All:
                    // logical_or / logical_and always produce bool — the child is the bool nonzero-test
                    // (NotEqual(x, 0)), so `child` is already Boolean here, but be explicit.
                    return NPTypeCode.Boolean;

                default:
                    throw new NotSupportedException($"Unknown reduce kind {kind}.");
            }
        }

    }

    // =========================================================================
    // Node: WeightedAverageNode — root-only weighted average over TWO trees
    // (plan P2 M4c-average). np.average(values, weights) = Σ(values·weights) / Σ(weights).
    //
    // Unlike every other reduction it reduces over TWO operand trees, which the single-child
    // ReduceNode cannot carry — so it is its own root node, host-computed. NumPy's np.average is a
    // function with rules about its operands, not a formula over their broadcast: weights of another
    // shape than the values' must be the reduced axis's, and stand along it. So the host needs each
    // tree's OWN shape (NDExprProgram.AvgValues / AvgWeights). Trees of one shape stream NumPy's two
    // sums, both at the ONE result dtype (an int·int product is a float64 product, never a wrapping
    // int64 one); every other pair is evaluated into the arrays NumPy's sequence holds and handed to
    // the engine's np.average. See DefaultEngine.EvaluateWeightedAverage.
    //
    // dtype rule (NumPy _average, probed 2.4.2 — keyed on the VALUES dtype, NOT the combined type):
    //   values integer/bool → result_type(values, weights, float64)   (int average is ≥ float64)
    //   else                → result_type(values, weights)             (f2/f2 → f2)
    // =========================================================================

    /// <summary>
    /// A root-only fused weighted average <c>Σ(values·weights) / Σ(weights)</c> over two elementwise
    /// sub-trees (<see cref="NDExpr.Average(NDExpr,NDExpr)"/>), with <c>np.average</c>'s own rules for weights of another
    /// shape. Like <see cref="ReduceNode"/> it is host-driven (no elementwise emit) and must be the root of the expression.
    /// </summary>
    public sealed partial class WeightedAverageNode : NDExpr
    {
        private readonly NDExpr _values;
        private readonly NDExpr _weights;
        private readonly int? _axis;       // null = flat (reduce-all); else reduce this axis
        private readonly bool _keepdims;

        /// <summary>Build a weighted-average node over <paramref name="values"/> and <paramref name="weights"/>.</summary>
        /// <param name="values">The value expression (numerator's left factor).</param>
        /// <param name="weights">The weight expression (numerator's right factor and the denominator).</param>
        /// <param name="axis">The reduction axis, or null for a flat (reduce-all) average.</param>
        /// <param name="keepdims">When true, the reduced axis (or every axis, for a flat average) is kept as size 1.</param>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> or <paramref name="weights"/> is null.</exception>
        public WeightedAverageNode(NDExpr values, NDExpr weights, int? axis = null, bool keepdims = false)
        {
            _values = values ?? throw new ArgumentNullException(nameof(values));
            _weights = weights ?? throw new ArgumentNullException(nameof(weights));
            _axis = axis;
            _keepdims = keepdims;
        }

        /// <summary>The value sub-tree.</summary>
        internal NDExpr Values => _values;

        /// <summary>The weight sub-tree.</summary>
        internal NDExpr Weights => _weights;

        /// <summary>The reduction axis, or null for a flat average.</summary>
        internal int? Axis => _axis;

        /// <summary>True when the reduced axis is kept as a size-1 dimension.</summary>
        internal bool Keepdims => _keepdims;

        /// <summary>Never SIMD — a reduction has no elementwise vector body; the host drives it.</summary>
        public override bool SupportsSimd => false;

        /// <summary>A weighted average is host-driven as the tree root; it emits no elementwise scalar value.</summary>
        /// <param name="il">Unused.</param>
        /// <param name="ctx">Unused.</param>
        /// <exception cref="InvalidOperationException">Always — the node is driven by np.evaluate, never emitted.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "np.average is driven by np.evaluate as the tree root — it cannot be emitted as an elementwise value.");

        /// <summary>A weighted average has no vector path — it is driven by np.evaluate.</summary>
        /// <param name="il">Unused.</param>
        /// <param name="ctx">Unused.</param>
        /// <exception cref="InvalidOperationException">Always.</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
            => throw new InvalidOperationException(
                "Weighted-average nodes have no vector path — they are driven by np.evaluate.");

        /// <summary>Fold the node's identity into a structural signature (axis / keepdims + both children).</summary>
        /// <param name="sb">The signature builder.</param>
        public override void AppendSignature(StringBuilder sb)
        {
            // Axis / keepdims are read by the host per evaluation (flat vs axis path, output shape), so
            // they are part of the identity even though the two child kernels are axis-independent.
            sb.Append("WAvg");
            if (_axis is int ax) sb.Append("_ax").Append(ax);
            if (_keepdims) sb.Append("_kd");
            sb.Append('(');
            _values.AppendSignature(sb);
            sb.Append(',');
            _weights.AppendSignature(sb);
            sb.Append(')');
        }

        internal override NDExpr BindArrays(NDExprBindContext ctx)
        {
            // Values FIRST, then weights — the order the structural hash numbers the arrays in, and the order NumPy
            // evaluates them in; changing it desynchronizes operand indices.
            var v = _values.BindArrays(ctx);
            var w = _weights.BindArrays(ctx);
            return ReferenceEquals(v, _values) && ReferenceEquals(w, _weights)
                ? this
                : new WeightedAverageNode(v, w, _axis, _keepdims);
        }

        internal override bool ContainsReduce => true;

        // np.evaluate dispatches on the first embedded array's engine; either child may hold it.
        internal override NDArray FirstArray() => _values.FirstArray() ?? _weights.FirstArray();

        internal override NDExprTypeInfo InferType(
            NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            // Resolve each child to a strong dtype (a pure-constant child adopts its NEP50 default), the dtype
            // np.asanyarray gives NumPy's operand — so the result dtype computed here is the one np.average finds.
            var vt = _values.InferType(inputTypes, nodeTypes);
            var vType = ResolveChild(_values, vt, vt.IsWeak ? vt.DefaultCode : vt.Code, nodeTypes);
            var wt = _weights.InferType(inputTypes, nodeTypes);
            var wType = ResolveChild(_weights, wt, wt.IsWeak ? wt.DefaultCode : wt.Code, nodeTypes);

            var result = ResolveAverageResultType(vType, wType);
            nodeTypes[this] = result;
            return NDExprTypeInfo.Strong(result);
        }

        /// <summary>
        /// NumPy's <c>np.average</c> result dtype (probed 2.4.2), keyed on the VALUES dtype: an
        /// integer/bool values tree lifts the pair to <c>result_type(values, weights, float64)</c> (so an
        /// integer average is always at least float64 and the product never wraps), otherwise the plain
        /// <c>result_type(values, weights)</c> (float16 when both are float16). Always a float, complex or
        /// decimal dtype.
        /// </summary>
        /// <param name="values">The values sub-tree's resolved dtype.</param>
        /// <param name="weights">The weights sub-tree's resolved dtype.</param>
        /// <returns>The weighted average's result dtype.</returns>
        internal static NPTypeCode ResolveAverageResultType(NPTypeCode values, NPTypeCode weights)
        {
            var common = NDExprTypeRules.PromoteStrong(values, weights);
            bool valuesIntBool = values == NPTypeCode.Boolean || NDExprTypeRules.IsIntegerKind(values);
            return valuesIntBool ? NDExprTypeRules.PromoteStrong(common, NPTypeCode.Double) : common;
        }
    }
}
