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
}
