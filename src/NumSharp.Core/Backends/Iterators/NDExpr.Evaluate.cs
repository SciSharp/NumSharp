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
//     cast at the head of an expression lights up the whole operator set
//     (NDExpr.Operators.cs).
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

        /// <summary><c>np.nanvar</c>: <see cref="Var"/> of the elements that are not NaN; NaN where <c>ddof</c> leaves none.</summary>
        NanVar,

        /// <summary><c>np.nanstd</c>: the square root of <see cref="NanVar"/>.</summary>
        NanStd,

        /// <summary><c>np.nanargmax</c>: the index of the largest element that is not NaN, an int64. A row of nothing but NaN
        /// raises.</summary>
        NanArgMax,

        /// <summary><c>np.nanargmin</c>: the index of the smallest element that is not NaN (the <see cref="NanArgMax"/>
        /// twin).</summary>
        NanArgMin,

        /// <summary><c>np.median</c>: float64 for integers and bool, the child's dtype otherwise. A NaN is the answer of its row, NaN
        /// that of an empty one. The child is evaluated into an array first, which is partitioned.</summary>
        Median,

        /// <summary><c>np.nanmedian</c>: <see cref="Median"/> of the elements that are not NaN.</summary>
        NanMedian,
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
        /// Whether the pass leaves the tree an expression of its own (false in ordinary binding): the arrays and the objects it
        /// calls stay in it instead of becoming numbered inputs, and only the other hooks change something.
        /// </summary>
        public bool KeepsLeaves;

        /// <summary>Resolve an existing scan input when binding a reverse rule, without adding a new operand.</summary>
        public Func<NDExpr, NDExpr> ScanLeaf;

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
        /// Asked for every leaf, whatever kind it is (null in ordinary binding): a non-null answer takes its place, and null leaves
        /// it to the pass. A scan takes its body apart with it (NDExpr.Recurrences.cs): arrays become numbered inputs there, and
        /// numbers stay.
        /// </summary>
        public Func<NDExpr, NDExpr> LeafRewrite;

        /// <summary>
        /// The numbers of the leaves of a positional tree whose inputs are not simply its operand list, by the walk that
        /// collected them (null in ordinary binding): positional leaves and C# strings then become inputs of that numbering.
        /// </summary>
        public NDExprOperandScratch Numbering;

        /// <summary>
        /// The numbers of the tree's literals, by the walk that collected them, for the one pass that binds an expression to be
        /// evaluated; null in every other, which leaves a literal as it is: numbered already, or a constant of a raw kernel.
        /// </summary>
        public NDExprOperandScratch LiteralNumbers;

        /// <summary>
        /// Asked before a node is entered (null in ordinary binding): a non-null answer takes its place, and what it reads is
        /// not visited for its sake. The division of a large tree (NDExpr.Blocks.cs) puts the value another part computes there.
        /// </summary>
        public Func<NDExpr, NDExpr> NodeInstead;

        /// <summary>
        /// Asked for every operand of an elementwise node (null in ordinary binding) with the node as it was, the operand's position
        /// and the operand as the pass made it; the answer is what the node reads there. Unlike a rewrite of the operand itself it
        /// can give two readers two things: the plan of a tree's parts writes out the conversions that only one of them makes
        /// (NDExpr.Routes.cs). Null leaves the operand out, which only a bound of np.clip can be.
        /// </summary>
        public Func<NDExpr, int, NDExpr, NDExpr> OperandRewrite;

        /// <summary>Binds one operand of a node.</summary>
        /// <param name="reader">The node.</param>
        /// <param name="index">The operand's position in it.</param>
        /// <param name="operand">The operand, or null for one the node does without.</param>
        /// <returns>What the bound node reads there; null for null, and for one that <see cref="OperandRewrite"/> leaves
        /// out.</returns>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal NDExpr Operand(NDExpr reader, int index, NDExpr operand)
        {
            var bound = operand?.BindArrays(this);
            return bound is null || OperandRewrite is null ? bound : OperandRewrite(reader, index, bound);
        }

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

        /// <summary>A C# number is a literal of the expression (<see cref="Const(double)"/> says what that means for the dtypes),
        /// wherever an operand is expected.</summary>
        /// <param name="value">The number.</param>
        /// <returns>The literal.</returns>
        /// <remarks>One conversion per number type: C# refuses a conversion it has to choose, and a byte fits the ones from int and
        /// from uint equally well.</remarks>
        public static implicit operator NDExpr(double value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(float value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(long value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(ulong value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(int value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(uint value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(short value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(ushort value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(sbyte value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(byte value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(char value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(bool value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(Half value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(decimal value) => Const(value);

        /// <inheritdoc cref="implicit operator NDExpr(double)"/>
        public static implicit operator NDExpr(System.Numerics.Complex value) => Const(value);

        /// <summary>A C# array is an array operand: its elements are copied into one when the expression is built.</summary>
        /// <param name="values">The array, of any rank or jagged. Text becomes NumPy's fixed-width text.</param>
        /// <returns>A leaf over the new array.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="values"/> is null.</exception>
        /// <exception cref="NotSupportedException">Its elements are of no dtype.</exception>
        /// <exception cref="ValueError">Its rows have different lengths.</exception>
        /// <remarks>What is written into the C# array afterwards does not reach the expression, while an <see cref="NDArray"/> is read when
        ///     the expression runs. <c>np.asarray(values)</c> is one over the same memory.</remarks>
        public static implicit operator NDExpr(Array values) => (NDArray)values;

        /// <summary>An argument that C# has made an array of, though it may have been written as a number.</summary>
        /// <param name="value">The argument.</param>
        /// <returns>The literal for a number, of the type it was written with; a leaf over the array for anything else, a string among
        ///     it.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="value"/> is null.</exception>
        /// <exception cref="ObjectDisposedException">It is an array that was disposed.</exception>
        /// <remarks>Some of np.* over an expression have an array parameter, for a reason of C#'s overload resolution
        ///     (np.expressions.cs). A number is converted to it on the way, and only the mark on that 0-d array says that it is a literal,
        ///     which adapts to the operand beside it, and no array of the caller's.</remarks>
        internal static NDExpr OfArgument(NDArray value)
        {
            if (value is null || !value.WasScalarArgument)
                return value;   // (the conversion refuses null and a disposed array)
            return value.GetAtIndex(0) switch
            {
                bool v => Const(v),
                sbyte v => Const(v),
                byte v => Const(v),
                short v => Const(v),
                ushort v => Const(v),
                int v => Const(v),
                uint v => Const(v),
                long v => Const(v),
                ulong v => Const(v),
                char v => Const(v),
                Half v => Const(v),
                float v => Const(v),
                double v => Const(v),
                System.Numerics.Complex v => Const(v),
                _ => value,
            };
        }

        /// <summary><see cref="OfArgument"/> for a comparison, to which null is Python's <c>None</c>.</summary>
        /// <param name="value">The argument, or null.</param>
        /// <returns>The expression, or null.</returns>
        /// <exception cref="ObjectDisposedException">It is an array that was disposed.</exception>
        internal static NDExpr OfArgumentOrNone(NDArray value) => value is null ? null : OfArgument(value);

        /// <summary><see cref="OfArgument"/> of each of some arguments.</summary>
        /// <param name="values">The arguments.</param>
        /// <returns>The expressions.</returns>
        /// <exception cref="ArgumentNullException">The list or an entry is null.</exception>
        /// <exception cref="ObjectDisposedException">One is an array that was disposed.</exception>
        internal static NDExpr[] OfArguments(NDArray[] values) => Array.ConvertAll(values, OfArgument);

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
                return ctx.LeafRewrite?.Invoke(this) ?? BindNode(ctx);
            NDExprStack.Descend();
            if (ctx.Rebuilt.TryGet(this, out var done))
                // (A literal under a definition has several readers through that. In a program each of them types one of its own.)
                return done is ConstNode literal && !ctx.KeepsLeaves ? literal.Copy() : done;
            var bound = ctx.NodeInstead?.Invoke(this);
            if (bound is null)
            {
                bound = BindNode(ctx);
                // A hoisted statement already carries its own rules outside the scan.
                if (ctx.ScanLeaf is not null && Derivatives.TryGetValue(this, out var rules))
                    bound = BindScanGradient(bound, rules, ctx.Rebuilt, ctx.ScanLeaf);
            }
            if (ctx.NodeRewrite is not null)
                bound = ctx.NodeRewrite(this, bound) ?? bound;
            ctx.Rebuilt.Set(this, bound);
            return bound;
        }

        /// <summary>One node's part of <see cref="BindArrays"/>.</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This node over its bound operands: itself when none of them changed.</returns>
        internal virtual NDExpr BindNode(NDExprBindContext ctx) => Definition.BindArrays(ctx);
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
                return new InputNode(number, IsCarried);
            return ctx.InputRewrite?.Invoke(this) ?? this;
        }
    }

    public sealed partial class ConstNode
    {
        /// <summary>A literal gets its number (<see cref="NDExprBindContext.LiteralNumbers"/>); one that has it, or never gets
        /// one, stays, and its second reader in the tree gets a copy (<see cref="NDExprBindContext.ForReader"/>).</summary>
        /// <param name="ctx">The binding pass.</param>
        /// <returns>This literal, a copy of it, or its numbered twin, which does not hold the value.</returns>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            if (_isOfTheFormula || IsNumbered || ctx.LiteralNumbers is not { } numbers)
                return ctx.ForReader(this);
            int number = numbers.IndexOf(_value);
            return number < 0 ? OfTheFormula() : new ConstNode(_value.Representative(), isOfTheFormula: false, number, _cast);
        }
    }

    public sealed partial class BinaryNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx) => Over(ctx.Operand(this, 0, _left), ctx.Operand(this, 1, _right));
    }

    public sealed partial class UnaryNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var c = ctx.Operand(this, 0, _child);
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
            var c = ctx.Operand(this, 0, _child);
            return ReferenceEquals(c, _child) ? this : new RoundNode(c, _decimals);
        }
    }

    public sealed partial class ComparisonNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var l = ctx.Operand(this, 0, _left);
            var r = ctx.Operand(this, 1, _right);
            // The rebuilt node keeps the form (dropping it would let a factory's Any / All / CountNonzero of text lower as a
            // plain comparison).
            return ReferenceEquals(l, _left) && ReferenceEquals(r, _right)
                ? this
                : new ComparisonNode(_op, l, r, _form);
        }
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
        {
            var l = ctx.Operand(this, 0, _left);
            var r = ctx.Operand(this, 1, _right);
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
            var c = ctx.Operand(this, 0, _cond);
            var a = ctx.Operand(this, 1, _a);
            var b = ctx.Operand(this, 2, _b);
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
            var l = ctx.Operand(this, 0, _left);
            var r = ctx.Operand(this, 1, _right);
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
            int number = _callee is null || ctx.KeepsLeaves ? _number : ctx.NumberOf(_callee);   // before the arguments, as HashNode takes it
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
        public ArrayNode(NDArray array) : base(NDSubclass.IsOperand(array) ? NDExprContent.Array | NDExprContent.Subclass : NDExprContent.Array)
            => _array = array ?? throw new ArgumentNullException(nameof(array));

        /// <summary>The caller's array.</summary>
        public NDArray Array => _array;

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
            => ctx.KeepsLeaves ? this : new InputNode(ctx.IndexOf(_array));
    }
}
