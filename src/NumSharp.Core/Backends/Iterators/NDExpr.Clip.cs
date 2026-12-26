using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Clip.cs — np.clip in an expression
// =============================================================================
//
// np.clip(a, a_min, a_max) is a Python function around four ufuncs (numpy/_core/_methods.py, _clip), and the node is that
// function: which ufunc runs, and over which dtype, depends on the bounds and is known once the tree is typed.
//
//   a bound that is a Python int at or past the limits of an integer array's dtype cannot clip anything and is dropped
//   both bounds   np.clip      one three-operand ufunc: ONE dtype promoted over all three. NEP 50's promotion is not
//                              associative, so two two-operand steps give another: (int16, uint16, float16) is float32.
//   one bound     np.maximum / np.minimum
//   no bound      np.positive, a copy (which bool does not have)
//
// The first operand is an array to np.clip before anything else is looked at, so a literal there has its own dtype instead of
// adopting a bound's.
//
// Between two bounds, float32 and float64 have two loops, chosen by the step of the bounds (NDExpr.Steps.cs): the general
// min(max(x, lo), hi), where a bound wins a tie, and one for bounds that stand still, where the element does. NDExpr.Clamp and
// NDExpr.Saturate are np.minimum(np.maximum(x, lo), hi) by definition, two statements, and have the first answer always.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     <c>np.clip(x, lo, hi)</c>, either bound of which may be absent (see the file header). Built by
    ///     <see cref="NDExpr.Clip"/>.
    /// </summary>
    public sealed partial class ClipNode : NDExpr
    {
        private readonly NDExpr _x;
        private readonly NDExpr _lo;   // null: no lower bound
        private readonly NDExpr _hi;   // null: no upper bound
        private readonly bool _boundsStandStill;   // settled so for one call's shapes, although a bound reads arrays

        /// <summary>The lower bound, or null when omitted.</summary>
        public NDExpr Lower => _lo;

        /// <summary>The upper bound, or null when omitted.</summary>
        public NDExpr Upper => _hi;

        /// <summary>Clip an expression between the supplied bounds.</summary>
        public ClipNode(NDExpr x, NDExpr lo = null, NDExpr hi = null)
            : this(x, lo, hi, boundsStandStill: false) { }

        /// <summary>Builds the node.</summary>
        /// <param name="x">The values.</param>
        /// <param name="lo">The lower bound, or null for none.</param>
        /// <param name="hi">The upper bound, or null for none.</param>
        /// <param name="boundsStandStill">Whether it runs NumPy's loop for bounds that stand still, whatever they read
        ///     (<see cref="WithTheOtherLoop"/>).</param>
        /// <exception cref="ArgumentNullException"><paramref name="x"/> is null.</exception>
        private ClipNode(NDExpr x, NDExpr lo, NDExpr hi, bool boundsStandStill)
        {
            _boundsStandStill = boundsStandStill;
            _x = Reads(x, nameof(x));
            if (lo is not null)
                _lo = Reads(lo, nameof(lo));
            if (hi is not null)
                _hi = Reads(hi, nameof(hi));
        }

        /// <inheritdoc/>
        public override int OperandCount => 1 + (_lo is null ? 0 : 1) + (_hi is null ? 0 : 1);

        /// <inheritdoc/>
        public override NDExpr OperandAt(int index) => index switch
        {
            0 => _x,
            1 when (_lo ?? _hi) is { } first => first,
            2 when _lo is not null && _hi is not null => _hi,
            _ => base.OperandAt(index),
        };

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        // ---- which ufunc it is --------------------------------------------------------------

        /// <summary>Whether np.clip passes a lower bound on to its ufunc.</summary>
        /// <param name="x">The dtype of the values.</param>
        /// <returns>False when there is none, or one that no value of the dtype is below.</returns>
        private bool HasLower(NPTypeCode x) => _lo is not null && !(_lo is ConstNode literal && literal.CannotClip(x, lower: true));

        /// <summary>Whether np.clip passes an upper bound on to its ufunc.</summary>
        /// <param name="x">The dtype of the values.</param>
        /// <returns>False when there is none, or one that no value of the dtype is above.</returns>
        private bool HasUpper(NPTypeCode x) => _hi is not null && !(_hi is ConstNode literal && literal.CannotClip(x, lower: false));

        /// <summary>The ufunc, as the engine's clip bodies name it.</summary>
        /// <param name="lower">Whether it takes a lower bound.</param>
        /// <param name="upper">Whether it takes an upper bound.</param>
        /// <returns>The mode; null for np.positive.</returns>
        private static DirectILKernelGenerator.ClipMode? ModeOf(bool lower, bool upper)
            => lower && upper ? DirectILKernelGenerator.ClipMode.BothBounds
                : lower ? DirectILKernelGenerator.ClipMode.MinOnly
                : upper ? DirectILKernelGenerator.ClipMode.MaxOnly
                : null;

        /// <inheritdoc/>
        /// <exception cref="UFuncNoLoopError">No bound is left and the values are bool: np.positive has no loop for
        ///     them.</exception>
        /// <exception cref="OverflowError">A literal bound that is not dropped does not fit the dtype.</exception>
        /// <remarks>A dropped bound gets no dtype, for it is no operand of the ufunc.</remarks>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            var xt = _x.InferType(inputTypes, nodeTypes);
            var x = ResolveChild(_x, xt, xt.Own, nodeTypes);
            bool lower = HasLower(x), upper = HasUpper(x);
            if (!lower && !upper && x == NPTypeCode.Boolean)
                throw new UFuncNoLoopError("positive", 1, DType.Boolean.Meta, null);

            var operands = new List<NDExprTypeInfo>(3) { NDExprTypeInfo.Strong(x) };
            if (lower)
                operands.Add(_lo.InferType(inputTypes, nodeTypes));
            if (upper)
                operands.Add(_hi.InferType(inputTypes, nodeTypes));
            var common = NDExprTypeRules.PromoteMixed(operands);
            if (lower)
                ResolveChild(_lo, operands[1], common, nodeTypes);
            if (upper)
                ResolveChild(_hi, operands[^1], common, nodeTypes);
            nodeTypes[this] = common;
            return NDExprTypeInfo.Strong(common);
        }

        /// <inheritdoc/>
        /// <remarks>A bound that np.clip drops is no operand of the ufunc it calls.</remarks>
        internal override IncorrectShapeException Misfit(Shape[] operands, NDExprProgram program)
        {
            var x = program.NodeTypes()[_x];
            var passed = new List<Shape>(3) { operands[0] };
            if (HasLower(x))
                passed.Add(operands[1]);
            if (HasUpper(x))
                passed.Add(operands[^1]);
            return passed.Count == operands.Length ? null : DefaultEngine.OperandsDoNotBroadcast(passed);
        }

        // ---- which loop it is ---------------------------------------------------------------

        /// <inheritdoc/>
        /// <remarks>Both bounds of a float32 / float64 clip: NumPy's second loop runs when neither moves.</remarks>
        internal override int StepOperands(IReadOnlyDictionary<NDExpr, NPTypeCode> types)
            => !_boundsStandStill && NDExprVec.IsFloatLane(types[this]) && HasLower(types[_x]) && HasUpper(types[_x]) ? 1 << 1 | 1 << 2 : 0;

        /// <inheritdoc/>
        internal override NDExpr WithTheOtherLoop() => new ClipNode(_x, _lo, _hi, boundsStandStill: true);

        /// <summary>Whether the kernel computes NumPy's loop for bounds that stand still.</summary>
        /// <param name="ctx">The compile context.</param>
        /// <param name="my">The node's dtype.</param>
        /// <param name="mode">The ufunc.</param>
        /// <returns>True for a float32 / float64 clip whose two bounds read no array, or were settled to stand still.</returns>
        private bool KeepsTies(NDExprCompileContext ctx, NPTypeCode my, DirectILKernelGenerator.ClipMode? mode)
            => mode == DirectILKernelGenerator.ClipMode.BothBounds && NDExprVec.IsFloatLane(my)
               && (_boundsStandStill || ctx.StandsStill(_lo) && ctx.StandsStill(_hi));

        /// <summary>Emits the operands of the ufunc, converted to its dtype, and says which it is.</summary>
        /// <param name="il">The kernel's IL stream; the values, then the bounds that are not dropped, are left on its
        ///     stack.</param>
        /// <param name="ctx">The compile context.</param>
        /// <param name="to">The dtype to convert them to: the node's.</param>
        /// <returns>The ufunc.</returns>
        private DirectILKernelGenerator.ClipMode? EmitOperands(ILGenerator il, NDExprCompileContext ctx, NPTypeCode to)
        {
            var x = ctx.TypeOf(_x);
            bool lower = HasLower(x), upper = HasUpper(x);
            Emit(_x);
            if (lower)
                Emit(_lo);
            if (upper)
                Emit(_hi);
            return ModeOf(lower, upper);

            void Emit(NDExpr operand)
            {
                if (to != NPTypeCode.Decimal || !lower || !upper)
                {
                    EmitOperandAs(il, ctx, operand, to);
                    return;
                }

                // Between two bounds np.clip casts its operands to a decimal as astype does, which makes 0 of a NaN. With one it is
                // np.maximum or np.minimum, which raise.
                ctx.EmitScalar(il, operand);
                DirectILKernelGenerator.EmitAssignmentConversion(il, ctx.TypeOf(operand), to);
            }
        }

        /// <inheritdoc/>
        /// <exception cref="NotSupportedException">The node's dtype is not one of the 15 element dtypes.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            var mode = EmitOperands(il, ctx, my);
            DirectILKernelGenerator.EmitClipInnerScalar(il, my, mode, KeepsTies(ctx, my, mode));
        }

        /// <inheritdoc/>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx)
        {
            var my = ctx.TypeOf(this);
            if (my == NPTypeCode.Boolean)
            {
                // The larger of two bools is their or, the smaller their and. np.positive has no bool loop, so a bound is there.
                var x = ctx.TypeOf(_x);
                ctx.EmitVector(il, _x);
                if (HasLower(x))
                {
                    ctx.EmitVector(il, _lo);
                    EmitMaskOperation(il, ctx, or: true);
                }

                if (HasUpper(x))
                {
                    ctx.EmitVector(il, _hi);
                    EmitMaskOperation(il, ctx, or: false);
                }

                return;
            }

            var mode = EmitOperands(il, ctx, my);
            DirectILKernelGenerator.EmitClipInnerVector(il, my, mode, KeepsTies(ctx, my, mode),
                boundsMayBeNaN: !(_lo is ConstNode { HoldsNaN: false } && _hi is ConstNode { HoldsNaN: false }));
        }

        /// <summary>Emits the or / and of two bool vectors, in the form the kernel keeps them in.</summary>
        /// <param name="il">The kernel's IL stream; two vectors in, one out.</param>
        /// <param name="ctx">The compile context: 0 / 1 bytes when every operand is bool, lane masks otherwise.</param>
        /// <param name="or">True for the or.</param>
        private static void EmitMaskOperation(ILGenerator il, NDExprCompileContext ctx, bool or)
        {
            if (ctx.ByteMode)
            {
                DirectILKernelGenerator.EmitVectorOperation(il, or ? BinaryOp.BitwiseOr : BinaryOp.BitwiseAnd, NPTypeCode.Boolean);
                return;
            }

            var lane = ctx.MaskElement;
            if (or)
                NDExprVec.EmitOr(il, lane);
            else
                NDExprVec.EmitAnd(il, lane);
        }

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            var my = types[this];
            var x = types[_x];
            // No float16 body; every operand arrives at this node's dtype, as itself or as a bool mask.
            return lane != NPTypeCode.Half
                   && (my == NPTypeCode.Boolean || DirectILKernelGenerator.CanEmitClipInnerVector(my))
                   && NDExprVec.IsVectorEdge(x, my)
                   && (!HasLower(x) || NDExprVec.IsVectorEdge(types[_lo], my))
                   && (!HasUpper(x) || NDExprVec.IsVectorEdge(types[_hi], my));
        }

        /// <inheritdoc/>
        internal override NDExprWay WayOf(NDExprRouting routing)
        {
            NPTypeCode my = routing[this], x = routing[_x];
            if (my == NPTypeCode.Boolean)
                return NDExprWay.InVectors(my);
            var reads = new NPTypeCode[OperandCount];
            bool lower = HasLower(x), upper = HasUpper(x);
            reads[0] = my;
            if (lower)
                reads[1] = my;
            if (upper)
                reads[^1] = my;
            if (HasVectors(my) && DirectILKernelGenerator.CanEmitClipInnerVector(my))
                return NDExprWay.InVectors(my, reads);
            // The engine's loop reads every bound there is.
            return my == NPTypeCode.Half && (lower || upper) && lower == _lo is not null && upper == _hi is not null
                ? NDExprWay.ByEngine(DefaultEngine.HalfClipInnerLoop(lower, upper), reads)
                : NDExprWay.ByElement;
        }

        // A float bound looks for NaN on both sides and blends: two operations' worth each.
        /// <inheritdoc/>
        internal override int VectorWork(IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            int bounds = (HasLower(types[_x]) ? 1 : 0) + (HasUpper(types[_x]) ? 1 : 0);
            return Math.Max(1, NDExprVec.IsFloatLane(types[this]) ? 2 * bounds : bounds);
        }

        // ---- identity ------------------------------------------------------------------------

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Clip, (_lo is null ? 0 : 1) | (_hi is null ? 0 : 2) | (_boundsStandStill ? 4 : 0));
            _x.HashStructure(ref h, operands);
            _lo?.HashStructure(ref h, operands);
            _hi?.HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
            => bound is ClipNode o && (o._lo is null) == (_lo is null) && (o._hi is null) == (_hi is null)
               && o._boundsStandStill == _boundsStandStill
               && _x.StructureEquals(o._x, operands)
               && (_lo is null || _lo.StructureEquals(o._lo, operands))
               && (_hi is null || _hi.StructureEquals(o._hi, operands));

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append(_boundsStandStill ? "ClipStill(" : "Clip(");
            nodes.Write(_x);
            foreach (var bound in new[] { _lo, _hi })
            {
                sb.Append(',');
                if (bound is null)
                    sb.Append('-');
                else
                {
                    nodes.Write(bound);
                    ConstNode.WriteRange(sb, bound, limits: true);   // one that cannot clip is dropped
                }
            }

            sb.Append(')');
        }

        // ---- rewriting -----------------------------------------------------------------------

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx)
            => Over(ctx.Operand(this, 0, _x), ctx.Operand(this, 1, _lo), ctx.Operand(this, _lo is null ? 1 : 2, _hi));

        /// <summary>This clip over other operands.</summary>
        /// <param name="x">The values.</param>
        /// <param name="lo">The lower bound, absent where this one's is.</param>
        /// <param name="hi">The upper bound, absent where this one's is.</param>
        /// <returns>This node when none of them changed.</returns>
        private ClipNode Over(NDExpr x, NDExpr lo, NDExpr hi)
            => ReferenceEquals(x, _x) && ReferenceEquals(lo, _lo) && ReferenceEquals(hi, _hi) ? this : new ClipNode(x, lo, hi, _boundsStandStill);

        /// <inheritdoc/>
        /// <remarks>Text has no loop in any of the four ufuncs, so a clip with a text operand is a stage that raises the refusal of
        ///     the one np.clip picks, naming its operands.</remarks>
        internal override NDExprLowered LowerNode(NDExprTextLowering ctx)
        {
            // In the order NumPy evaluates the arguments, which is the order their own refusals come in.
            var x = _x.LowerText(ctx);
            NDExprLowered lo = _lo is null ? default : _lo.LowerText(ctx);
            NDExprLowered hi = _hi is null ? default : _hi.LowerText(ctx);
            if (!x.IsText && !lo.IsText && !hi.IsText)
                return NDExprLowered.Numeric(Over(x.Node, lo.Node, hi.Node));

            var values = ctx.Operand(x, _x);
            return ctx.AddStage(
                _lo is null && _hi is null ? new NDExprUnaryStage(UnaryOp.Positive, values)
                : _hi is null ? new NDExprMinMaxStage(isMin: false, values, ctx.Operand(lo, _lo))
                : _lo is null ? new NDExprMinMaxStage(isMin: true, values, ctx.Operand(hi, _hi))
                : new NDExprClipStage(values, ctx.Operand(lo, _lo), ctx.Operand(hi, _hi)));
        }

        /// <summary>
        ///     A clip of one array by one array is np.maximum or np.minimum of the two, which the engine's own kernel runs with
        ///     less to set up.
        /// </summary>
        /// <returns>The operation, or <c>default</c> for every other clip.</returns>
        internal override NDExprDirectOp AsDirectSingleOp()
            => _x is InputNode x && (_lo is null ? _hi : _hi is null ? _lo : null) is InputNode bound
                ? NDExprDirectOp.Binary(_lo is null ? BinaryOp.Minimum : BinaryOp.Maximum, x.Index, bound.Index)
                : default;
    }

    public sealed partial class ConstNode
    {
        /// <summary>
        ///     Whether np.clip drops this literal as a bound: it is a Python int, the values are integers, and none of their
        ///     dtype lies beyond it. Kept, it would have to fit the dtype, and <c>np.clip(int8, -1000, 1000)</c> would be an
        ///     OverflowError instead of a copy.
        /// </summary>
        /// <param name="dtype">The dtype of the values.</param>
        /// <param name="lower">True for a lower bound.</param>
        /// <returns>False for a float, a bool, and for values that are not integers.</returns>
        /// <remarks>The same for every value of a class (<see cref="NDExprNumber.RangeClass"/>), which tells a limit from what is
        ///     inside it.</remarks>
        internal bool CannotClip(NPTypeCode dtype, bool lower)
        {
            if (!NDExprTypeRules.IsIntegerKind(dtype) || Kind is not (NDExprLiteralKind.Int or NDExprLiteralKind.UInt64))
                return false;
            (long min, ulong max) = NDExprTypeRules.IntBounds(dtype);
            long value = IntegerValue;
            if (Kind == NDExprLiteralKind.UInt64)
                return !lower && (ulong)value >= max;
            return lower ? value <= min : value >= 0 && (ulong)value >= max;
        }
    }

    internal static partial class NDExprTypeRules
    {
        /// <summary>
        ///     <c>np.result_type</c> over all the operands of one call, Python scalars among them: the dtype of a ufunc of three
        ///     operands, or of a function that converts several arrays to one dtype.
        /// </summary>
        /// <param name="operands">The operands' typing results, at least one.</param>
        /// <returns>The dtype.</returns>
        /// <remarks>
        ///     The arrays are promoted together (<see cref="PromoteStrongSequence"/>), not two at a time, whose answer would
        ///     depend on their order. Of the scalars only the highest kind counts: it adopts the arrays' dtype or lifts it to its
        ///     own kind, as beside a single array.
        /// </remarks>
        internal static NPTypeCode PromoteMixed(IReadOnlyList<NDExprTypeInfo> operands)
        {
            var strong = new List<NPTypeCode>(operands.Count);
            var scalar = NDExprTypeInfo.Strong(NPTypeCode.Empty);   // the highest kind of scalar; still strong: none
            foreach (var operand in operands)
            {
                if (!operand.IsWeak)
                    strong.Add(operand.Code);
                else if (operand.Weak > scalar.Weak)
                    scalar = operand;
            }

            if (strong.Count == 0)
                return DefaultOf(scalar.Weak);
            var arrays = NDExprTypeInfo.Strong(PromoteStrongSequence(strong));
            return scalar.IsWeak ? PromoteMixed(arrays, scalar) : arrays.Code;
        }
    }
}
