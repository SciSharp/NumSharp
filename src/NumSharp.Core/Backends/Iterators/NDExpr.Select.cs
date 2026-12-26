using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection.Emit;
using System.Text;
using NumSharp.Utilities;

// =============================================================================
// NDExpr.Select.cs — np.select in an expression
// =============================================================================
//
// np.select(condlist, choicelist, default) is a Python function (numpy/lib/_function_base_impl.py). It makes arrays of the
// choices and the default, takes ONE dtype for all of them, fills the result with the default and copies each choice in where
// its condition holds, the first choice last. A chain of np.where calls picks the same elements, but it is not the same function:
//
//   THE DTYPE     is promoted over the choices and the default together. NEP 50's promotion is not associative, so two at a
//                 time can give another one: (float16, int16, uint16) is float32, not float64.
//   A LITERAL     takes part in the promotion as a Python scalar, but what is copied is the array np.asarray makes of it. So 300
//                 beside int8 is an int64 cast to int8, which is 44, where np.where has an OverflowError. The default is cast
//                 whatever it is; a choice only where 'same_kind' allows it, which refuses an int64 beside unsigned integers.
//   A CONDITION   must be bool. np.where takes the truth of a number.
//
// The dtype is known when the tree has been typed. Until then the node is one value, as np.select's result is to NumPy: a pass
// that evaluates part of a tree on its own (NDExpr.Statements.cs) cannot take half a select and type it by itself. For the
// kernel it becomes a chain of wheres that are told the dtype (Expand); from there on it is compiled, vectorized and divided
// like any where.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     <c>np.select(condlist, choicelist, default)</c> (see the file header). Built by <see cref="NDExpr.Select"/>.
    /// </summary>
    public sealed partial class SelectNode : NDExpr
    {
        private readonly NDExpr[] _conditions;
        private readonly NDExpr[] _choices;   // as many as conditions
        private readonly NDExpr _default;

        /// <summary>Choose the first matching value. Both lists are copied.</summary>
        /// <param name="condlist">One or more conditions in priority order.</param>
        /// <param name="choicelist">One value per condition.</param>
        /// <param name="default">The value where no condition holds. Defaults to zero.</param>
        public SelectNode(NDExpr[] condlist, NDExpr[] choicelist, NDExpr @default = null)
            : this(CopyLists(condlist, choicelist), @default ?? Const(0)) { }

        private static (NDExpr[], NDExpr[]) CopyLists(NDExpr[] condlist, NDExpr[] choicelist)
        {
            if (condlist is null) throw new ArgumentNullException(nameof(condlist));
            if (choicelist is null) throw new ArgumentNullException(nameof(choicelist));
            // np.select's order: a difference in length is reported before emptiness.
            if (condlist.Length != choicelist.Length)
                throw new ValueError("list of cases must be same length as list of conditions");
            if (condlist.Length == 0)
                throw new ValueError("select with an empty condition list is not possible");
            return ((NDExpr[])condlist.Clone(), (NDExpr[])choicelist.Clone());
        }

        private SelectNode((NDExpr[], NDExpr[]) lists, NDExpr @default)
        {
            var (conditions, choices) = lists;
            foreach (var condition in conditions)
                Reads(condition, "condlist");
            foreach (var choice in choices)
                Reads(choice, "choicelist");
            _conditions = conditions;
            _choices = choices;
            _default = Reads(@default, "default");
            Is(NDExprContent.Expands);
        }

        /// <inheritdoc/>
        public override int OperandCount => 2 * _choices.Length + 1;

        /// <inheritdoc/>
        internal override bool KeepsSubclass(NDArray[] operands) => false;

        /// <inheritdoc/>
        /// <remarks>The conditions, the choices and the default: the order NumPy evaluates the arguments in.</remarks>
        public override NDExpr OperandAt(int index)
        {
            int n = _choices.Length;
            return index < 0 || index > 2 * n ? base.OperandAt(index)
                : index < n ? _conditions[index]
                : index < 2 * n ? _choices[index - n]
                : _default;
        }

        /// <summary>This select over other operands.</summary>
        /// <param name="operands">What takes the place of each, by position.</param>
        /// <returns>This node when none of them changed.</returns>
        private SelectNode Over(Func<int, NDExpr> operands)
        {
            int n = _choices.Length;
            var conditions = new NDExpr[n];
            var choices = new NDExpr[n];
            bool same = true;
            for (int i = 0; i < n; i++)
                same &= ReferenceEquals(conditions[i] = operands(i), _conditions[i]);
            for (int i = 0; i < n; i++)
                same &= ReferenceEquals(choices[i] = operands(n + i), _choices[i]);
            var other = operands(2 * n);
            return same && ReferenceEquals(other, _default) ? this : new SelectNode((conditions, choices), other);
        }

        // ---- the dtype -----------------------------------------------------------------------

        /// <inheritdoc/>
        /// <exception cref="TypeError">A condition is not bool: np.select's text, with its position.</exception>
        /// <remarks>The conditions are looked at last, as np.select does: its arguments and their common dtype come first, with
        ///     their own errors.</remarks>
        internal override NDExprTypeInfo InferNode(NPTypeCode[] inputTypes, Dictionary<NDExpr, NPTypeCode> nodeTypes)
        {
            int n = _choices.Length;
            int refused = -1;
            for (int i = 0; i < n; i++)
            {
                var condition = _conditions[i].InferType(inputTypes, nodeTypes);
                if (ResolveChild(_conditions[i], condition, condition.Code, nodeTypes) != NPTypeCode.Boolean && refused < 0)
                    refused = i;
            }

            var values = new List<NDExprTypeInfo>(n + 1);
            for (int i = n; i < OperandCount; i++)
            {
                var value = OperandAt(i).InferType(inputTypes, nodeTypes);
                // The table gets the dtype of the array that np.select makes of a literal and copies from.
                ResolveChild(OperandAt(i), value, value.DefaultCode, nodeTypes);
                // np.select keeps a Python int, float or complex as it is for the promotion. A bool is not among them: it is an
                // array of bool there.
                values.Add(value.Weak == NDExprWeak.Bool ? NDExprTypeInfo.Strong(NPTypeCode.Boolean) : value);
            }

            var common = NDExprTypeRules.PromoteMixed(values);
            if (refused >= 0)
                throw new TypeError(string.Create(CultureInfo.InvariantCulture, $"invalid entry {refused} in condlist: should be boolean ndarray"));
            nodeTypes[this] = common;
            return NDExprTypeInfo.Strong(common);
        }

        /// <summary>
        ///     Refuses the literals of an expression's selects that np.select cannot copy into its result: an integer choice
        ///     where the dtype is an unsigned one.
        /// </summary>
        /// <param name="root">The expression, bound.</param>
        /// <param name="types">The typing pass's table of it.</param>
        /// <param name="isZeroD">Per input, whether it is a 0-d array; null when that is not known. It decides only whether the
        ///     message calls the literal a scalar, as NumPy does when no choice has an axis, or array data.</param>
        /// <exception cref="InvalidCastException">There is one: <see cref="np.copyto"/>'s refusal, which np.select ends
        ///     with.</exception>
        internal static void RefuseCasts(NDExpr root, IReadOnlyDictionary<NDExpr, NPTypeCode> types, bool[] isZeroD)
        {
            NDExprStillValues still = null;
            foreach (var node in NDExprSharedNodes.OperandsFirst(root, out _))
            {
                if (node is not SelectNode select)
                    continue;
                foreach (var choice in select._choices)
                {
                    NPTypeCode from = types[choice], to = types[select];
                    if (NDIterCasting.CanCast(from, to, NPY_CASTING.NPY_SAME_KIND_CASTING))
                        continue;
                    still ??= NDExprStillValues.Of(root, isZeroD);
                    bool scalar = Array.TrueForAll(select._choices, still.Contains) && still.Contains(select._default);
                    throw new InvalidCastException(
                        $"Cannot cast {(scalar ? "scalar" : "array data")} from dtype('{from.AsNumpyDtypeName()}') " +
                        $"to dtype('{to.AsNumpyDtypeName()}') according to the rule 'same_kind'");
                }
            }
        }

        /// <inheritdoc/>
        /// <remarks>np.select broadcasts the conditions, then the choices with the default, then the two together, each by
        ///     np.broadcast_arrays, whose text names the first two that do not fit.</remarks>
        internal override IncorrectShapeException Misfit(Shape[] operands, NDExprProgram program)
        {
            int n = _choices.Length;
            try
            {
                Shape conditions = Shape.BroadcastShape(operands[..n]), choices = Shape.BroadcastShape(operands[n..]);
                Shape.BroadcastShape(conditions, choices);
                return null;
            }
            catch (IncorrectShapeException e)
            {
                return e;
            }
        }

        /// <inheritdoc/>
        /// <remarks>np.select fills a new array with the default and copies the choices into it, whatever order they
        ///     have.</remarks>
        internal override NDExprLayout ResultLayout(IReadOnlyDictionary<NDExpr, NPTypeCode> types) => NDExprLayout.RowMajor;

        // ---- the kernel ----------------------------------------------------------------------

        /// <summary>
        ///     An expression with each select written as the wheres its kernel computes, and each function that has no loop of its
        ///     own as the nodes that compute it (<see cref="FunctionNode"/>).
        /// </summary>
        /// <param name="root">The expression, bound.</param>
        /// <param name="types">The typing pass's table of it, or null for a kernel that computes every node at one dtype
        ///     (<see cref="NDExpr.Compile(NPTypeCode[], NPTypeCode, string)"/>).</param>
        /// <param name="one">That dtype.</param>
        /// <param name="made">Receives what took each function's place and the dtype the function has, or null.</param>
        /// <returns>An expression without either. Typed again, every node has the dtype it had.</returns>
        /// <exception cref="InvalidOperationException">The expression still embeds arrays, which no kernel can read.</exception>
        /// <exception cref="InsufficientExecutionStackException">The tree is too deep for this thread
        /// (<see cref="NDExprStack"/>).</exception>
        internal static NDExpr Expand(NDExpr root, IReadOnlyDictionary<NDExpr, NPTypeCode> types, NPTypeCode one = NPTypeCode.Empty,
            List<(NDExpr Nodes, FunctionNode Function, NPTypeCode Dtype)> made = null)
        {
            // The rewriting below would number them as inputs that the caller of a compile never listed.
            if (root.Holds(NDExprContent.Array))
                throw ArrayNode.NotBound();
            return root.BindArrays(new NDExprBindContext
            {
                NodeRewrite = (node, rebuilt) => rebuilt switch
                {
                    SelectNode select => select.AsWheres(types is null ? NPTypeCode.Empty : types[node]),
                    FunctionNode function => Expanded(function, node),
                    _ => null,
                },
            });

            NDExpr Expanded(FunctionNode function, NDExpr node)
            {
                var nodes = function.Expansion(i => types is null ? one : types[node.OperandAt(i)]);
                if (types is not null)
                    made?.Add((nodes, function, types[node]));
                return nodes;
            }
        }

        /// <summary>
        ///     Refuses an expansion whose dtype is not its function's: the kernel would write elements of another size into the
        ///     result.
        /// </summary>
        /// <param name="made">What <see cref="Expand"/> put in the functions' places.</param>
        /// <param name="types">The expanded expression, typed.</param>
        /// <exception cref="InvalidOperationException">There is one: a defect of the function.</exception>
        internal static void CheckExpansions(List<(NDExpr Nodes, FunctionNode Function, NPTypeCode Dtype)> made, IReadOnlyDictionary<NDExpr, NPTypeCode> types)
        {
            foreach (var (nodes, function, dtype) in made)
                if (types.TryGetValue(nodes, out var now) && now != dtype)
                    throw new InvalidOperationException($"np.{function.Function.Name} is {dtype.AsNumpyDtypeName()} here, and the nodes that compute it give {now.AsNumpyDtypeName()}.");
        }

        /// <summary>The chain of wheres, the first condition outermost.</summary>
        /// <param name="dtype">The select's dtype, or <see cref="NPTypeCode.Empty"/> for wheres that take what the kernel
        ///     gives.</param>
        /// <returns>Its outermost where.</returns>
        private NDExpr AsWheres(NPTypeCode dtype)
        {
            var chain = Value(_default);
            for (int i = _choices.Length - 1; i >= 0; i--)
                chain = new WhereNode(_conditions[i], Value(_choices[i]), chain, dtype);
            return chain;

            // The literal is cast here, once, so that the kernel finds a constant of its own dtype and stays vectorized.
            NDExpr Value(NDExpr choice)
                => dtype != NPTypeCode.Empty && choice is ConstNode { IsStrong: false } literal ? literal.CastTo(dtype) : choice;
        }

        /// <inheritdoc/>
        internal override bool HasSimd => false;

        /// <inheritdoc/>
        internal override bool CanEmitVectorV2(NPTypeCode lane, IReadOnlyDictionary<NDExpr, NPTypeCode> types) => false;

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always: every compile begins with <see cref="Expand"/>.</exception>
        public override void EmitScalar(ILGenerator il, NDExprCompileContext ctx) => throw NotExpanded();

        /// <inheritdoc/>
        /// <exception cref="InvalidOperationException">Always (see <see cref="EmitScalar"/>).</exception>
        public override void EmitVector(ILGenerator il, NDExprCompileContext ctx) => throw NotExpanded();

        /// <summary>The defect of a compile that emits this node itself.</summary>
        /// <returns>The exception, for the caller to throw.</returns>
        private static InvalidOperationException NotExpanded()
            => new("np.select has no kernel body of its own: a compile did not expand it.");

        // ---- identity ------------------------------------------------------------------------

        /// <inheritdoc/>
        internal override void HashNode(ref NDExprStructureHasher h, NDExprOperandScratch operands)
        {
            h.Add(NDExprNodeTag.Select, _choices.Length);
            for (int i = 0; i < OperandCount; i++)
                OperandAt(i).HashStructure(ref h, operands);
        }

        /// <inheritdoc/>
        internal override bool NodeEquals(NDExpr bound, NDExprOperandScratch operands)
        {
            if (bound is not SelectNode other || other._choices.Length != _choices.Length)
                return false;
            for (int i = 0; i < OperandCount; i++)
                if (!OperandAt(i).StructureEquals(other.OperandAt(i), operands))
                    return false;
            return true;
        }

        /// <inheritdoc/>
        internal override void WriteNode(StringBuilder sb, NDExprSignature nodes)
        {
            sb.Append("Select(");
            for (int i = 0; i < OperandCount; i++)
            {
                if (i > 0)
                    sb.Append(',');
                nodes.Write(OperandAt(i));
            }

            sb.Append(')');
        }

        // ---- rewriting -----------------------------------------------------------------------

        /// <inheritdoc/>
        internal override NDExpr BindNode(NDExprBindContext ctx) => Over(i => OperandAt(i).BindArrays(ctx));

        /// <inheritdoc/>
        /// <remarks>With text among its operands it is a stage that calls np.select: text has a dtype per array (the widest choice
        ///     decides), and np.select refuses a text condition and a number beside text in its own words.</remarks>
        internal override NDExprLowered LowerNode(NDExprTextLowering ctx)
        {
            var lowered = new NDExprLowered[OperandCount];
            bool text = false;
            for (int i = 0; i < lowered.Length; i++)
            {
                lowered[i] = OperandAt(i).LowerText(ctx);
                text |= lowered[i].IsText;
            }

            if (!text)
                return NDExprLowered.Numeric(Over(i => lowered[i].Node));
            var operands = new NDExprStageOperand[lowered.Length];
            for (int i = 0; i < operands.Length; i++)
                operands[i] = ctx.Operand(lowered[i], OperandAt(i));
            return ctx.AddStage(new NDExprSelectStage(operands));
        }

        /// <summary>
        ///     <c>np.select</c> with text among its operands, through the array object's own (<see cref="NDArray.select"/>): choices
        ///     of text give the widest one's dtype, and np.select's refusals are its own.
        /// </summary>
        private sealed class NDExprSelectStage : NDExprTextStage
        {
            /// <summary>Creates a select stage.</summary>
            /// <param name="operands">The conditions, as many choices, and the default.</param>
            public NDExprSelectStage(NDExprStageOperand[] operands) : base("select", NPTypeCode.String, operands)
            {
            }

            /// <inheritdoc/>
            /// <exception cref="TypeError">A condition is not bool, or the choices and the default have no common dtype (text beside
            ///     a number, the default 0 included).</exception>
            /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
            internal override NDArray Execute(DefaultEngine engine, NDArray[] args)
            {
                int n = args.Length / 2;
                return NDArray.select(args[..n], Array.ConvertAll<NDArray, object>(args[n..(2 * n)], choice => choice), args[2 * n]);
            }
        }
    }

    public sealed partial class ConstNode
    {
        /// <summary>The literal after a cast (<see cref="NDExprNumber.CastTo"/>).</summary>
        /// <param name="dtype">The dtype.</param>
        /// <returns>A literal that <paramref name="dtype"/> holds exactly, or this one where the two are the same. One that the
        ///     evaluation brings is cast there (<see cref="NDExprLiteralSlot.Cast"/>).</returns>
        internal ConstNode CastTo(NPTypeCode dtype)
        {
            var cast = _value.CastTo(dtype);
            return IsNumbered ? new ConstNode(cast, isOfTheFormula: false, _number, dtype)
                : cast.Equals(_value) ? this
                : new ConstNode(cast, _isOfTheFormula, -1, NPTypeCode.Empty);
        }
    }
}
