using System;
using System.Globalization;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    /// <summary>
    /// ufunc <c>out=</c> / <c>where=</c> parameter support (roadmap Wave 2.1).
    ///
    /// Semantics verified against NumPy 2.4.2 (probed, see the Wave 2.1 tests):
    ///   • <c>out</c> participates in broadcasting but may not itself be
    ///     stretched: inputs broadcast UP to a bigger out (add((4,),(4,),
    ///     out=(2,4)) repeats rows); a smaller/mismatched out raises.
    ///   • The loop dtype is resolved from the INPUTS (NEP50); out only has to
    ///     be reachable by a same_kind cast from that result dtype:
    ///     add(f64,f64,out=i32) → UFuncTypeError-equivalent; out=f32/i16 fine.
    ///   • The same object passed as <c>out</c> is returned (reference identity).
    ///   • <c>where</c> must be bool (NumPy casts the mask with the 'safe' rule:
    ///     only bool→bool passes); it broadcasts over the operands AND
    ///     participates in the output shape; out slots where the mask is False
    ///     keep their prior contents (or stay uninitialized for a fresh result —
    ///     NumPy warns 'where' without 'out'; values are unobservable garbage).
    ///   • out aliasing an input is well-defined: COPY_IF_OVERLAP forces a
    ///     write-back temporary exactly like NumPy's ufunc layer.
    ///
    /// Execution: the masked inner loop mirrors NumPy's ufunc machinery
    /// (ufunc_object.c:2190-2226 — wheremask appended as op[nop], outputs
    /// flagged NPY_ITER_WRITEMASKED, trivial loop disabled): the mask rides the
    /// iterator as a trailing ARRAYMASK operand and <see cref="NDIterRef.ForEach"/>
    /// decomposes each inner chunk into mask-true runs, invoking the unmasked
    /// kernel per run. A dtype-mismatched out additionally engages the
    /// iterator's buffering (NumPy's, NDIterBufferManager.Buffering.cs: the kernel writes the loop dtype into the
    /// out operand's buffer; the write-back casts — and, under WRITEMASKED, masks).
    /// </summary>
    public partial class DefaultEngine
    {
        // Call-invariant flag arrays for the out=/where= iterator configs
        // (Wave 2.2) -- allocated once, reused every call.
        private static readonly NDIterPerOpFlags[] s_ufuncBinaryOutFlags =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
        };

        // The MASKED configs flag the output READWRITE, not WRITEONLY: NumPy's masked ufunc loop does the
        // same for a passed-in out (ufunc_object.c: "In the masked version, we consider the output
        // read-write"). It decides the overlap case. COPY_IF_OVERLAP computes into a temporary and writes
        // it back WHOLE, and only a READ operand has that temporary initialized from the array, so with
        // WRITEONLY the mask's False positions came back as heap bytes (np.add(x[:-1], 1, out=x[1:],
        // where=m) wrote 6.95e-310 where NumPy keeps x). For a fresh result (no out) the flag changes
        // nothing: the target overlaps no input and needs no cast, so it is never copied or buffered.
        private static readonly NDIterPerOpFlags[] s_ufuncBinaryOutMaskedFlags =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READWRITE | NDIterPerOpFlags.WRITEMASKED | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.ARRAYMASK,
        };

        private static readonly NDIterPerOpFlags[] s_ufuncUnaryOutFlags =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.WRITEONLY | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
        };

        // READWRITE output for the same reason as s_ufuncBinaryOutMaskedFlags.
        private static readonly NDIterPerOpFlags[] s_ufuncUnaryOutMaskedFlags =
        {
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READWRITE | NDIterPerOpFlags.WRITEMASKED | NDIterPerOpFlags.NO_BROADCAST | NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP,
            NDIterPerOpFlags.READONLY | NDIterPerOpFlags.ARRAYMASK,
        };

        // =====================================================================
        // NumPy ufunc names (error-text parity). NumPy 2.4.2: np.mod is the
        // 'remainder' ufunc, np.divide/np.true_divide are 'divide',
        // np.abs is 'absolute', np.negative is 'negative'.
        // =====================================================================

        /// <summary>
        ///     NumPy's ufunc name of a binary operation, as NumPy's error texts quote it (<c>remainder</c>, <c>divide</c>,
        ///     <c>left_shift</c>, ...); also the name the string guard answers by, so np.evaluate's binary text stage
        ///     (NDExpr.TextResults.cs) reports the same ufunc its call runs.
        /// </summary>
        /// <param name="op">The operation.</param>
        /// <returns>The ufunc name.</returns>
        internal static string UfuncName(BinaryOp op) => op switch
        {
            BinaryOp.Add => "add",
            BinaryOp.Subtract => "subtract",
            BinaryOp.Multiply => "multiply",
            BinaryOp.Divide => "divide",
            BinaryOp.Mod => "remainder",
            BinaryOp.Fmod => "fmod",
            BinaryOp.Power => "power",
            BinaryOp.FloatPower => "float_power",
            BinaryOp.FloorDivide => "floor_divide",
            BinaryOp.BitwiseAnd => "bitwise_and",
            BinaryOp.BitwiseOr => "bitwise_or",
            BinaryOp.BitwiseXor => "bitwise_xor",
            // NumPy spells the shift ufuncs with an underscore ("left_shift"/"right_shift"); without
            // these the switch would fall to op.ToString().ToLowerInvariant() = "leftshift", so a
            // dtype=/out= cast error on a shift routed through ExecuteBinaryOp would leak the wrong name.
            BinaryOp.LeftShift => "left_shift",
            BinaryOp.RightShift => "right_shift",
            BinaryOp.ATan2 => "arctan2",
            BinaryOp.Gcd => "gcd",
            BinaryOp.Lcm => "lcm",
            BinaryOp.Ldexp => "ldexp",
            _ => op.ToString().ToLowerInvariant(),
        };

        private static string UfuncName(ComparisonOp op) => op switch
        {
            ComparisonOp.Equal => "equal",
            ComparisonOp.NotEqual => "not_equal",
            ComparisonOp.Less => "less",
            ComparisonOp.LessEqual => "less_equal",
            ComparisonOp.Greater => "greater",
            ComparisonOp.GreaterEqual => "greater_equal",
            _ => op.ToString().ToLowerInvariant(),
        };

        /// <summary>
        ///     NumPy's ufunc name of a unary operation for the ufunc entry's error texts (<c>absolute</c>, <c>invert</c>,
        ///     <c>arcsinh</c>, ...); an operation without an entry here falls back to its lower-cased enum name, which is
        ///     NumPy's for the plain math ufuncs (callers needing a NumPy FUNCTION name for np.isposinf / np.real / np.angle
        ///     spell it themselves).
        /// </summary>
        /// <param name="op">The operation.</param>
        /// <returns>The ufunc name.</returns>
        internal static string UfuncName(UnaryOp op) => op switch
        {
            UnaryOp.Sqrt => "sqrt",
            UnaryOp.Abs => "absolute",
            UnaryOp.Fabs => "fabs",
            UnaryOp.Negate => "negative",
            UnaryOp.Exp => "exp",
            UnaryOp.Log => "log",
            UnaryOp.Sin => "sin",
            UnaryOp.Cos => "cos",
            UnaryOp.Tan => "tan",
            UnaryOp.Square => "square",
            UnaryOp.Round => "rint",
            UnaryOp.Truncate => "trunc",
            UnaryOp.ASin => "arcsin",
            UnaryOp.ACos => "arccos",
            UnaryOp.ATan => "arctan",
            // NumPy's canonical ufunc name is 'arcsinh' even for the np.asinh alias
            // (np.asinh is np.arcsinh, so ufunc.__name__ == 'arcsinh').
            UnaryOp.Asinh => "arcsinh",
            UnaryOp.Acosh => "arccosh",
            UnaryOp.Atanh => "arctanh",
            UnaryOp.Sinh => "sinh",
            UnaryOp.Cosh => "cosh",
            UnaryOp.Tanh => "tanh",
            UnaryOp.Deg2Rad => "deg2rad",
            UnaryOp.Rad2Deg => "rad2deg",
            UnaryOp.Conjugate => "conjugate",
            UnaryOp.BitwiseCount => "bitwise_count",
            UnaryOp.BitwiseNot => "invert",
            UnaryOp.LogicalNot => "logical_not",
            UnaryOp.Positive => "positive",
            UnaryOp.Spacing => "spacing",
            _ => op.ToString().ToLowerInvariant(),
        };

        /// <summary>
        /// NumPy tuple repr for shapes in ufunc error texts: () / (4,) / (2,4).
        /// </summary>
        private static string NumPyShapeRepr(Shape s)
        {
            var dims = s.dimensions;
            if (dims.Length == 0) return "()";
            if (dims.Length == 1) return string.Create(CultureInfo.InvariantCulture, $"({dims[0]},)");
            return $"({string.Join(",", Array.ConvertAll(dims, d => d.ToString(CultureInfo.InvariantCulture)))})";
        }

        /// <summary>
        /// NumPy requires the where mask to be exactly bool — its converter
        /// casts with the 'safe' rule, and only bool→bool passes
        /// (_wheremask_converter, ufunc_object.c:580). Error text verbatim.
        /// Shared by the elementwise ufuncs and every reduction's <c>where=</c>
        /// (<see cref="ReductionArguments"/>), which use the same converter.
        /// </summary>
        /// <param name="where">The caller's mask, or <c>null</c> for NumPy's <c>where=True</c>.</param>
        /// <exception cref="ArgumentException"><paramref name="where"/> is not a bool array. NumPy raises
        /// <c>TypeError</c>; the house type for this check is <see cref="ArgumentException"/>, with NumPy's text:
        /// "Cannot cast array data from …" for an array, "Cannot cast scalar from …" for a 0-d array
        /// (PyArray_FromAny reports a 0-d source as a scalar; probed 2.4.2 with <c>np.array(1)</c>).</exception>
        internal static void ValidateWhereMask(NDArray? where)
        {
            if (where is null || where.typecode == NPTypeCode.Boolean)
                return;
            // A string mask is named by its descriptor (dtype('<U2'), dtype('S2')), as NumPy names it; its storage lane
            // has no NumPy name. Every other dtype keeps the lane name the numeric texts have always used.
            string from = where.typecode == NPTypeCode.String
                ? where.dtype.ToString(true)
                : $"dtype('{where.typecode.AsNumpyDtypeName()}')";
            throw new ArgumentException(
                $"Cannot cast {(where.ndim == 0 ? "scalar" : "array data")} from {from} " +
                "to dtype('bool') according to the rule 'safe'");
        }

        /// <summary>
        /// out must be reachable from the loop result dtype under <paramref name="casting"/>
        /// (NumPy's default ufunc rule is same_kind; np.evaluate's <c>casting=</c> keyword can
        /// tighten it to safe/equiv/no or loosen it to unsafe). Error text verbatim
        /// (UFuncTypeError in NumPy), naming the rule that failed.
        /// </summary>
        /// <param name="resultType">The computed (loop) result dtype the write must cast FROM.</param>
        /// <param name="outType">The caller <c>out=</c> dtype the write must cast TO.</param>
        /// <param name="ufuncName">The ufunc name for the message ("evaluate" for the fused path).</param>
        /// <param name="casting">The cast rule to enforce; defaults to NumPy's ufunc <c>same_kind</c>.</param>
        /// <param name="nin">The ufunc's input count (2 by default): the output's operand index NumPy reports as
        ///     <see cref="UFuncOutputCastingError.out_i"/> (it does not print for a single-output ufunc).</param>
        /// <param name="outDescriptor">The actual output dtype when its byte order must appear in the error.</param>
        /// <exception cref="UFuncOutputCastingError"><paramref name="resultType"/> is not castable to
        ///     <paramref name="outType"/> under <paramref name="casting"/> (NumPy's text, Char and Decimal named by the
        ///     NumPy dtype they stand in for).</exception>
        /// <remarks>Internal (not private) because a composition that writes a ufunc result back into an operand the way
        ///     NumPy's in-place operator does (<c>np.cov</c>'s <c>X -= avg[:, None]</c>) refuses with the same rule and
        ///     text.</remarks>
        internal static void ValidateOutCast(NPTypeCode resultType, NPTypeCode outType, string ufuncName,
            NPY_CASTING casting = NPY_CASTING.NPY_SAME_KIND_CASTING, int nin = 2, DType? outDescriptor = null)
        {
            if (resultType == outType)
                return;
            if (NDIterCasting.CanCast(resultType, outType, casting))
                return;
            throw new UFuncOutputCastingError(ufuncName, 1, DTypeCasting.CastingToString(casting),
                resultType.AsNumpyDescr(), outDescriptor is { isnative: false } ? outDescriptor : outType.AsNumpyDescr(), nin);
        }

        /// <summary>
        /// An explicit dtype= request makes the loop run in that dtype, so each
        /// input must be reachable from its own dtype by a same_kind cast —
        /// NumPy's loop resolution rule (UFuncTypeError, probed 2.4.2:
        /// negative(f64, dtype=i32) → "Cannot cast ufunc 'negative' input from
        /// dtype('float64') to dtype('int32') with casting rule 'same_kind'").
        /// The unary error names no input index; the binary one does
        /// ("input 0" / "input 1", probed via floor_divide).
        /// </summary>
        /// <param name="inputType">The input's dtype.</param>
        /// <param name="loopType">The requested loop dtype.</param>
        /// <param name="ufuncName">The ufunc's name.</param>
        /// <exception cref="UFuncInputCastingError">The input does not reach the loop by a same_kind cast.</exception>
        private static void ValidateUnaryInputCast(NPTypeCode inputType, NPTypeCode loopType, string ufuncName)
        {
            if (inputType == loopType)
                return;
            if (NDIterCasting.CanCast(inputType, loopType, NPY_CASTING.NPY_SAME_KIND_CASTING))
                return;
            throw new UFuncInputCastingError(ufuncName, 1, "same_kind", inputType.AsNumpyDescr(), loopType.AsNumpyDescr(), 0);
        }

        /// <summary>
        /// Comparison/predicate ufuncs have bool-output loops ONLY: a dtype=
        /// request other than bool has no loop to select — NumPy raises the
        /// no-loop TypeError (probed 2.4.2: equal(a,b,dtype=f64/i32) and
        /// isnan(x,dtype=f64) raise; dtype=bool is a legal no-op). With a
        /// <c>StringDType</c> operand the refusal is the new-style dispatcher's,
        /// which names the operands' classes and the requested one
        /// (<c>ufunc 'equal' did not contain a loop with signature matching types
        /// (StringDType, StringDType) -&gt; Float64DType</c>); legacy operands keep
        /// the type resolver's "No loop matching ..." text.
        /// </summary>
        /// <param name="dtype">The resolved dtype= request, or null.</param>
        /// <param name="ufuncName">The ufunc NumPy names.</param>
        /// <param name="x1">The first operand, or null (a caller that predates the StringDType words).</param>
        /// <param name="x2">The second operand, or null (a unary ufunc).</param>
        /// <exception cref="IncorrectTypeException">A non-bool request over legacy operands.</exception>
        /// <exception cref="TypeError">A non-bool request with a <c>StringDType</c> operand.</exception>
        private static void ValidateBoolLoopDtype(NPTypeCode? dtype, string ufuncName, NDArray x1 = null, NDArray x2 = null)
        {
            if (!dtype.HasValue || dtype.Value == NPTypeCode.Boolean)
                return;
            if (Strings.NDStringUfuncs.IsVString(x1) || Strings.NDStringUfuncs.IsVString(x2))
            {
                // The StringDType loops register with the new-style dispatcher: its refusal prints the operand classes.
                var inputs = x2 is null
                    ? new[] { Strings.NDStringUfuncs.DispatchMeta(x1) }
                    : new[] { Strings.NDStringUfuncs.DispatchMeta(x1), Strings.NDStringUfuncs.DispatchMeta(x2) };
                throw Strings.NDStringUfuncs.VStringNoLoop(ufuncName, inputs, DTypeRegistry.FromTypeCode(dtype.Value));
            }
            throw new IncorrectTypeException(
                $"No loop matching the specified signature and casting was found for ufunc {ufuncName}");
        }

        /// <inheritdoc cref="ValidateUnaryInputCast"/>
        private static void ValidateBinaryInputCasts(NPTypeCode lhsType, NPTypeCode rhsType, NPTypeCode loopType, string ufuncName)
        {
            if (lhsType != loopType && !NDIterCasting.CanCast(lhsType, loopType, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncInputCastingError(ufuncName, 2, "same_kind", lhsType.AsNumpyDescr(), loopType.AsNumpyDescr(), 0);
            if (rhsType != loopType && !NDIterCasting.CanCast(rhsType, loopType, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncInputCastingError(ufuncName, 2, "same_kind", rhsType.AsNumpyDescr(), loopType.AsNumpyDescr(), 1);
        }

        /// <summary>
        /// True when two shapes have the same rank and identical dimensions — the case in
        /// which the ufunc's broadcast and out/where joins are identity transforms, so the
        /// out= routes skip <see cref="Broadcast(Shape, Shape)"/> and <see cref="ResolveUfuncIterationShape"/>
        /// (which allocate and cannot raise there). Strides are irrelevant to that decision:
        /// <see cref="Shape.Equals(Shape)"/>, which the join validates with, compares dims only.
        /// </summary>
        /// <param name="a">The first shape.</param>
        /// <param name="b">The second shape.</param>
        /// <returns>True when the ranks and every dimension agree (two shapes without a dimension array agree).</returns>
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        private static bool SameDims(in Shape a, in Shape b)
        {
            if (a.NDim != b.NDim)
                return false;
            var ad = a.dimensions;
            var bd = b.dimensions;
            if (ad is null || bd is null)
                return ad is null && bd is null;
            for (int i = 0; i < ad.Length; i++)
                if (ad[i] != bd[i])
                    return false;
            return true;
        }

        /// <summary>
        ///     NumPy's operand list in a ufunc's broadcast error: each operand's shape (<see cref="NumPyShapeRepr"/>) and a
        ///     space, in the iterator's operand order — the inputs, then <paramref name="out"/>, then <paramref name="where"/>
        ///     when given. A call without <c>out=</c> lists no output: NumPy's iterator allocates that operand itself.
        /// </summary>
        /// <param name="inputs">The inputs, in operand order.</param>
        /// <param name="out">The <c>out=</c> operand, or null.</param>
        /// <param name="where">The <c>where=</c> mask, or null.</param>
        /// <returns>The shapes, each followed by a space: <c>"(3,4) (5,) (3,4) "</c>.</returns>
        private static string UfuncOperandShapes(NDArray[] inputs, NDArray? @out, NDArray? where)
        {
            string shapes = string.Empty;
            foreach (var inp in inputs)
                shapes += NumPyShapeRepr(inp.Shape) + " ";
            if (@out is not null)
                shapes += NumPyShapeRepr(@out.Shape) + " ";
            if (where is not null)
                shapes += NumPyShapeRepr(where.Shape) + " ";
            return shapes;
        }

        /// <summary>
        ///     The layout of a ufunc's fresh result in a call with <c>where=</c> and no <c>out=</c>: NumPy's iterator allocates
        ///     the output by the operands' axis order, the mask voting with the inputs (<see cref="Shape.NpyIterOutputShape"/>;
        ///     probed 2.4.2: <c>np.add(F, F, where=F_mask)</c> and <c>np.sqrt(F, where=row)</c> are F-contiguous,
        ///     <c>np.add(F, F, where=C_mask)</c> and <c>np.add(F, C, where=F_mask)</c> are C, a permuted operand's order is
        ///     kept). Unmasked paths that may allocate through the iterator request the same input order.
        /// </summary>
        /// <param name="iterShape">The iteration shape (the inputs, out= and where= joined), in C order.</param>
        /// <param name="first">The first input's shape.</param>
        /// <param name="second">The second input's shape, or null for a unary ufunc.</param>
        /// <param name="where">The mask, or null.</param>
        /// <param name="preserveInputOrder">Whether the unmasked path also allocates in the inputs' K order.</param>
        /// <returns>The fresh result's shape in iteration order.</returns>
        /// <remarks>
        ///     Only the layout changes, never a value: the kernels walk the result through its strides like any operand.
        ///     A result of fewer than two axes has one layout, so it skips the vote (and its allocation of a strides
        ///     array).
        /// </remarks>
        private static Shape WhereResultShape(Shape iterShape, Shape first, Shape? second, NDArray? where,
            bool preserveInputOrder = false)
        {
            if (iterShape.NDim < 2)
                return iterShape;
            if (where is null)
            {
                if (!preserveInputOrder || (IsKOrderCVoter(first) && (second is null || IsKOrderCVoter(second.Value))))
                    return iterShape;
                long[] dimensions = (long[])iterShape.dimensions.Clone();
                return second is { } other
                    ? Shape.NpyIterOutputShape(dimensions, new[] { first, other })
                    : Shape.NpyIterOutputShape(dimensions, new ReadOnlySpan<Shape>(in first));
            }
            // The vote adopts the dims array it is given; a clone keeps it apart from the iteration shape's, which may
            // be an operand's own.
            var dims = (long[])iterShape.dimensions.Clone();
            return second is { } s
                ? Shape.NpyIterOutputShape(dims, new[] { first, s, where.Shape })
                : Shape.NpyIterOutputShape(dims, new[] { first, where.Shape });
        }

        /// <summary>
        ///     The broadcast of a binary ufunc's two inputs in a call with <c>out=</c> or <c>where=</c>. NumPy broadcasts every
        ///     iterator operand at once, so its error lists all of them: the inputs, then <paramref name="out"/> and
        ///     <paramref name="where"/> when given (probed 2.4.2: <c>np.power(ones(3), ones(4), out=empty(3))</c> is
        ///     "operands could not be broadcast together with shapes (3,) (4,) (3,) "). The engine's two-shape
        ///     <see cref="Broadcast(Shape, Shape)"/> lists the inputs only, which is NumPy's text for a call without them.
        /// </summary>
        /// <param name="lhs">The first input.</param>
        /// <param name="rhs">The second input.</param>
        /// <param name="out">The <c>out=</c> operand, or null.</param>
        /// <param name="where">The <c>where=</c> mask, or null.</param>
        /// <returns>The two inputs' broadcast shapes, as <see cref="Broadcast(Shape, Shape)"/> returns them.</returns>
        /// <exception cref="IncorrectShapeException">The inputs do not broadcast together (NumPy's ValueError; the house
        ///     type of an input broadcast failure, as <see cref="Broadcast(Shape, Shape)"/> raises it).</exception>
        /// <remarks>The try/catch costs nothing on the success path; it only unwinds when the broadcast fails.</remarks>
        private static (Shape LeftShape, Shape RightShape) BroadcastUfuncInputs(NDArray lhs, NDArray rhs, NDArray? @out,
            NDArray? where)
        {
            try
            {
                return Shape.Broadcast(lhs.Shape, rhs.Shape);
            }
            catch (IncorrectShapeException e)
            {
                throw new IncorrectShapeException(
                    $"operands could not be broadcast together with shapes {UfuncOperandShapes(new[] { lhs, rhs }, @out, where)}", e);
            }
        }

        /// <summary>
        ///     The iteration (= output) shape of a ufunc call with <c>out=</c> and / or <c>where=</c>, in the two phases of
        ///     NumPy's iterator (<c>npyiter_fill_axisdata</c>) and with its texts:
        ///     <list type="number">
        ///         <item>Every operand broadcasts together: the inputs (joined into <paramref name="inputBroadcast"/>), then
        ///         <paramref name="out"/>, then <paramref name="where"/>. Inputs may broadcast UP to out's shape, and the mask
        ///         joins the shape even without an out (<c>np.add((4,), (4,), where=(2,4)-mask)</c> is (2,4)). A failure lists
        ///         every operand's shape, trailing space included: "operands could not be broadcast together with shapes
        ///         (4,) (4,) (5,) ".</item>
        ///         <item>An output is never stretched to the joint shape: "non-broadcastable output operand with shape (1,)
        ///         doesn't match the broadcast shape (4,)", naming the joint shape (a mask's extra axes included).</item>
        ///     </list>
        /// </summary>
        /// <param name="inputBroadcast">The inputs' broadcast shape. The caller computes it, and its own failure lists every
        ///     operand too (<see cref="BroadcastUfuncInputs"/>).</param>
        /// <param name="inputs">The inputs, for the error text.</param>
        /// <param name="out">The <c>out=</c> operand, or null.</param>
        /// <param name="where">The <c>where=</c> mask, or null.</param>
        /// <returns>The joint shape: out's dimensions when an out is given. It may be an operand's own shape (strides
        ///     included), so a caller allocating from it takes <see cref="Shape.Clean"/> first.</returns>
        /// <exception cref="ArgumentException">An operand that does not broadcast with the others, or an out that would be
        ///     stretched (NumPy's ValueError texts; ArgumentException is the house type of these two checks).</exception>
        /// <remarks>
        ///     The phase order shows only when both checks would fail: an out that would be stretched next to a mask that
        ///     broadcasts with nothing reports the broadcast (probed 2.4.2: <c>np.add(ones((3,4)), ones((3,4)),
        ///     out=zeros(4), where=ones(5, bool))</c> lists all four shapes). Checking the stretch before the mask joined
        ///     reported the stretch there, and an out-join failure left the mask out of the list.
        /// </remarks>
        private static Shape ResolveUfuncIterationShape(
            Shape inputBroadcast, NDArray[] inputs, NDArray? @out, NDArray? where)
        {
            // Phase 1: the joint broadcast. ResolveReturnShape is the pairwise broadcast, so folding out= and then the mask
            // into the inputs' shape is the N-way broadcast NumPy's iterator computes.
            Shape full = inputBroadcast;
            try
            {
                if (@out is not null)
                    full = Shape.ResolveReturnShape(full, @out.Shape);
                if (where is not null)
                    full = Shape.ResolveReturnShape(full, where.Shape);
            }
            catch (Exception e)
            {
                throw new ArgumentException(
                    $"operands could not be broadcast together with shapes {UfuncOperandShapes(inputs, @out, where)}", e);
            }

            // Phase 2: an output operand may not be stretched (NumPy's iterator flags it NO_BROADCAST), so the joint shape
            // must be out's own dimensions.
            if (@out is not null && !full.Equals(@out.Shape))
                throw new ArgumentException(
                    $"non-broadcastable output operand with shape {NumPyShapeRepr(@out.Shape)} " +
                    $"doesn't match the broadcast shape {NumPyShapeRepr(full)}");

            return full;
        }

        /// <summary>
        ///     A numeric ufunc whose <c>out=</c> is TEXT (no input is text): NumPy runs the numeric loop and its output cast
        ///     writes each result as the loop dtype's scalar <c>str()</c>, cut to <paramref name="out"/>'s width
        ///     (<c>np.add(f8, f8, out=U5)</c> is <c>['2.0', '5.5']</c>, <c>np.equal(..., out=U1)</c> is <c>['T', 'F']</c>,
        ///     probed against NumPy 2.4.2). The loop result is computed into a fresh array and copied into
        ///     <paramref name="out"/> under the mask (<see cref="Strings.NDStringArithmetic.CastInto"/>).
        /// </summary>
        /// <param name="ufunc">NumPy's ufunc name (quoted by the cast refusal).</param>
        /// <param name="loop">The loop's output dtype.</param>
        /// <param name="inputBroadcast">The inputs' broadcast shape.</param>
        /// <param name="inputs">The inputs (for NumPy's broadcast error text).</param>
        /// <param name="out">The text output (writeable; checked by the caller).</param>
        /// <param name="where">The bool mask (checked by the caller), or null.</param>
        /// <param name="compute">Computes the loop result without <c>out=</c>, under the given mask (a fresh array whose
        ///     masked-off slots are left uninitialized — the masked copy never reads them).</param>
        /// <returns><paramref name="out"/> itself.</returns>
        /// <exception cref="TypeError">The loop dtype does not cast to <paramref name="out"/> under same_kind (NumPy's
        ///     <c>Cannot cast ufunc 'add' output from dtype('float64') to dtype('&lt;U5') …</c>).</exception>
        /// <exception cref="ArgumentException">The operands do not broadcast into <paramref name="out"/> (NumPy's
        ///     texts).</exception>
        /// <exception cref="ValueError">With <paramref name="where"/>: an element of <paramref name="out"/> that does not
        ///     parse into the loop dtype (see the remarks).</exception>
        /// <exception cref="OverflowError">With <paramref name="where"/>: an integer text of <paramref name="out"/> outside
        ///     an integer loop dtype.</exception>
        /// <remarks>
        ///     NumPy's checks come in its order: the output cast (while it resolves the loop), the broadcast (NpyIter), then
        ///     the loop. With <c>where=</c> NumPy's out operand is READWRITE, so its buffered iteration first casts the out's
        ///     CURRENT text into the loop dtype — a parse of every element, masked-off ones included
        ///     (<c>np.sqrt(f8, out=['4', 'x'], where=[True, False])</c> raises <c>could not convert string to float:
        ///     np.str_('x')</c>; a bool loop reads the text's truth, which never fails) — and writes back only the selected
        ///     elements (a masked-off <c>'8'</c> stays <c>'8'</c>). The parse runs here for its errors only, before the loop.
        ///     NumPy does this per buffer of <c>np.getbufsize()</c> elements, so a parse error past the first buffer leaves
        ///     the earlier buffers written there; here nothing is written (a difference only an out of more than 8,192
        ///     elements with an unparsable element can show).
        /// </remarks>
        private static NDArray IntoTextOut(string ufunc, NPTypeCode loop, Shape inputBroadcast, NDArray[] inputs,
            NDArray @out, NDArray where, Func<NDArray, NDArray> compute)
        {
            ThrowIfTextOutCastFails(ufunc, 1, inputs.Length, loop, @out);
            ResolveUfuncIterationShape(inputBroadcast.Clean(), inputs, @out, where);
            ReadMaskedTextOut(@out, loop, where);
            return Strings.NDStringArithmetic.CastInto(@out, where, () => compute(where));
        }

        /// <summary>
        ///     The output-cast check of a ufunc loop into a TEXT <c>out=</c>, by descriptor (the string storage lane alone
        ///     carries no width or class): NumPy's <c>validate_casting</c> under same_kind.
        /// </summary>
        /// <param name="ufunc">NumPy's ufunc name.</param>
        /// <param name="nout">The ufunc's output count: NumPy prints the output's operand index only when it is not 1
        ///     (<c>output</c> for a single-output ufunc, <c>output 1</c> / <c>output 2</c> for <c>modf</c>).</param>
        /// <param name="outIndex">The output's operand index (after the inputs): NumPy's <c>out_i</c>.</param>
        /// <param name="loop">The loop's output dtype.</param>
        /// <param name="out">The text output.</param>
        /// <exception cref="UFuncOutputCastingError">The cast is not same_kind (NumPy's text; every number → text cast
        ///     NumPy has is same_kind, so this guards the contract rather than a reachable case).</exception>
        private static void ThrowIfTextOutCastFails(string ufunc, int nout, int outIndex, NPTypeCode loop, NDArray @out)
        {
            DType loopDescr = loop;
            if (!DTypeCasting.CanCastTypeTo(loopDescr, @out.dtype, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncOutputCastingError(ufunc, nout, "same_kind", loopDescr, @out.dtype, outIndex);
        }

        /// <summary>
        ///     The first buffer fill of a TEXT <c>out=</c> under <c>where=</c>: NumPy's masked out operand is READWRITE, so
        ///     its buffered iteration casts the out's current text into the loop dtype before the loop runs — a parse of
        ///     every element, masked-off ones included (a bool loop reads the text's truth, which never fails). The parsed
        ///     values are never used (a selected slot is overwritten, a masked-off one keeps its text); only the errors are.
        /// </summary>
        /// <param name="out">The text output, or null (nothing to read).</param>
        /// <param name="loop">The loop's output dtype.</param>
        /// <param name="where">The mask, or null (no mask: the out is WRITEONLY and never read).</param>
        /// <exception cref="ValueError">An element that does not parse into <paramref name="loop"/>
        ///     (<c>could not convert string to float: np.str_('x')</c>).</exception>
        /// <exception cref="OverflowError">An integer text outside an integer <paramref name="loop"/>.</exception>
        /// <remarks>NumPy reads per buffer of <c>np.getbufsize()</c> elements, so an unparsable element past the first
        ///     buffer is reported after the earlier buffers were written; here the whole out is read before anything is
        ///     written (the difference needs an out of more than 8,192 elements with an unparsable one).</remarks>
        private static void ReadMaskedTextOut(NDArray @out, NPTypeCode loop, NDArray where)
        {
            if (where is null || @out is null || @out.typecode != NPTypeCode.String)
                return;
            using var read = @out.astype((DType)loop);
        }

        /// <summary>
        ///     The output-cast check of one output of a multi-output ufunc, numbered as NumPy numbers it (<c>"output 1"</c>,
        ///     <c>"output 2"</c>), by descriptor for a text output.
        /// </summary>
        /// <param name="ufunc">NumPy's ufunc name.</param>
        /// <param name="position">The output's position (1-based, after the inputs: NumPy's operand index).</param>
        /// <param name="loop">The loop's dtype for this output.</param>
        /// <param name="out">The provided output.</param>
        /// <exception cref="UFuncOutputCastingError">The cast is not same_kind (NumPy's text).</exception>
        private static void ValidateNumberedOutCast(string ufunc, int position, NPTypeCode loop, NDArray @out)
        {
            // Every caller is a two-output ufunc (divmod, frexp): NumPy prints the operand index.
            if (@out.typecode == NPTypeCode.String)
            {
                ThrowIfTextOutCastFails(ufunc, 2, position, loop, @out);
                return;
            }
            if (loop == @out.typecode || NDIterCasting.CanCast(loop, @out.typecode, NPY_CASTING.NPY_SAME_KIND_CASTING))
                return;
            throw new UFuncOutputCastingError(ufunc, 2, "same_kind", loop.AsNumpyDescr(), @out.typecode.AsNumpyDescr(), position);
        }

        // =====================================================================
        // Binary ufunc with out/where
        // =====================================================================

        /// <summary>
        /// Run <c>op(lhs, rhs)</c> into <paramref name="@out"/> (or a fresh
        /// uninitialized result when only <paramref name="where"/> was given),
        /// optionally write-masked by <paramref name="where"/>. The kernel
        /// bodies and cache keys are identical to
        /// <see cref="TryExecuteBinaryOpViaNDIter"/> — the routes share
        /// compiled kernels; only the iterator wiring differs (provided
        /// output operand, optional trailing ARRAYMASK, buffered cast when
        /// out's dtype differs from the loop dtype).
        /// </summary>
        /// <param name="lhs">The first input.</param>
        /// <param name="rhs">The second input.</param>
        /// <param name="op">The binary operation.</param>
        /// <param name="lhsType">The first input's dtype.</param>
        /// <param name="rhsType">The second input's dtype.</param>
        /// <param name="resultType">The loop's output dtype.</param>
        /// <param name="out">The provided output, or null (a fresh result); a TEXT output receives the loop's results
        ///     formatted as text (<see cref="IntoTextOut"/>).</param>
        /// <param name="where">The bool write mask, or null.</param>
        /// <returns><paramref name="out"/> itself, or the fresh result.</returns>
        /// <exception cref="INumSharpException">A read-only <paramref name="out"/>: NumPy's ValueError "output array is
        ///     read-only", raised first (<see cref="NumSharpException.ThrowIfNotWriteable"/>).</exception>
        /// <exception cref="TypeError">A loop dtype <paramref name="out"/> cannot hold under same_kind (NumPy's
        ///     UFuncTypeError text).</exception>
        /// <exception cref="ArgumentException">A non-bool <paramref name="where"/>, or operands that do not broadcast
        ///     into <paramref name="out"/> (NumPy's texts).</exception>
        /// <exception cref="ValueError">A text <paramref name="out"/> under <paramref name="where"/> whose current text does
        ///     not parse into the loop dtype.</exception>
        private unsafe NDArray ExecuteBinaryUfuncInto(
            NDArray lhs, NDArray rhs, BinaryOp op,
            NPTypeCode lhsType, NPTypeCode rhsType, NPTypeCode resultType,
            NDArray? @out, NDArray? where, bool hasComplex64 = false, bool integerPowerError = false)
        {
            // A read-only out is rejected FIRST — NumPy reports "output array is read-only"
            // ahead of any where/cast/shape error (probed 2.4.2: the message wins even when the
            // cast or shape is also invalid). The kernel writes @out.Address directly, bypassing
            // the guarded setters, so without this an in-place ufunc corrupts a non-writeable
            // target (a broadcast view, a read-only mmap('r') array, or a foreign read-only buffer).
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");

            ValidateWhereMask(where);

            string name = UfuncName(op);
            // A text out= (no input is text — the string guard answered those): the numeric loop's results formatted into it.
            if (@out is not null && @out.typecode == NPTypeCode.String)
                return IntoTextOut(name, resultType, BroadcastUfuncInputs(lhs, rhs, @out, where).LeftShape, new[] { lhs, rhs },
                    @out, where, w => ExecuteBinaryUfuncInto(lhs, rhs, op, lhsType, rhsType, resultType, null, w,
                        hasComplex64, integerPowerError));
            if (@out is not null)
                ValidateOutCast(resultType, @out.typecode, name, outDescriptor: @out.dtype);

            NDArray target;
            if (@out is not null && where is null && SameDims(lhs.Shape, rhs.Shape) && SameDims(lhs.Shape, @out.Shape))
            {
                // Identical dims on every operand (np.add(a, b, out=o), the hottest out= call):
                // the input broadcast and the out join are identity transforms that cannot
                // raise, so skip them — measured ~55 ns and two Shape allocations per call,
                // more than the iterator's own construction after the single-block change.
                target = @out;
            }
            else
            {
                // Inputs broadcast first (a failure lists every operand, out= and where= included, as NumPy's iterator
                // does), then out/where join per NumPy.
                var (leftShape, rightShape) = BroadcastUfuncInputs(lhs, rhs, @out, where);
                var iterShape = ResolveUfuncIterationShape(
                    leftShape.Clean(), new[] { lhs, rhs }, @out, where);

                // NumPy: 'where' without 'out' leaves unmasked slots uninitialized
                // (it warns; values are unobservable). fillZeros:false matches.
                // The fresh result takes NumPy's ufunc output layout: the inputs and the mask vote
                // (NpyIter's allocation; two F inputs under an F mask stay F, one C operand makes it C).
                target = @out ?? NewArray(resultType, hasComplex64 && where is null
                    ? Shape.UfuncOutputShape((long[])iterShape.dimensions.Clone(), new[] { lhs.Shape, rhs.Shape },
                        TrivialLoopLaysOut(lhs, rhs, lhsType != resultType, rhsType != resultType, out _))
                    : WhereResultShape(iterShape.Clean(), lhs.Shape, rhs.Shape, where, preserveInputOrder: true), false);
            }

            if (target.size == 0)
                return target;

            if (integerPowerError)
            {
                try
                {
                    RunIntegerPowerUntilError(lhs, rhs, target, resultType, where);
                    return target;
                }
                catch
                {
                    if (@out is null)
                        target.Dispose();
                    throw;
                }
            }

            if (hasComplex64)
            {
                RunComplexBinary(lhs, rhs, target, op, resultType, where);
                return target;
            }

            // Kernel bodies — exactly the Tier-3B route's (shared cache).
            bool sameDtype = lhsType == rhsType && lhsType == resultType;
            bool simdViable = sameDtype
                              && DirectILKernelGenerator.CanUseSimdBinary(op, resultType);

            // NumPy's elementwise NaN operand order (float add/multiply keep the SECOND operand's NaN when both are
            // NaN): see DirectILKernelGenerator.NaNOperandOrder.cs.
            Action<ILGenerator> scalarBody;
            if (sameDtype)
            {
                // The one definition every caller of this kernel key shares (DefaultEngine.SameDtypeBinaryScalarBody).
                scalarBody = SameDtypeBinaryScalarBody(op, resultType);
            }
            else
            {
                NPTypeCode capLhs = lhsType, capRhs = rhsType, capRes = resultType;
                BinaryOp capOp = op;
                scalarBody = il => EmitMixedScalarBody(il, capLhs, capRhs, capRes, capOp);
            }

            // Shifts are excluded from CanUseSimdBinary (CanUseSimdForOp lists no shift), so simdViable is
            // false for them — but the same-dtype case has a per-lane VARIABLE shift kernel
            // (EmitShiftVectorBody, the one ExecuteShiftViaNDIter drives). Supply it here too so the hot
            // out= / where= shift path vectorizes instead of falling to the scalar body (the count operand
            // is broadcast or an array; a variable shift covers both, and the overflow rule is baked in).
            bool shiftSimd = sameDtype && (op == BinaryOp.LeftShift || op == BinaryOp.RightShift)
                             && DirectILKernelGenerator.ShiftVariableSupported(resultType, op == BinaryOp.LeftShift);
            Action<ILGenerator>? vectorBody = simdViable
                ? SameDtypeBinaryVectorBody(op, resultType)
                : shiftSimd
                    ? il => DirectILKernelGenerator.EmitShiftVectorBody(il, resultType, op == BinaryOp.LeftShift)
                    : null;

            // Packed key (no per-call string): npy_binop_{op}_{lhsType}_{rhsType}_{resultType}.
            var cacheKey = InnerLoopKernelKey.Binary(op, lhsType, rhsType, resultType);

            // Iterator config. A dtype-mismatched out becomes a CAST operand:
            // the kernel writes the loop dtype into its buffer and the buffer
            // write-back casts to the array (NDIterBufferManager); casting was already
            // validated as same_kind above, so the iterator runs UNSAFE exactly
            // like NumPy (loop dtypes are resolved by then; ufunc_object.c
            // passes the user casting to the iterator the same way).
            bool outNeedsCast = target.typecode != resultType;
            var globalFlags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
            var casting = NPY_CASTING.NPY_SAFE_CASTING;
            if (outNeedsCast)
            {
                globalFlags |= NDIterGlobalFlags.BUFFERED
                             | NDIterGlobalFlags.GROWINNER
                             | NDIterGlobalFlags.DELAY_BUFALLOC;
                casting = NPY_CASTING.NPY_UNSAFE_CASTING;
            }

            const NDIterPerOpFlags Elw = NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;

            if (where is null)
            {
                NPTypeCode[]? opDtypes = outNeedsCast
                    ? new[] { lhsType, rhsType, resultType }
                    : null;

                using NDIterRef iter = NDIterRef.UfuncNew(
                    3, new[] { lhs, rhs, target },
                    globalFlags, NPY_ORDER.NPY_CORDER, casting,
                    s_ufuncBinaryOutFlags,
                    opDtypes);

                // How NumPy would split this iteration into inner-loop calls (read only when a float add/multiply's
                // broadcast operand is NaN); the struct outlives the call below.
                BroadcastNaNRule nanRule = NumPyBroadcastNaNRule(op, lhsType, rhsType, resultType, target.typecode,
                    lhs.size, rhs.size, masked: false, iter.NDim, iter.HasNegPerm, iter.GetInnerStrideArray());
                iter.ExecuteElementWiseBinary(lhsType, rhsType, resultType, scalarBody, vectorBody, cacheKey, &nanRule);
            }
            else
            {
                // NumPy ufunc masked execution (ufunc_object.c:2190-2226):
                // wheremask appended as op[nop], outputs WRITEMASKED, the
                // masked inner loop runs the unmasked kernel per mask-true run
                // (ForEach's masked driver).
                NPTypeCode[]? opDtypes = outNeedsCast
                    ? new[] { lhsType, rhsType, resultType, NPTypeCode.Empty }
                    : null;

                using NDIterRef iter = NDIterRef.UfuncNew(
                    4, new[] { lhs, rhs, target, where },
                    globalFlags, NPY_ORDER.NPY_CORDER, casting,
                    s_ufuncBinaryOutMaskedFlags,
                    opDtypes);

                // NumPy calls the inner loop once per mask-true run; the rule applies per run.
                BroadcastNaNRule nanRule = NumPyBroadcastNaNRule(op, lhsType, rhsType, resultType, target.typecode,
                    lhs.size, rhs.size, masked: true, iter.NDim, iter.HasNegPerm, iter.GetInnerStrideArray());
                iter.ExecuteElementWise(
                    new[] { lhsType, rhsType, resultType }, scalarBody, vectorBody, cacheKey, &nanRule);
            }

            return target;
        }

        // =====================================================================
        // Comparison ufunc with out/where
        // =====================================================================

        /// <summary>
        /// Run a comparison ufunc into <paramref name="@out"/> (or a fresh
        /// bool result when only <paramref name="where"/> was given). The loop
        /// dtype is Boolean: the kernel compares at result_type(lhs, rhs)
        /// INSIDE the body (fused per-element converts — the Wave-4 measured
        /// winner for cheap ops) and emits bool; a non-bool out is a CAST
        /// operand handled by the buffer write-back. bool casts same_kind to
        /// EVERY numeric dtype (probed: less(f8,f8,out=complex128) works,
        /// True→1), so <see cref="ValidateOutCast"/> is structural here.
        /// The scalar body and npy_cmp_* cache key are shared with
        /// <see cref="TryExecuteComparisonOpViaNDIter"/> (same compiled
        /// kernels) and the flag arrays are the binary configs (identical
        /// operand layout) — no new statics. No F-layout post-step: NumPy
        /// returns the provided out untouched (reference identity).
        /// </summary>
        /// <param name="lhs">The first input.</param>
        /// <param name="rhs">The second input.</param>
        /// <param name="op">The comparison.</param>
        /// <param name="lhsType">The first input's dtype.</param>
        /// <param name="rhsType">The second input's dtype.</param>
        /// <param name="out">The provided output, or null (a fresh result); a TEXT output receives the loop's results
        ///     formatted as text (<see cref="IntoTextOut"/>).</param>
        /// <param name="where">The bool write mask, or null.</param>
        /// <returns><paramref name="out"/> itself, or the fresh result.</returns>
        /// <exception cref="INumSharpException">A read-only <paramref name="out"/>: NumPy's ValueError "output array is
        ///     read-only", raised first (<see cref="NumSharpException.ThrowIfNotWriteable"/>).</exception>
        /// <exception cref="TypeError">A loop dtype <paramref name="out"/> cannot hold under same_kind (NumPy's
        ///     UFuncTypeError text).</exception>
        /// <exception cref="ArgumentException">A non-bool <paramref name="where"/>, or operands that do not broadcast
        ///     into <paramref name="out"/> (NumPy's texts).</exception>
        /// <exception cref="ValueError">A text <paramref name="out"/> under <paramref name="where"/> whose current text does
        ///     not parse into the loop dtype.</exception>
        private unsafe NDArray ExecuteComparisonUfuncInto(
            NDArray lhs, NDArray rhs, ComparisonOp op,
            NPTypeCode lhsType, NPTypeCode rhsType,
            NDArray? @out, NDArray? where)
        {
            // Read-only out is rejected before where/cast/shape (see the binary path).
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");

            ValidateWhereMask(where);

            string name = UfuncName(op);
            // A text out= (no input is text): the bools formatted into it ('True' / 'False', cut to its width).
            if (@out is not null && @out.typecode == NPTypeCode.String)
                return IntoTextOut(name, NPTypeCode.Boolean, BroadcastUfuncInputs(lhs, rhs, @out, where).LeftShape,
                    new[] { lhs, rhs }, @out, where, w => ExecuteComparisonUfuncInto(lhs, rhs, op, lhsType, rhsType, null, w));
            if (@out is not null)
                ValidateOutCast(NPTypeCode.Boolean, @out.typecode, name, outDescriptor: @out.dtype);

            NDArray target;
            if (@out is not null && where is null && SameDims(lhs.Shape, rhs.Shape) && SameDims(lhs.Shape, @out.Shape))
            {
                // Identical dims everywhere: broadcast + out join are identity (see the binary route).
                target = @out;
            }
            else
            {
                // A failure lists every operand (see the binary route).
                var (leftShape, _) = BroadcastUfuncInputs(lhs, rhs, @out, where);
                var iterShape = ResolveUfuncIterationShape(
                    leftShape.Clean(), new[] { lhs, rhs }, @out, where);

                // 'where' without 'out': unmasked slots stay uninitialized
                // (NumPy warns; values are unobservable garbage). The layout is NumPy's (see the binary route).
                target = @out ?? NewArray(NPTypeCode.Boolean,
                    WhereResultShape(iterShape.Clean(), lhs.Shape, rhs.Shape, where, preserveInputOrder: true), false);
            }

            if (target.size == 0)
                return target;

            // Comparison computes at the NumPy common dtype inside the kernel
            // (probed A3: greater(i8 2^53+1, f8 2^53) → False, equal → True —
            // both operands cast to f64 first). The rule is the bare route's, so an
            // int64 / uint64 pair compares EXACTLY at Decimal here too (NumPy's qQ / Qq
            // loops): the plain promotion compared it at float64, so
            // equal(int64 2^53+1, uint64 2^53, out=o) was True where NumPy says False.
            var comparisonType = ComparisonKernelKey.GetComparisonType(lhsType, rhsType);

            NPTypeCode capLhs = lhsType, capRhs = rhsType, capCmp = comparisonType;
            ComparisonOp capOp = op;
            Action<ILGenerator> scalarBody = il =>
            {
                if (capLhs == capRhs && capLhs == capCmp)
                {
                    // Same-dtype fast path — no convert pass.
                    DirectILKernelGenerator.EmitComparisonOperation(il, capOp, capCmp);
                }
                else
                {
                    var locRhs = il.DeclareLocal(DirectILKernelGenerator.GetClrType(capRhs));
                    il.Emit(OpCodes.Stloc, locRhs);
                    if (capLhs != capCmp)
                        DirectILKernelGenerator.EmitConvertTo(il, capLhs, capCmp);
                    il.Emit(OpCodes.Ldloc, locRhs);
                    if (capRhs != capCmp)
                        DirectILKernelGenerator.EmitConvertTo(il, capRhs, capCmp);
                    DirectILKernelGenerator.EmitComparisonOperation(il, capOp, capCmp);
                }
            };

            // Vector body intentionally null: bool output breaks the Tier-3B
            // same-dtype invariant (unchanged from the no-out route).
            // Packed key (no per-call string): npy_cmp_{op}_{lhsType}_{rhsType}.
            var cacheKey = InnerLoopKernelKey.Comparison(op, lhsType, rhsType);

            bool outNeedsCast = target.typecode != NPTypeCode.Boolean;
            var globalFlags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
            var casting = NPY_CASTING.NPY_SAFE_CASTING;
            if (outNeedsCast)
            {
                globalFlags |= NDIterGlobalFlags.BUFFERED
                             | NDIterGlobalFlags.GROWINNER
                             | NDIterGlobalFlags.DELAY_BUFALLOC;
                casting = NPY_CASTING.NPY_UNSAFE_CASTING;
            }

            if (where is null)
            {
                NPTypeCode[]? opDtypes = outNeedsCast
                    ? new[] { lhsType, rhsType, NPTypeCode.Boolean }
                    : null;

                using NDIterRef iter = NDIterRef.UfuncNew(
                    3, new[] { lhs, rhs, target },
                    globalFlags, NPY_ORDER.NPY_CORDER, casting,
                    s_ufuncBinaryOutFlags,
                    opDtypes);

                // Chunks long enough for a vector loop go through the comparison run
                // (Backends/Kernels/ComparisonRun.cs): contiguous and one-value operands are read in
                // place, stepped / reversed / other-dtype inputs are staged 8 KB at a time, a strided
                // bool out receives each block through a strided store, and an out of another dtype
                // is filled through the iterator's Boolean buffer. Before it, every one of these ran
                // the per-element kernel below or — same-dtype stepped inputs into a contiguous out —
                // the whole-array kernel's coordinate loop (np.less(f64, f64, out=strided bool) at
                // 100K: 105 us, NumPy 65). Narrow rows and tiny arrays are declined and keep the
                // routes below.
                if (iter.TryExecuteComparisonRun(ComparisonRun.Get(op, lhsType, rhsType)))
                    return target;

                // Same-dtype inputs into a bool out that is contiguous in iteration order:
                // run the whole-array SIMD comparison kernel (Vector.Compare + mask packing —
                // the kernel the no-out route uses for contiguous inputs) through the
                // iterator's post-coalesce strides. Same-dtype only, so the comparison happens
                // in the operands' own dtype exactly as the scalar body's no-convert branch
                // does. Everything else (mixed dtypes, cast out, strided/F out) keeps the
                // Tier-3B scalar body. Measured: np.less(f64, f64, out=bool) at 100K
                // 43.4 µs → SIMD (NumPy 11.4 µs).
                if (!outNeedsCast && lhsType == rhsType && iter.TryExecuteComparison(op))
                    return target;

                iter.ExecuteElementWiseBinary(lhsType, rhsType, NPTypeCode.Boolean, scalarBody, null, cacheKey);
            }
            else
            {
                NPTypeCode[]? opDtypes = outNeedsCast
                    ? new[] { lhsType, rhsType, NPTypeCode.Boolean, NPTypeCode.Empty }
                    : null;

                using NDIterRef iter = NDIterRef.UfuncNew(
                    4, new[] { lhs, rhs, target, where },
                    globalFlags, NPY_ORDER.NPY_CORDER, casting,
                    s_ufuncBinaryOutMaskedFlags,
                    opDtypes);

                iter.ExecuteElementWise(
                    new[] { lhsType, rhsType, NPTypeCode.Boolean }, scalarBody, null, cacheKey);
            }

            return target;
        }

        // =====================================================================
        // Unary ufunc with out/where
        // =====================================================================

        /// <summary>
        /// Run <c>op(nd)</c> into <paramref name="@out"/> (or a fresh
        /// uninitialized result when only <paramref name="where"/> was given),
        /// optionally write-masked. Mirrors
        /// <see cref="TryExecuteUnaryOpViaNDIter"/>'s body construction —
        /// including the promoting buffered-cast configuration (Wave 4: the
        /// input is cast to the compute dtype in buffer windows and the
        /// same-dtype SIMD body runs over the buffer), which composes with a
        /// provided out: the out operand simply requests the compute dtype too
        /// and the flush casts (and masks) on write-back.
        /// </summary>
        /// <param name="nd">The input.</param>
        /// <param name="op">The unary operation.</param>
        /// <param name="inputType">The input's dtype.</param>
        /// <param name="outputType">The loop's output dtype.</param>
        /// <param name="out">The provided output, or null (a fresh result); a TEXT output receives the loop's results
        ///     formatted as text (<see cref="IntoTextOut"/>).</param>
        /// <param name="where">The bool write mask, or null.</param>
        /// <returns><paramref name="out"/> itself, or the fresh result.</returns>
        /// <exception cref="INumSharpException">A read-only <paramref name="out"/>: NumPy's ValueError "output array is
        ///     read-only", raised first (<see cref="NumSharpException.ThrowIfNotWriteable"/>).</exception>
        /// <exception cref="TypeError">A loop dtype <paramref name="out"/> cannot hold under same_kind (NumPy's
        ///     UFuncTypeError text).</exception>
        /// <exception cref="ArgumentException">A non-bool <paramref name="where"/>, or operands that do not broadcast
        ///     into <paramref name="out"/> (NumPy's texts).</exception>
        /// <exception cref="ValueError">A text <paramref name="out"/> under <paramref name="where"/> whose current text does
        ///     not parse into the loop dtype.</exception>
        private unsafe NDArray ExecuteUnaryUfuncInto(
            NDArray nd, UnaryOp op,
            NPTypeCode inputType, NPTypeCode outputType,
            NDArray? @out, NDArray? where)
        {
            // Read-only out is rejected before where/cast/shape (see the binary path).
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "output array");

            ValidateWhereMask(where);

            string name = UfuncName(op);
            // A text out= (the input is not text): the numeric loop's results formatted into it.
            if (@out is not null && @out.typecode == NPTypeCode.String)
                return IntoTextOut(name, outputType, nd.Shape, new[] { nd }, @out, where,
                    w => ExecuteUnaryUfuncInto(nd, op, inputType, outputType, null, w));
            if (@out is not null)
                ValidateOutCast(outputType, @out.typecode, name, outDescriptor: @out.dtype);

            NDArray target;
            if (@out is not null && where is null && SameDims(nd.Shape, @out.Shape))
            {
                // Identical dims: the out join is identity (see the binary route).
                target = @out;
            }
            else
            {
                var iterShape = ResolveUfuncIterationShape(
                    nd.Shape.Clean(), new[] { nd }, @out, where);

                // A fresh result under where= takes NumPy's layout (see the binary route).
                target = @out ?? NewArray(outputType,
                    WhereResultShape(iterShape.Clean(), nd.Shape, null, where, preserveInputOrder: true), false);
            }

            if (target.size == 0)
                return target;

            if (where is null && IsClassification(op)
                && (target.Shape.IsContiguous || target.Shape.IsFContiguous))
            {
                // Constants need no reads, so expansion, casting and aliasing are all safe.
                if (HasOnlyFiniteValues(inputType))
                {
                    target.fill(op == UnaryOp.IsFinite);
                    return target;
                }

                // Shapes already broadcast together. Equal counts exclude expansion.
                // A linear bool store must follow the input order and never overwrite
                // unread input bytes (out may be a byte view of the input).
                if (target.typecode == NPTypeCode.Boolean && nd.size == target.size
                    && !nd.Storage.UsesByteStrides && !target.Storage.UsesByteStrides
                    && ((nd.Shape.IsContiguous && target.Shape.IsContiguous)
                        || (nd.Shape.IsFContiguous && target.Shape.IsFContiguous))
                    && DirectILKernelGenerator.Enabled
                    && NDMemOverlap.SolveMayShareMemory(nd, target, 0) == MemOverlap.No
                    && DirectILKernelGenerator.GetDenseClassificationKernel(op, inputType) is { } kernel)
                {
                    RunDenseClassification(kernel, nd, target);
                    return target;
                }
            }

            // Body construction — same decision tree as TryExecuteUnaryOpViaNDIter.
            var key = new UnaryKernelKey(inputType, outputType, op, IsContiguous: true);
            bool simdViable = DirectILKernelGenerator.CanUseUnarySimd(key);

            // A promoted real conjugate has no arithmetic to amortize packing a strided input.
            bool bufferedPromoting = inputType != outputType && op != UnaryOp.Conjugate
                && !UnaryOpReadsInputType(op)
                && !(op == UnaryOp.Abs && inputType == NPTypeCode.Complex)
                && DirectILKernelGenerator.CanUseUnarySimd(
                       new UnaryKernelKey(outputType, outputType, op, IsContiguous: true))
                && DirectILKernelGenerator.TryGetCastKernel(inputType, outputType) != null;

            NPTypeCode capIn = inputType, capOut = outputType;
            UnaryOp capOp = op;
            Action<ILGenerator> scalarBody;
            Action<ILGenerator>? vectorBody;
            InnerLoopKernelKey cacheKey;   // packed key (no per-call string): npy_unop_{op}_{in}_{out}
            if (bufferedPromoting)
            {
                scalarBody = il => DirectILKernelGenerator.EmitUnaryScalarOperation(il, capOp, capOut);
                vectorBody = il => DirectILKernelGenerator.EmitUnaryVectorOperation(il, capOp, capOut);
                cacheKey = InnerLoopKernelKey.Unary(op, outputType, outputType);
            }
            else
            {
                scalarBody = il =>
                {
                    if (UnaryOpReadsInputType(capOp))
                    {
                        DirectILKernelGenerator.EmitUnaryScalarOperation(il, capOp, capIn);
                    }
                    else if (capOp == UnaryOp.Abs && capIn == NPTypeCode.Complex)
                    {
                        il.EmitCall(OpCodes.Call, s_complexAbs, null);
                        if (capOut != NPTypeCode.Double)
                            DirectILKernelGenerator.EmitConvertTo(il, NPTypeCode.Double, capOut);
                    }
                    else
                    {
                        if (capIn != capOut)
                            DirectILKernelGenerator.EmitConvertTo(il, capIn, capOut);
                        DirectILKernelGenerator.EmitUnaryScalarOperation(il, capOp, capOut);
                    }
                };
                vectorBody = simdViable
                    ? il => DirectILKernelGenerator.EmitUnaryVectorOperation(il, capOp, capIn)
                    : null;
                cacheKey = InnerLoopKernelKey.Unary(op, inputType, outputType);
            }

            // Buffering engages when the input promotes (bufferedPromoting) or
            // the out dtype differs from the compute dtype — both are CAST
            // operands handled by the iterator's buffering.
            bool outNeedsCast = target.typecode != outputType;
            var globalFlags = NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.COPY_IF_OVERLAP;
            var casting = NPY_CASTING.NPY_SAFE_CASTING;
            NPTypeCode kernelIn = inputType;
            NPTypeCode[]? opDtypes = null;
            if (bufferedPromoting || outNeedsCast)
            {
                globalFlags |= NDIterGlobalFlags.BUFFERED
                             | NDIterGlobalFlags.GROWINNER
                             | NDIterGlobalFlags.DELAY_BUFALLOC;
                casting = NPY_CASTING.NPY_UNSAFE_CASTING;
                NPTypeCode inRequest = bufferedPromoting ? outputType : inputType;
                kernelIn = bufferedPromoting ? outputType : inputType;
                opDtypes = where is null
                    ? new[] { inRequest, outputType }
                    : new[] { inRequest, outputType, NPTypeCode.Empty };
            }

            const NDIterPerOpFlags Elw = NDIterPerOpFlags.OVERLAP_ASSUME_ELEMENTWISE_PER_OP;

            if (where is null)
            {
                using NDIterRef iter = NDIterRef.UfuncNew(
                    2, new[] { nd, target },
                    globalFlags, NPY_ORDER.NPY_CORDER, casting,
                    s_ufuncUnaryOutFlags,
                    opDtypes);

                iter.ExecuteElementWiseUnary(kernelIn, outputType, scalarBody, vectorBody, cacheKey);
            }
            else
            {
                using NDIterRef iter = NDIterRef.UfuncNew(
                    3, new[] { nd, target, where },
                    globalFlags, NPY_ORDER.NPY_CORDER, casting,
                    s_ufuncUnaryOutMaskedFlags,
                    opDtypes);

                iter.ExecuteElementWise(
                    new[] { kernelIn, outputType }, scalarBody, vectorBody, cacheKey);
            }

            return target;
        }
    }
}
