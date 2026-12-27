// NumPy's numpy/_core/einsumfunc.py (np.einsum's optimize= path, bmm_einsum) as DefaultEngine's Einsum: the argument
// checks, the parse, the view path, then a left-to-right pairwise fold over the matrix products. NumPy's statements call
// np.result_type, np.can_cast, np.copyto, np.diagonal, np.sum, np.transpose, np.reshape, np.matmul, np.multiply,
// np.ascontiguousarray and np.asfortranarray; here they are the dtype layer's, the array object's and the operands'
// engine members. The facade is LinearAlgebra/np.einsum.cs.
//
// Without optimize= NumPy's einsum is another program, c_einsum: ONE loop, out += a * b * c, over an output filled with zeros. What is
// contracted goes through the matrix products here all the same (their speed, and a last bit that differs). Where nothing is summed
// the loop's answer costs nothing more, and PureMultiplication gives it: the zero turns a product of -0.0 into +0.0, complex numbers
// are multiplied with the plain formula, each product rounded, and three float16 numbers in float32, rounded once at the end.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static readonly MethodInfo s_textbookMultiply = typeof(NDComplexMath).GetMethod(nameof(NDComplexMath.TextbookMultiply), BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new MissingMethodException(typeof(NDComplexMath).FullName, nameof(NDComplexMath.TextbookMultiply));

        // array_einsum calls PyArray_Return only without out=. A
        // zero-dimensional contraction may still be a reshaped view,
        // so copy its element just as NumPy copies it into a scalar.
        private static NDArray EinsumReturn(NDArray result)
        {
            if (result.ndim != 0) return result;
            var scalar = NDArray.PyArray_Scalar(result.Storage);
            scalar.TensorEngine = result.TensorEngine;
            GC.KeepAlive(result);
            return scalar;
        }

        // For a 0-D output, bmm_einsum uses matmul exactly when the last two
        // inputs share a non-singleton label. Otherwise it calls multiply.
        // A final step with any other arity goes through c_einsum.
        private static bool EndsWithReshapedProduct(string subscripts, string[] terms, NDArray[] operands,
            EinsumPathPlanner.Directive directive)
        {
            var path = directive.ExplicitPath;
            if (operands.Length == 2 && path is null)
            {
                // The usual inner product needs neither a planner nor label sets.
                for (int i = 0; i < terms[0].Length; i++)
                {
                    if (operands[0].Shape.dimensions[i] == 1) continue;
                    int j = terms[1].IndexOf(terms[0][i]);
                    if (j >= 0 && operands[1].Shape.dimensions[j] != 1) return true;
                }
                return false;
            }

            path ??= EinsumPathPlanner.Compute(subscripts, EinsumPathShapes(operands), directive, pathOnly: true).path;
            if (path.Length == 0 || path[^1].Length != 2) return false;

            // A label present on both sides of the last step must survive every
            // earlier step. Labels eliminated within one side cannot overlap.
            var groups = new List<HashSet<char>>(operands.Length);
            for (int i = 0; i < operands.Length; i++)
            {
                var labels = new HashSet<char>();
                for (int j = 0; j < terms[i].Length; j++)
                    if (operands[i].Shape.dimensions[j] != 1)
                        labels.Add(terms[i][j]);
                groups.Add(labels);
            }
            for (int i = 0; i < path.Length - 1; i++)
            {
                var merged = new HashSet<char>();
                foreach (int index in path[i].OrderByDescending(x => x))
                {
                    int at = index < 0 ? groups.Count + index : index;
                    merged.UnionWith(groups[at]);
                    groups.RemoveAt(at);
                }
                groups.Add(merged);
            }
            return groups[0].Overlaps(groups[1]);
        }

        /// <inheritdoc />
        [NDScoped] // reclaims the cast operands, every pairwise step's terms and products, and the layout copy
        public override NDArray Einsum(string subscripts, NDArray[] operands, NDArray @out = null,
            DType dtype = null, char order = 'K', string casting = "safe", object optimize = null)
        {
            if (subscripts is null)
                throw new ArgumentNullException(nameof(subscripts));

            // NumPy's einsum hands any optimize= but False to einsum_path, whose path_type check runs before c_einsum
            // looks at the operands, order= or casting=.
            EinsumPathPlanner.Directive? directive = RequireOptimize(optimize);

            if (operands is null || operands.Length == 0)
                throw new ValueError(
                    "must specify the einstein sum subscripts string and at least one operand");

            // An explicit path (optimize=['einsum_path', ...] or an EinsumPath): einsum_path builds its contraction list
            // before c_einsum runs, and refuses a path that leaves more than one operand ("Invalid einsum_path is
            // specified: 1 more operands has to be contracted.", a RuntimeError) - so that check, and the planner's own,
            // come before order=, casting= and out=. NumSharp contracts left to right whatever the path says, so only the
            // plan's checks and final result kind are used.
            if (directive is { ExplicitPath: not null } explicitPath)
                EinsumPathPlanner.Compute(subscripts, EinsumPathShapes(operands), explicitPath, pathOnly: true);

            order = Backends.GufuncGuard.RequireOrder(order);   // a lowercase letter is NumPy's too
            Backends.GufuncGuard.RequireCasting(casting);

            // Parse AND validate — rank, ellipsis grammar, operand count, output labels, out='s rank,
            // every diagonal and every label extent. Nothing past this line is reachable by an
            // expression NumPy would reject, and an impossible diagonal is reported here (with NumPy's
            // wording) rather than surfacing later from np.diagonal. The grammar half of the parse is
            // cached by (subscripts, operand ranks), as NumPy caches its own equation parsing.
            var plan = EinsumSubscripts.Bind(subscripts, operands, @out);
            string[] inputTerms = plan.Grammar.InputTerms;
            string outputTerm = plan.Grammar.OutputTerm;

            // THE VIEW PATH — one operand, no out=, nothing summed. NumPy answers with a VIEW of the
            // operand (diagonals + transpose only, get_combined_dims_view), and on this path it
            // ignores order= ENTIRELY and even discards a dtype= request (probed on 2.4.2:
            // einsum('ii->i', a, order='F'/'C') is the same non-contiguous view, and
            // einsum('ii->i', int32, dtype=int64) returns the int32 view). The view is writeable iff
            // the operand is — np.einsum('ii->i', a)[:] = 1 sets a's diagonal — where np.diagonal's
            // contract is read-only, so the WRITEABLE flag is restored here, never in np.diagonal.
            if (plan.SingleOperandView)
            {
                var view = SingleTermEinsum(operands[0], inputTerms[0], outputTerm, operands[0].typecode);

                // Never hand back the operand INSTANCE itself (einsum('ij->ij', a)): NumPy returns a
                // distinct view object, and returning `a` would let e.g. result.resize() mutate the
                // operand where NumPy's view refuses.
                if (ReferenceEquals(view, operands[0]))
                    view = new NDArray(operands[0].Storage.Alias(operands[0].Shape)) { TensorEngine = operands[0].TensorEngine };
                else if (!view.Shape.IsWriteable && operands[0].Shape.IsWriteable)
                {
                    // Re-alias from the OPERAND's storage, not the view's: Alias() inherits
                    // read-onlyness from the storage it aliases (so a view of the read-only
                    // np.diagonal stays read-only), and the operand's storage is the writeable one.
                    // The view's Shape addresses the same buffer — offset and strides are absolute.
                    view = new NDArray(operands[0].Storage.Alias(view.Shape.WithFlags(flagsToSet: ArrayFlags.WRITEABLE)))
                        { TensorEngine = operands[0].TensorEngine };
                }

                return EinsumReturn(view);
            }

            // From here NumPy's c_einsum runs ONE iterator over the operands and out= (NpyIter_AdvancedNew with
            // NPY_ITER_COMMON_DTYPE, out READWRITE). It takes in the out's write flag first, before any dtype is
            // resolved: a read-only out raises NpyIter's text, not np.copyto's at the end.
            if (@out is not null)
                NumSharpException.ThrowIfNotWriteable(@out.Shape, "operand array with iterator write flag set");

            // The iterator then broadcasts the out with the operands (npyiter_fill_axisdata) - before it resolves the common
            // dtype or checks a cast. An out extent that conflicts with an output label's extent (one other than 1; NumPy
            // would broadcast an extent of 1 up to the out's) is that broadcast error, so it precedes every TypeError below.
            // NumPy leaks the iterator's "remapped shapes" text; NumSharp words it about the contraction, as below.
            // The extents are formatted culture-invariantly, as the later shape check's text is (analyzer NDW020).
            if (@out is not null && plan.OutConflicts(@out.Shape.dimensions))
                throw new ValueError(
                    $"einsum() output parameter has shape ({string.Join(",", Array.ConvertAll(@out.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))}) " +
                    $"but the contraction produces ({string.Join(",", Array.ConvertAll(plan.OutputDims(), d => d.ToString(CultureInfo.InvariantCulture)))})");

            // Text (an operand, a string dtype= request, or a text out=) has no sum-of-products: after the parse and
            // the view path above (which hands text back as a view, as NumPy does), NumPy's common dtype, its
            // operand casts, the out's casts, its bool-zero output fill and its loop lookup refuse it, in that order.
            Backends.Strings.NDStringUfuncs.ThrowIfEinsum(operands, dtype, casting, @out);

            // einsum accumulates in the operands' promoted dtype (NEP50 result_type), NOT np.sum's
            // widened accumulator: einsum('ij->i', int32) is int32, where np.sum would give int64.
            // A dtype= override forces it. With out= and no dtype= the iterator's common dtype takes the out in
            // too (NPY_ITER_COMMON_DTYPE over every operand): int8 operands with an int64 out are summed in int64.
            // EVERY operand must reach the loop dtype under the casting rule — which is what makes casting='no'
            // reject mixed dtypes — with NumPy's iterator wording verbatim.
            // np.result_type(arrays)'s statement: DTypePromotion.ResultType over the arrays (one array's canonical
            // descriptor, which is np.result_type's one-array shortcut), as ThrowIfEinsum's text check computes it.
            NPTypeCode computeType = dtype?.GetTypeCode()
                ?? (@out is null ? DTypePromotion.ResultType(operands) : DTypePromotion.ResultType(WithOut(operands, @out)));

            // np.can_cast(from, to, casting)'s statement at the call sites below, where the two lanes always differ (its
            // from == to shortcut never fires): the rule string is parsed per call, as the facade did.
            bool CanCast(NPTypeCode from, NPTypeCode to)
                => DTypeCasting.CanCastTypeTo(DType.From(from), DType.From(to), DTypeCasting.ParseCasting(casting));

            for (int i = 0; i < operands.Length; i++)
            {
                if (operands[i].typecode != computeType && !CanCast(operands[i].typecode, computeType))
                    throw new TypeError(
                        string.Create(CultureInfo.InvariantCulture, $"Iterator operand {i} dtype could not be cast from " +
                        $"dtype('{operands[i].typecode.AsNumpyDtypeName()}') to " +
                        $"dtype('{computeType.AsNumpyDtypeName()}') according to the rule '{casting}'"));
            }

            // The out is the iterator's last operand, READWRITE: NpyIter checks the read cast (out -> loop) and then
            // the write cast (loop -> out) under the same rule, before anything is computed.
            if (@out is not null && @out.typecode != computeType)
            {
                if (!CanCast(@out.typecode, computeType))
                    throw new TypeError(
                        string.Create(CultureInfo.InvariantCulture, $"Iterator operand {operands.Length} dtype could not be cast from " +
                        $"dtype('{@out.typecode.AsNumpyDtypeName()}') to " +
                        $"dtype('{computeType.AsNumpyDtypeName()}') according to the rule '{casting}'"));
                if (!CanCast(computeType, @out.typecode))
                    throw new TypeError(
                        string.Create(CultureInfo.InvariantCulture, $"Iterator requested dtype could not be cast from " +
                        $"dtype('{computeType.AsNumpyDtypeName()}') to " +
                        $"dtype('{@out.typecode.AsNumpyDtypeName()}'), the operand {operands.Length} dtype, " +
                        $"according to the rule '{casting}'"));
            }

            // c_einsum's loop (the file header). Two float16 numbers have an exact float32 product, so their own loop rounds as often.
            bool oneLoop = directive is null;
            var loopType = oneLoop && computeType == NPTypeCode.Half && operands.Length > 2 && SumsNothing(inputTerms, outputTerm) ? NPTypeCode.Single : computeType;

            var terms = new List<(NDArray Array, string Term)>(operands.Length);
            for (int i = 0; i < operands.Length; i++)
            {
                var a = operands[i].typecode == loopType ? operands[i] : operands[i].astype(loopType);
                terms.Add((a, inputTerms[i]));
            }

            NDArray result;
            if (terms.Count == 1)
            {
                result = SingleTermEinsum(terms[0].Array, terms[0].Term, outputTerm, computeType);
                // One operand is c_einsum's whatever optimize= says. Copied into out= it is added to the zeros there; a sum starts from
                // its own.
                if (HasNegativeZero(computeType) && SumsNothing(inputTerms, outputTerm))
                    result = result.TensorEngine.Evaluate((NDExpr)result + 0.0);
            }
            else
            {
                // Left-to-right pairwise fold. Each step contracts the first two operands into one,
                // targeting the labels that must still survive — the output's, plus any label a
                // later operand still needs. The final step targets the real output term.
                while (terms.Count > 1)
                {
                    var (a, ta) = terms[0];
                    var (b, tb) = terms[1];
                    string target = terms.Count == 2 ? outputTerm : SurvivingTerm(ta, tb, outputTerm, terms, 2);
                    var contracted = PairwiseContract(a, ta, b, tb, target, loopType, oneLoop, isLast: terms.Count == 2);
                    terms.RemoveRange(0, 2);
                    terms.Insert(0, (contracted, target));
                }

                result = terms[0].Array;
                if (loopType != computeType)
                    result = result.astype(computeType);
            }

            result = ApplyOrder(result, order, operands);

            if (@out is null)
            {
                // Optimized einsum returns its final operation directly. A matrix
                // product reshaped to () is an array view, even for an empty dot.
                if (result.ndim == 0 && operands.Length >= 2 && directive is { } opt &&
                    EndsWithReshapedProduct(subscripts, inputTerms, operands, opt))
                {
                    // The left-to-right value fold can end with a multiply even
                    // when NumPy's chosen path ends with a matrix product.
                    if (result.Shape.OwnsData)
                        result = result.AsArrayResult().view();
                    return result.MarkExplicitZeroDimArray();
                }
                return EinsumReturn(result);
            }

            // Rank was validated at parse; a same-rank extent mismatch is reported here. NumPy leaks
            // NpyIter's "remapped shapes" text for this (the same iterator wording the label-extent
            // mismatch gets), so — like that case — NumSharp words it about the contraction instead.
            if (!ShapesEqual(@out.Shape.dimensions, result.Shape.dimensions))
                throw new ValueError(
                    $"einsum() output parameter has shape ({string.Join(",", Array.ConvertAll(@out.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))}) " +
                    $"but the contraction produces ({string.Join(",", Array.ConvertAll(result.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))})");

            // The result must reach out='s dtype under the SAME casting rule as the inputs. NumPy's
            // iterator names out as operand <nop> in this message.
            if (@out.typecode != result.typecode && !CanCast(result.typecode, @out.typecode))
                throw new TypeError(
                    string.Create(CultureInfo.InvariantCulture, $"Iterator requested dtype could not be cast from " +
                    $"dtype('{result.typecode.AsNumpyDtypeName()}') to " +
                    $"dtype('{@out.typecode.AsNumpyDtypeName()}'), the operand {operands.Length} dtype, " +
                    $"according to the rule '{casting}'"));

            UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_UNSAFE_CASTING, null);   // np.copyto(out, result, 'unsafe')
            return @out;
        }

        /// <summary>Whether every label of the operands is in the output, so that each element of the result is one product.</summary>
        /// <param name="inputTerms">The operands' labels.</param>
        /// <param name="outputTerm">The output's labels.</param>
        /// <returns>True when nothing is summed.</returns>
        private static bool SumsNothing(string[] inputTerms, string outputTerm)
            => Array.TrueForAll(inputTerms, term => term.AsSpan().IndexOfAnyExcept(outputTerm) < 0);

        /// <summary>Whether <c>x + 0.0</c> is another number than x for some x of a dtype.</summary>
        /// <param name="type">The dtype.</param>
        /// <returns>True for the floats of IEEE and complex128.</returns>
        private static bool HasNegativeZero(NPTypeCode type) => type is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex;

        /// <summary>
        ///     <c>r[i] = 0 + r[i]</c> in place: a <c>-0.0</c> becomes the <c>+0.0</c> it is where NumPy adds its products to an output of
        ///     zeros, as <c>c_einsum</c> and <c>?axpy</c> do, and nothing else changes. For a result that a ufunc has just computed, in
        ///     place of a fused pass that adds the zero as it multiplies: cheaper while the result stays in the first-level cache.
        /// </summary>
        /// <param name="result">An array of float32, float64 or complex128 that the caller just filled, dense in memory in whatever order
        ///     and at offset 0.</param>
        /// <remarks>It runs the affine kernel with scale 1 (<c>x * 1</c> is exact for every value and keeps a NaN's payload), so no 0-d
        ///     zero is allocated and no ufunc is dispatched. A complex128 array goes as twice as many float64 values: adding <c>0+0j</c>
        ///     adds <c>0.0</c> to each part.</remarks>
        internal static unsafe void AddZeroInPlace(NDArray result)
        {
            if (result.typecode == NPTypeCode.Single)
            {
                float* r = (float*)result.Storage.Address;
                DirectILKernelGenerator.PolyAffineSingle(r, result.size, 1f, 0f, r);
            }
            else
            {
                double* r = (double*)result.Storage.Address;
                DirectILKernelGenerator.PolyAffineDouble(r, result.typecode == NPTypeCode.Complex ? result.size * 2 : result.size, 1.0, 0.0, r);
            }

            GC.KeepAlive(result);
        }

        /// <summary>
        ///     The labels of a pairwise contraction that must survive it: those in the final output,
        ///     plus any still needed by a later operand — in first-appearance order across the two
        ///     terms. bmm handles arranging the result into this order.
        /// </summary>
        /// <param name="ta">The first operand's labels.</param>
        /// <param name="tb">The second operand's labels.</param>
        /// <param name="outputTerm">The final output's labels.</param>
        /// <param name="terms">The fold's pending operands with their labels.</param>
        /// <param name="fromIndex">The first pending entry still to be contracted (the two being contracted come before
        ///     it).</param>
        /// <returns>The labels this step keeps, in first-appearance order across <paramref name="ta"/> then
        ///     <paramref name="tb"/>.</returns>
        private static string SurvivingTerm(string ta, string tb, string outputTerm,
            List<(NDArray Array, string Term)> terms, int fromIndex)
        {
            var survivors = new HashSet<char>(outputTerm);
            for (int i = fromIndex; i < terms.Count; i++)
                foreach (char c in terms[i].Term)
                    survivors.Add(c);

            var seen = new HashSet<char>();
            var sb = new StringBuilder();
            foreach (char c in ta)
                if (survivors.Contains(c) && seen.Add(c))
                    sb.Append(c);
            foreach (char c in tb)
                if (survivors.Contains(c) && seen.Add(c))
                    sb.Append(c);
            return sb.ToString();
        }

        /// <summary>
        ///     One operand's einsum — port of the <c>c_einsum(eq, a)</c> prep in <c>bmm_einsum</c>:
        ///     collapse each repeated label to a diagonal, sum away every label absent from
        ///     <paramref name="dstTerm"/>, and transpose what is left into <paramref name="dstTerm"/>'s
        ///     order. Also the whole computation for a single-operand einsum (trace, diagonal, axis
        ///     sum, transpose).
        /// </summary>
        /// <param name="a">The operand.</param>
        /// <param name="srcTerm">Its labels, one per axis.</param>
        /// <param name="dstTerm">The labels to produce, in their order.</param>
        /// <param name="computeType">The loop dtype: the sums run in it and the result is cast to it.</param>
        /// <returns>The diagonals, sums and transpose of <paramref name="a"/> in <paramref name="dstTerm"/>'s order, in
        ///     <paramref name="computeType"/> (a view of <paramref name="a"/> when nothing is summed or
        ///     cast).</returns>
        private static NDArray SingleTermEinsum(NDArray a, string srcTerm, string dstTerm, NPTypeCode computeType)
        {
            var term = new List<char>(srcTerm);
            var arr = a;

            // 1) Diagonals — collapse the first repeated label until none remain. np.diagonal drops
            //    its two axes and appends the diagonal as the last axis, so the term follows suit.
            while (true)
            {
                int p1 = -1, p2 = -1;
                for (int i = 0; i < term.Count && p1 < 0; i++)
                for (int j = i + 1; j < term.Count; j++)
                {
                    if (term[i] != term[j])
                        continue;
                    p1 = i;
                    p2 = j;
                    break;
                }

                if (p1 < 0)
                    break;

                char label = term[p1];
                arr = NDArray.diagonal(arr, 0, p1, p2);
                term.RemoveAt(p2);
                term.RemoveAt(p1);
                term.Add(label);
            }

            // 2) Sum away every label not kept — highest axis first so the lower indices stay valid.
            //    The dtype is forced to the compute type so the reduction does not widen it the way
            //    np.sum's default accumulator would.
            var toSum = new List<int>();
            for (int i = 0; i < term.Count; i++)
                if (dstTerm.IndexOf(term[i]) < 0)
                    toSum.Add(i);
            for (int k = toSum.Count - 1; k >= 0; k--)
            {
                arr = arr.TensorEngine.Sum(arr, axis: toSum[k], dtype: computeType, keepdims: false);
                term.RemoveAt(toSum[k]);
            }

            // 3) Transpose the remaining axes into the destination order.
            if (!SameOrder(term, dstTerm))
            {
                var perm = new int[dstTerm.Length];
                for (int i = 0; i < dstTerm.Length; i++)
                    perm[i] = term.IndexOf(dstTerm[i]);
                arr = arr.TensorEngine.Transpose(arr, perm);
            }

            if (arr.typecode != computeType)
                arr = arr.astype(computeType);

            return arr;
        }

        /// <summary>
        ///     A single pairwise contraction <c>a[aTerm], b[bTerm] -&gt; outTerm</c> — port of
        ///     <c>bmm_einsum</c> + <c>_parse_eq_to_batch_matmul</c>. Every index is classified from
        ///     the operands' ACTUAL shapes (so size-1 broadcasting is handled exactly as NumPy does),
        ///     then the contraction runs as one <c>np.matmul</c> (batched when there are shared
        ///     output indices) or, when nothing is contracted, one broadcast <c>np.multiply</c>.
        /// </summary>
        /// <param name="a">The first operand, already in the loop dtype.</param>
        /// <param name="aTerm">Its labels.</param>
        /// <param name="b">The second operand, already in the loop dtype.</param>
        /// <param name="bTerm">Its labels.</param>
        /// <param name="outTerm">The labels the step keeps, in their order.</param>
        /// <param name="computeType">The loop dtype.</param>
        /// <param name="oneLoop">Whether the call is <c>c_einsum</c>'s, without <c>optimize=</c>
        ///     (<see cref="PureMultiplication"/>).</param>
        /// <param name="isLast">Whether this step makes the result.</param>
        /// <returns>The contraction, labelled by <paramref name="outTerm"/>.</returns>
        /// <exception cref="ValueError">A label whose extents (both above 1) differ between the operands; the parse
        ///     rejects that first, so it is a guard.</exception>
        [NDScopedCovered] // only reached from [NDScoped] Einsum's fold (superseded left/right/ab stages are scope-reclaimed)
        private static NDArray PairwiseContract(NDArray a, string aTerm, NDArray b, string bTerm,
            string outTerm, NPTypeCode computeType, bool oneLoop, bool isLast)
        {
            // One shared vector label and no surviving labels gives
            // exactly (1,n) @ (n,1). Keep the same multiplication and
            // accumulation order without constructing the label sets.
            if (aTerm.Length == 1 && aTerm == bTerm && outTerm.Length == 0 &&
                a.ndim == 1 && b.ndim == 1 && a.size > 1 && a.size == b.size)
            {
                var row = a.reshape(1L, a.size);
                var column = b.reshape(b.size, 1L);
                var product = row.TensorEngine.Matmul(row, column, null, null, null, null, null, "same_kind", 'K');
                return product.reshape(System.Array.Empty<long>());
            }

            var shapeA = a.Shape.dimensions;
            var shapeB = b.Shape.dimensions;
            var outSet = new HashSet<char>(outTerm);

            // Unique labels with extent > 1, in first-appearance order; size-1 labels are singletons
            // (broadcast placeholders) tracked apart. sizes records each >1 label's extent.
            var sizes = new Dictionary<char, long>();
            var singletons = new HashSet<char>();

            var leftOrder = new List<char>();
            var leftSet = new HashSet<char>();
            for (int i = 0; i < aTerm.Length; i++)
            {
                char ix = aTerm[i];
                long d = shapeA[i];
                if (d == 1)
                {
                    singletons.Add(ix);
                    continue;
                }

                if (sizes.TryGetValue(ix, out long prev))
                {
                    if (prev != d)
                        throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"einsum: label '{Describe(ix)}' has mismatched sizes {prev} and {d}."));
                }
                else
                {
                    sizes[ix] = d;
                }

                if (leftSet.Add(ix))
                    leftOrder.Add(ix);
            }

            var rightOrder = new List<char>();
            var rightSet = new HashSet<char>();
            for (int i = 0; i < bTerm.Length; i++)
            {
                char ix = bTerm[i];
                long d = shapeB[i];
                if (d == 1)
                {
                    if (!leftSet.Contains(ix))
                        singletons.Add(ix);
                    continue;
                }

                singletons.Remove(ix);
                if (sizes.TryGetValue(ix, out long prev))
                {
                    if (prev != d)
                        throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"einsum: label '{Describe(ix)}' has mismatched sizes {prev} and {d}."));
                }
                else
                {
                    sizes[ix] = d;
                }

                if (rightSet.Add(ix))
                    rightOrder.Add(ix);
            }

            // Classify the >1 labels: batch (both, kept), contracted (both, dropped), a-kept, b-kept.
            var bat = new List<char>();
            var con = new List<char>();
            var aKeep = new List<char>();
            var bKeep = new List<char>();
            foreach (char ix in leftOrder)
            {
                if (rightSet.Remove(ix))            // NumPy's right.pop(ix) — shared with b
                    (outSet.Contains(ix) ? bat : con).Add(ix);
                else if (outSet.Contains(ix))
                    aKeep.Add(ix);
            }

            foreach (char ix in rightOrder)         // b-only labels that were not popped
                if (rightSet.Contains(ix) && outSet.Contains(ix))
                    bKeep.Add(ix);

            if (con.Count == 0)
                return PureMultiplication(a, aTerm, shapeA, b, bTerm, shapeB, outTerm, computeType, oneLoop, isLast);

            // Only the size-1 output labels matter — they are re-introduced as length-1 axes at the end.
            var singletonsOut = new List<char>();
            foreach (char c in outTerm)
                if (singletons.Contains(c))
                    singletonsOut.Add(c);

            string desiredA = Concat(bat, aKeep, con);
            string desiredB = Concat(bat, con, bKeep);

            List<char>[] lgroups, rgroups, ogroups;
            if (bat.Count > 0)
            {
                lgroups = new[] {bat, aKeep, con};
                rgroups = new[] {bat, con, bKeep};
                ogroups = new[] {bat, aKeep, bKeep};
            }
            else
            {
                lgroups = new[] {aKeep, con};
                rgroups = new[] {con, bKeep};
                ogroups = new[] {aKeep, bKeep};
            }

            long[] newShapeA = FuseShape(lgroups, sizes);
            long[] newShapeB = FuseShape(rgroups, sizes);
            long[] newShapeAB = FuseOutputShape(ogroups, singletonsOut.Count, sizes);

            // Where the matmul leaves each label, before the final permutation.
            var producedSb = new StringBuilder();
            foreach (char c in singletonsOut) producedSb.Append(c);
            foreach (char c in bat) producedSb.Append(c);
            foreach (char c in aKeep) producedSb.Append(c);
            foreach (char c in bKeep) producedSb.Append(c);
            string outProduced = producedSb.ToString();

            int[] permAB = null;
            if (outProduced != outTerm)
            {
                permAB = new int[outTerm.Length];
                for (int i = 0; i < outTerm.Length; i++)
                    permAB[i] = outProduced.IndexOf(outTerm[i]);
            }

            var left = desiredA != aTerm ? SingleTermEinsum(a, aTerm, desiredA, computeType) : a;
            if (newShapeA != null)
                left = left.reshape(newShapeA);

            var right = desiredB != bTerm ? SingleTermEinsum(b, bTerm, desiredB, computeType) : b;
            if (newShapeB != null)
                right = right.reshape(newShapeB);

            var ab = left.TensorEngine.Matmul(left, right, null, null, null, null, null, "same_kind", 'K');   // np.matmul's defaults

            if (newShapeAB != null)
                ab = ab.reshape(newShapeAB);
            if (permAB != null)
                ab = ab.TensorEngine.Transpose(ab, permAB);

            return ab;
        }

        /// <summary>
        ///     The no-contraction case — an outer / Hadamard / broadcast product. Each operand is
        ///     transposed to the output's order and reshaped with length-1 axes wherever it lacks an
        ///     output label, then a single broadcast pass forms the result: <c>np.multiply</c> as under
        ///     NumPy's <c>optimize=</c>, or the product of <c>c_einsum</c>'s loop.
        /// </summary>
        /// <param name="a">The first operand.</param>
        /// <param name="aTerm">Its labels.</param>
        /// <param name="shapeA">Its dimensions.</param>
        /// <param name="b">The second operand.</param>
        /// <param name="bTerm">Its labels.</param>
        /// <param name="shapeB">Its dimensions.</param>
        /// <param name="outTerm">The output labels, in their order.</param>
        /// <param name="computeType">The loop dtype.</param>
        /// <param name="oneLoop">Whether the product is that of <c>c_einsum</c>'s loop, whose bits differ from np.multiply's for
        ///     complex numbers.</param>
        /// <param name="isLast">Whether the products are the result: the loop then adds them to its zeros, and a product of -0.0 is
        ///     +0.0.</param>
        /// <returns>The broadcast product, labelled by <paramref name="outTerm"/>.</returns>
        [NDScopedCovered] // only reached from PairwiseContract ← [NDScoped] Einsum (superseded left/right stages are scope-reclaimed)
        private static NDArray PureMultiplication(NDArray a, string aTerm, long[] shapeA,
            NDArray b, string bTerm, long[] shapeB, string outTerm, NPTypeCode computeType, bool oneLoop, bool isLast)
        {
            var desiredA = new StringBuilder();
            var desiredB = new StringBuilder();
            var newShapeA = new long[outTerm.Length];
            var newShapeB = new long[outTerm.Length];

            for (int i = 0; i < outTerm.Length; i++)
            {
                char ix = outTerm[i];
                int ai = aTerm.IndexOf(ix);
                if (ai >= 0)
                {
                    desiredA.Append(ix);
                    newShapeA[i] = shapeA[ai];
                }
                else
                {
                    newShapeA[i] = 1;
                }

                int bi = bTerm.IndexOf(ix);
                if (bi >= 0)
                {
                    desiredB.Append(ix);
                    newShapeB[i] = shapeB[bi];
                }
                else
                {
                    newShapeB[i] = 1;
                }
            }

            var left = desiredA.ToString() != aTerm ? SingleTermEinsum(a, aTerm, desiredA.ToString(), computeType) : a;
            left = left.reshape(newShapeA);

            var right = desiredB.ToString() != bTerm ? SingleTermEinsum(b, bTerm, desiredB.ToString(), computeType) : b;
            right = right.reshape(newShapeB);

            bool isComplex = computeType == NPTypeCode.Complex;
            if (!oneLoop || !isComplex && !(isLast && HasNegativeZero(computeType)))
                return left.TensorEngine.Multiply(left, right);

            // One pass that multiplies and adds the zero takes 1.3 us more to set up than np.multiply. Up to 64 KB it is cheaper to go over
            // the result again; from about 96 KB on it is not (measured over 8 to 1,000,000 elements, both widths).
            long bytes = computeType == NPTypeCode.Double ? sizeof(double) : sizeof(float);
            for (int i = 0; i < newShapeA.Length; i++)
                bytes *= Math.Max(newShapeA[i], newShapeB[i]);
            if (computeType is NPTypeCode.Single or NPTypeCode.Double && bytes <= 1 << 16)
            {
                var products = left.TensorEngine.Multiply(left, right);
                AddZeroInPlace(products);
                return products;
            }

            NDExpr product = isComplex ? CallNode.OfLibrary(s_textbookMultiply, left, right) : NDExpr.Multiply(left, right);
            return left.TensorEngine.Evaluate(isLast ? product + 0.0 : product);
        }

        /// <summary>Product of each group's label extents; null when every group is already a single axis.</summary>
        /// <param name="groups">The label groups, one per target axis.</param>
        /// <param name="sizes">Each label's extent.</param>
        /// <returns>One extent per group (the product of its labels' extents), or null when no group needs
        ///     fusing.</returns>
        private static long[] FuseShape(List<char>[] groups, Dictionary<char, long> sizes)
        {
            bool needsFuse = false;
            foreach (var g in groups)
            {
                if (g.Count != 1)
                {
                    needsFuse = true;
                    break;
                }
            }

            if (!needsFuse)
                return null;

            var shape = new long[groups.Length];
            for (int i = 0; i < groups.Length; i++)
            {
                long p = 1;
                foreach (char c in groups[i])
                    p *= sizes[c];
                shape[i] = p;
            }

            return shape;
        }

        /// <summary>The output shape after the matmul — length-1 axes for the size-1 output labels, then the un-fused
        ///     groups.</summary>
        /// <param name="groups">The matmul's output groups (batch, then each operand's kept labels).</param>
        /// <param name="singletonCount">How many size-1 output labels lead the shape.</param>
        /// <param name="sizes">Each label's extent.</param>
        /// <returns>The un-fused output shape, or null when the matmul's result already has it.</returns>
        private static long[] FuseOutputShape(List<char>[] groups, int singletonCount, Dictionary<char, long> sizes)
        {
            bool needs = singletonCount > 0;
            int total = singletonCount;
            foreach (var g in groups)
            {
                if (g.Count != 1)
                    needs = true;
                total += g.Count;
            }

            if (!needs)
                return null;

            var shape = new long[total];
            int w = 0;
            for (int i = 0; i < singletonCount; i++)
                shape[w++] = 1;
            foreach (var g in groups)
                foreach (char c in g)
                    shape[w++] = sizes[c];

            return shape;
        }

        /// <summary>
        ///     Resolves the computed result's memory layout. Probed against 2.4.2: <c>'A'</c> AND
        ///     <c>'K'</c> both come back F-contiguous when EVERY input is F-contiguous (a matmul,
        ///     hadamard or 3-op chain over all-F operands is F even at the default <c>order='K'</c>),
        ///     and C otherwise — where <c>'K'</c> leaves an already-computed C result untouched.
        ///     The single-operand VIEW path never reaches this method (order is ignored there).
        /// </summary>
        /// <param name="result">The computed result.</param>
        /// <param name="order">The checked order letter: <c>'C'</c>, <c>'F'</c>, <c>'A'</c> or <c>'K'</c>.</param>
        /// <param name="operands">The einsum operands (their F-contiguity decides <c>'A'</c> and <c>'K'</c>).</param>
        /// <returns><paramref name="result"/> itself, or a C- or F-ordered copy of it.</returns>
        private static NDArray ApplyOrder(NDArray result, char order, NDArray[] operands)
        {
            // A scalar result has no physical axis order. The PUBLIC ascontiguousarray /
            // asfortranarray APIs intentionally promote 0-D to shape (1,), per NumPy, but using
            // them here would corrupt einsum('i,i->')'s contractual scalar shape ().
            if (result.ndim == 0)
                return result;

            // np.ascontiguousarray's statement is NDArray.ascontiguousarray; np.asfortranarray's is the conversion in F
            // order, then a reshape to (1,) of a 0-d result, which cannot fire here (a 0-d result returned above).
            switch (order)
            {
                case 'C':
                    return NDArray.ascontiguousarray(result, null);
                case 'F':
                    return NDArray.asarray(result, null, 'F', null);
                default:                 // 'A' and 'K'
                    bool allF = true;
                    foreach (var o in operands)
                    {
                        if (o.Shape.IsFContiguous)
                            continue;
                        allF = false;
                        break;
                    }

                    if (allF)
                        return NDArray.asarray(result, null, 'F', null);
                    return order == 'A' ? NDArray.ascontiguousarray(result, null) : result;
            }
        }

        /// <summary>Joins three label groups into one term, in order (a matmul operand's desired label
        ///     order).</summary>
        /// <param name="a">The first group.</param>
        /// <param name="b">The second group.</param>
        /// <param name="c">The third group.</param>
        /// <returns>The labels of <paramref name="a"/>, then <paramref name="b"/>, then <paramref name="c"/>.</returns>
        private static string Concat(List<char> a, List<char> b, List<char> c)
        {
            var sb = new StringBuilder(a.Count + b.Count + c.Count);
            foreach (char x in a) sb.Append(x);
            foreach (char x in b) sb.Append(x);
            foreach (char x in c) sb.Append(x);
            return sb.ToString();
        }

        /// <summary>Whether the remaining labels already are the destination term, so no transpose is needed.</summary>
        /// <param name="term">The remaining labels.</param>
        /// <param name="dstTerm">The destination term.</param>
        /// <returns>True when both hold the same labels in the same order.</returns>
        private static bool SameOrder(List<char> term, string dstTerm)
        {
            if (term.Count != dstTerm.Length)
                return false;
            for (int i = 0; i < term.Count; i++)
                if (term[i] != dstTerm[i])
                    return false;
            return true;
        }

        /// <summary>Whether two dimension lists are equal (<c>out=</c>'s check against the result).</summary>
        /// <param name="a">The first dimensions.</param>
        /// <param name="b">The second dimensions.</param>
        /// <returns>True when both have the same rank and extents.</returns>
        private static bool ShapesEqual(long[] a, long[] b)
        {
            if (a.Length != b.Length)
                return false;
            for (int i = 0; i < a.Length; i++)
                if (a[i] != b[i])
                    return false;
            return true;
        }

        /// <summary>Renders a label for a message — a real ASCII letter as itself, a reserved ellipsis slot as
        ///     "...".</summary>
        /// <param name="label">The label: an ASCII letter, or a reserved slot of the ellipsis (from U+E000).</param>
        /// <returns>The letter, or <c>...</c>.</returns>
        private static string Describe(char label) => label >= 0xE000 ? "..." : label.ToString();

        /// <summary>
        ///     NumPy's check of <c>optimize=</c>: <c>einsum</c> calls <c>c_einsum</c> directly for <c>False</c> (NumSharp's
        ///     null default too) and hands anything else to <c>einsum_path</c>, whose <c>path_type</c> branches accept
        ///     <c>True</c>, any string, an explicit path (an <see cref="EinsumPath"/> or a list headed
        ///     <c>'einsum_path'</c>) and a <c>(string, int | float)</c> pair (a bool is an int there), and refuse the rest:
        ///     the same resolution <c>np.einsum_path</c> runs (<c>EinsumPathPlanner.ResolveOptimize</c>). NumSharp contracts left to right
        ///     whatever the path says; the caller uses the directive only to check an explicit path as NumPy does.
        /// </summary>
        /// <param name="optimize">The <c>optimize=</c> argument.</param>
        /// <returns>The resolved directive, or null for <c>False</c> / null (no planning).</returns>
        /// <exception cref="TypeError">A number (<c>object of type 'int' has no len()</c>: NumPy's <c>len(path_type)</c>),
        ///     or any other value NumPy does not understand (<c>Did not understand the path: ...</c>).</exception>
        private static EinsumPathPlanner.Directive? RequireOptimize(object optimize)
        {
            if (optimize is null || optimize is false)
                return null;
            return EinsumPathPlanner.ResolveOptimize(optimize);
        }

        /// <summary>
        ///     The operands followed by <c>out=</c>: the arrays NumPy's einsum iterator resolves its common dtype over
        ///     when no <c>dtype=</c> is given.
        /// </summary>
        /// <param name="operands">The einsum operands.</param>
        /// <param name="out">The <c>out=</c> array (not null).</param>
        /// <returns>A new array of the operands and the out, in that order.</returns>
        private static NDArray[] WithOut(NDArray[] operands, NDArray @out)
        {
            var all = new NDArray[operands.Length + 1];
            Array.Copy(operands, all, operands.Length);
            all[operands.Length] = @out;
            return all;
        }
    }
}
