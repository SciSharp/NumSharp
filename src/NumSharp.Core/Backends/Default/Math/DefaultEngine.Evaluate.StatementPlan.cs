using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        // =============================================================================
        // The statements np.evaluate runs before its fused kernel (NDExpr.Statements.cs)
        // =============================================================================
        //
        // A reduction inside the expression is NumPy's own `m = np.mean(x)`, a float fmax / fmin its own np.fmax / np.fmin call
        // (parity QA-20), and a delegate's value that several statements read its own `v = f(x)`. The operands are evaluated as
        // NumPy's unfused sequence would hold them (a
        // leaf as it is, a literal as a Python scalar, a computed subtree in the fresh layout NumPy's ufunc allocates), the
        // statement runs over them, and the remainder over the results is an ordinary program. When the expression IS one
        // fmax / fmin, its call takes out= and where= itself, because NumPy's masked or out= call has positions of its own.
        // =============================================================================

        /// <summary>
        /// Evaluates a program some of whose nodes run as statements of their own (see the section header): the statements in
        /// order, then the remainder over the original inputs and the statements' results, with the call's keywords.
        /// </summary>
        /// <param name="program">The program (<see cref="NDExprProgram.StatementPlan"/> non-null).</param>
        /// <param name="plan">The statements: the program's own, or those this call's shapes ask for.</param>
        /// <param name="inputs">The call's inputs, in the program's input order.</param>
        /// <param name="out">The caller's out= array, or null.</param>
        /// <param name="options">The call's resolved keywords.</param>
        /// <returns>The result: <paramref name="out"/> when given, else a fresh array.</returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast (a statement's or the remainder's), or out=
        /// does not have the result's shape.</exception>
        /// <exception cref="TypeError">out= cannot hold the result's dtype under the casting rule.</exception>
        /// <exception cref="ArgumentException">where= is not a bool array.</exception>
        private NDArray EvaluateStatementPlan(NDExprProgram program, NDExprStatementPlan plan, NDArray[] inputs, NDArray @out, in NDEvaluateOptions options)
        {
            int n = plan.InputCount, count = plan.Statements.Length;
            var all = new NDArray[n + count];
            Array.Copy(inputs, all, n);
            // The buffer behind a result that is a view of it: the call's too, to be released after the view.
            var behind = new NDArray[count];

            // A root fmax / fmin takes out= and where= itself, NumPy's call with those keywords, when nothing else shapes
            // the result: no dtype= (a result cast), no explicit order=, the default same_kind casting the ufunc applies. np.cumsum
            // takes out= under its own casting rule, and has no other of these keywords.
            bool rootIsLast = plan.RootIsLastStatement;
            var root = plan.Statements[count - 1];
            bool keywordsToRoot = rootIsLast && !options.HasDtype && !options.HasExplicitOrder
                                  && (root.TakesOutAndWhere && (@out is not null || options.HasWhere) && options.Casting == NPY_CASTING.NPY_SAME_KIND_CASTING
                                      || root.TakesOut && @out is not null && !options.HasWhere && !options.HasExplicitCasting);

            // A root statement with no keyword is the answer in the layout NumPy gives it, unless an internal evaluation wants
            // the fused one's (C, or F over F operands).
            bool isAnswer = rootIsLast && @out is null && options.IsCallerKeepOrder && !options.HasWhere && !options.HasDtype;
            var keywords = options;

            NDArray returned = null;
            try
            {
                for (int k = 0; k < count; k++)
                {
                    bool last = k == count - 1, isColumnMajor;
                    try
                    {
                        all[n + k] = RunStatement(plan.Statements[k], all, keywordsToRoot && last ? @out : null,
                            keywordsToRoot && last ? options.Where : null, keepsLayout: rootIsLast && last && !isAnswer, out behind[k], out isColumnMajor);
                    }
                    catch
                    {
                        // NumPy would have come to an elementwise statement that is refused before this one: the remainder has yet to
                        // compute it.
                        ThrowWhatComesFirst(program, inputs, null, null, before: plan.Nodes[k]);
                        throw;
                    }

                    // order='A' asks the operands of the last statement, which is this one or the remainder's.
                    if (rootIsLast && last && @out is null && options.Order is 'A' or 'a')
                        keywords = options.WithOrder(isColumnMajor && options.Where?.Shape.IsFContiguous != false ? 'F' : 'C');
                    ReleaseWhatIsRead(plan, k, all, behind);
                }

                if (keywordsToRoot)
                    return returned = all[n + count - 1];

                // Otherwise it is the answer when it has the layout asked for; if not, and for every other plan, the remainder
                // runs with the call's keywords. A view is copied by it too: of a buffer that this call releases, or of an operand.
                if (behind[count - 1] is null && all[n + count - 1].Shape.OwnsData && (isAnswer || rootIsLast && @out is null && !options.HasWhere && !options.HasDtype
                    && !options.HasExplicitOrder && HasEvaluateLayout(all[n + count - 1], program.IteratorOperands(inputs))))
                    return returned = all[n + count - 1];

                var remainder = plan.Remainder.Tree.GetProgram(plan.Remainder.OperandsIn(all), out var remainderInputs);
                return returned = EvaluateCore(remainder, remainderInputs, @out, ResolveAnyOrder(remainder, remainderInputs, @out, keywords));
            }
            finally
            {
                // The results are this call's temporaries, except the one returned (an out= is the caller's). A view goes before
                // the buffer it views.
                for (int k = 0; k < count; k++)
                {
                    var r = all[n + k];
                    if (r is not null && !ReferenceEquals(r, returned) && !ReferenceEquals(r, @out))
                        r.Dispose();
                    behind[k]?.Dispose();
                }
            }
        }

        /// <summary>
        /// Gives back the memory of the results that a statement was the last to read (<see cref="NDExprStatementPlan.ReadUpTo"/>).
        /// </summary>
        /// <param name="plan">The plan.</param>
        /// <param name="statement">The statement, which has run.</param>
        /// <param name="all">The call's inputs, then the results; loses those.</param>
        /// <param name="behind">The buffers behind results that are views; loses theirs.</param>
        private static void ReleaseWhatIsRead(NDExprStatementPlan plan, int statement, NDArray[] all, NDArray[] behind)
        {
            foreach (int k in plan.ReadUpTo[statement])
            {
                // A view before the buffer it views. A later result that is itself a view of this one keeps the memory.
                all[plan.InputCount + k].Dispose();
                behind[k]?.Dispose();
                all[plan.InputCount + k] = behind[k] = null;
            }
        }

        /// <summary>
        /// The parts of an expression that this call would compute over and over, because they read operands that it repeats.
        /// </summary>
        /// <param name="program">The program: one that runs as a loop or a reduction.</param>
        /// <param name="inputs">The call's inputs, in the program's input order.</param>
        /// <returns>The plan that evaluates them first, or null: the usual call, whose operands have one shape, and one whose
        /// operands do not broadcast, which the evaluation reports.</returns>
        private static NDExprStatementPlan PartsToEvaluateFirst(NDExprProgram program, NDArray[] inputs)
        {
            var isParam = program.IsParam;
            long[] first = null;
            bool differ = false;
            int axes = 0;
            double most = 1;   // the elements of the result, or more: every small call ends here
            for (int i = 0; i < inputs.Length; i++)
            {
                if (isParam is not null && isParam[i])
                    continue;
                var shape = inputs[i].Shape;
                var own = shape.dimensions;
                axes = Math.Max(axes, own.Length);
                most *= shape.size;
                first ??= own;
                differ |= !own.AsSpan().SequenceEqual(first);
            }

            // (The nodes keep a bit per axis.)
            if (!differ || axes > 62 || program.Repeats is not { } repeats || !repeats.MayPay(most))
                return null;

            // The joint shape, the last axis first.
            Span<long> dims = stackalloc long[axes];
            dims.Fill(1);
            for (int i = 0; i < inputs.Length; i++)
            {
                if (isParam is not null && isParam[i])
                    continue;
                var own = inputs[i].Shape.dimensions;
                for (int k = 0; k < own.Length; k++)
                {
                    ref long dim = ref dims[own.Length - 1 - k];
                    if (own[k] == 1 || own[k] == dim)
                        continue;
                    if (dim != 1)
                        return null;
                    dim = own[k];
                }
            }

            return repeats.PlanFor(program, inputs, dims);
        }

        /// <summary>
        /// Runs one statement for one call: evaluates its operands, runs it, and releases what the call made for it.
        /// </summary>
        /// <param name="statement">The statement.</param>
        /// <param name="all">The call's inputs, then the results of the statements run so far.</param>
        /// <param name="out">The evaluation's out= when this statement takes it, or null.</param>
        /// <param name="where">The evaluation's where= when this statement takes it, or null.</param>
        /// <param name="keepsLayout">Whether the result may stay as the engine laid it out: it is the evaluation's own result, which
        /// the call's keywords shape. Any other result is a temporary that a later statement or the remainder reads, and must
        /// be the one NumPy holds: its layout decides a later np.fmax's calls and a reduction's order.</param>
        /// <param name="buffer">Receives the buffer behind the result when the result is a view of one this call made, or null;
        /// the caller releases it after the result.</param>
        /// <param name="isColumnMajor">Receives whether every operand is F-contiguous, which is what order='A' asks.</param>
        /// <returns>The result, the caller's to release unless it is <paramref name="out"/>.</returns>
        /// <exception cref="IncorrectShapeException">The operands do not broadcast.</exception>
        /// <exception cref="TypeError">out= cannot hold the result's dtype.</exception>
        /// <exception cref="ArgumentException">where= is not a bool array.</exception>
        private NDArray RunStatement(NDExprStatement statement, NDArray[] all, NDArray @out, NDArray where, bool keepsLayout,
            out NDArray buffer, out bool isColumnMajor)
        {
            buffer = null;
            isColumnMajor = true;
            var operands = statement.Operands;
            var args = new NDArray[operands.Length];
            // Per operand, up to two arrays this call made: the operand itself, and the buffer it is a view of.
            var made = new NDArray[2 * operands.Length];
            NDArray result = null;
            try
            {
                for (int i = 0; i < operands.Length; i++)
                {
                    args[i] = StatementOperand(operands[i], all, out made[2 * i], out made[2 * i + 1]);
                    isColumnMajor &= args[i].Shape.IsFContiguous;
                }

                result = statement.Run(this, args, @out, where);

                // The result of a value statement is its own operand, which the call therefore keeps.
                // By reference: Array.IndexOf would ask NDArray.Equals, which compares the elements of the two arrays.
                int own = Array.FindIndex(made, a => ReferenceEquals(a, result));
                if (own >= 0)
                {
                    buffer = made[own + 1];
                    made[own] = made[own + 1] = null;
                }
                else if (!ReferenceEquals(result, @out) && Array.Exists(args, a => ReferenceEquals(a, result)))
                    // np.diff(x, 0) is x: the caller's array, which this call must not release. (An out= may be an operand.)
                    result = new NDArray(result.Storage.Alias()) { TensorEngine = result.TensorEngine };
                else if (statement.TakesOutAndWhere && !keepsLayout && !ReferenceEquals(result, @out))
                    result = AsNumPyUfuncResultLayout(result, args[0], args[1]);
                return result;
            }
            catch
            {
                // Nothing escapes on failure; an out= stays the caller's.
                if (result is not null && !ReferenceEquals(result, @out))
                    result.Dispose();
                buffer?.Dispose();
                buffer = null;
                throw;
            }
            finally
            {
                // A view before the buffer it views.
                foreach (var a in made)
                    a?.Dispose();
            }
        }

        /// <summary>
        /// A statement's result in the layout NumPy's ufunc allocates for that call (<see cref="Shape.NpyIterOutputShape"/>:
        /// its operands' memory order, C on ties), copied there when the engine laid it out otherwise (a permuted operand),
        /// so the next statement or the remainder reads the very temporary NumPy's unfused sequence holds.
        /// </summary>
        /// <param name="result">The statement's result (fresh, owned by the caller); disposed when it is replaced.</param>
        /// <param name="left">The first operand.</param>
        /// <param name="right">The second operand.</param>
        /// <returns><paramref name="result"/> itself, or a copy in NumPy's layout.</returns>
        private NDArray AsNumPyUfuncResultLayout(NDArray result, NDArray left, NDArray right)
        {
            if (result.ndim < 2)
                return result;   // 0-d and 1-D layouts are fixed by the shape
            var want = Shape.NpyIterOutputShape((long[])result.Shape.dimensions.Clone(), new[] { left.Shape, right.Shape });
            var have = result.Shape.strides;
            bool same = true;
            for (int k = 0; k < have.Length && same; k++)
                same = result.Shape.dimensions[k] == 1 || have[k] == want.strides[k];
            if (same)
                return result;

            var relaid = NewArray(result.typecode, want, false);
            try
            {
                // The array object's assignment (np.copyto's body below its argument parsing): same dtype, so no cast.
                UnmanagedStorage.Copyto(relaid, result, NPY_CASTING.NPY_SAME_KIND_CASTING, null);
            }
            catch
            {
                relaid.Dispose();
                throw;
            }
            result.Dispose();
            return relaid;
        }

        /// <summary>
        /// Whether a root statement's result already has the layout the fused evaluation allocates for a fresh result with the
        /// default order: F when every non-scalar input is strictly F-contiguous (the 'K' heuristic,
        /// <see cref="AreAllInputsStrictFContig"/>), C otherwise. When it does, the statement's array is returned as the
        /// result; when not, the remainder copies it into that layout.
        /// </summary>
        /// <param name="result">The root statement's result.</param>
        /// <param name="iteratorOperands">The program's streamed inputs (its 0-d parameters excluded).</param>
        /// <returns>True when the result is laid out as the fused evaluation would lay it out.</returns>
        private static bool HasEvaluateLayout(NDArray result, NDArray[] iteratorOperands)
        {
            bool wantF = AreAllInputsStrictFContig(iteratorOperands, result.Shape);
            return wantF ? result.Shape.IsFContiguous : result.Shape.IsContiguous;
        }
    }
}
